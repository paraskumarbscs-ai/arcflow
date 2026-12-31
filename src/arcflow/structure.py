"""DAG topology, Tarjan SCC, bridges/articulation points, and CPM scheduling."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Iterable, Mapping

from arcflow.errors import GraphCycleError, InvalidEdgeError, UnknownNodeError
from arcflow.graph import Edge, Graph


@dataclass(frozen=True, slots=True)
class SCCResult:
    """Strongly connected components in topological condensation order."""

    components: tuple[tuple[str, ...], ...]
    node_to_component: dict[str, int]
    condensation: Graph


@dataclass(frozen=True, slots=True)
class ConnectivityReport:
    """Undirected connectivity analysis: bridges, articulation points, and components."""

    bridges: tuple[Edge, ...]
    articulation_points: tuple[str, ...]
    connected_components: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class TaskSchedule:
    """CPM timing bounds and slack metrics for a single DAG task."""

    task_id: str
    duration: float
    earliest_start: float
    earliest_finish: float
    latest_start: float
    latest_finish: float
    total_slack: float
    free_slack: float
    is_critical: bool


@dataclass(frozen=True, slots=True)
class CPMResult:
    """Complete Critical Path Method schedule for a task DAG."""

    makespan: float
    topological_order: tuple[str, ...]
    tasks: dict[str, TaskSchedule]
    critical_tasks: tuple[str, ...]
    critical_path: tuple[str, ...]


def _find_directed_cycle(graph: Graph, candidates: set[str]) -> tuple[str, ...]:
    """Iterative 3-color DFS extracting a directed cycle among ``candidates``."""
    state: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=done
    parent: dict[str, str | None] = {}

    for start in graph.nodes():
        if start not in candidates or state.get(start, 0) != 0:
            continue
        stack: list[tuple[str, list[str], int]] = [
            (start, [nbr for nbr, _ in graph.neighbors(start) if nbr in candidates], 0)
        ]
        state[start] = 1
        parent[start] = None

        while stack:
            node, nbrs, idx = stack[-1]
            if idx < len(nbrs):
                stack[-1] = (node, nbrs, idx + 1)
                nbr = nbrs[idx]
                nbr_state = state.get(nbr, 0)
                if nbr_state == 1:
                    cycle = [nbr, node]
                    cur = parent[node]
                    while cur is not None and cur != nbr:
                        cycle.append(cur)
                        cur = parent[cur]
                    cycle.append(nbr)
                    cycle.reverse()
                    return tuple(cycle)
                if nbr_state == 0:
                    state[nbr] = 1
                    parent[nbr] = node
                    stack.append(
                        (nbr, [x for x, _ in graph.neighbors(nbr) if x in candidates], 0)
                    )
            else:
                state[node] = 2
                stack.pop()
    return ()


def topological_sort(graph: Graph) -> tuple[str, ...]:
    """Return deterministic lexicographic topological ordering using Kahn's algorithm."""
    if not graph.directed:
        raise InvalidEdgeError("Topological sort requires a directed graph")

    nodes = graph.nodes()
    in_deg: dict[str, int] = {n: graph.in_degree(n) for n in nodes}
    heap = [n for n in nodes if in_deg[n] == 0]
    heapq.heapify(heap)

    order: list[str] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v, _ in graph.neighbors(u):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, v)

    if len(order) != len(nodes):
        remaining = {n for n, deg in in_deg.items() if deg > 0}
        cycle = _find_directed_cycle(graph, remaining)
        raise GraphCycleError(cycle)

    return tuple(order)


def strongly_connected_components(graph: Graph) -> SCCResult:
    """Compute Tarjan SCCs iteratively (no recursion limit) and build condensation DAG."""
    if not graph.directed:
        raise InvalidEdgeError("Strongly connected components require a directed graph")

    nodes = graph.nodes()
    adj: dict[str, list[str]] = {n: [nbr for nbr, _ in graph.neighbors(n)] for n in nodes}

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    raw_sccs: list[tuple[str, ...]] = []

    for root in nodes:
        if root in indices:
            continue

        indices[root] = lowlink[root] = index_counter
        index_counter += 1
        tarjan_stack.append(root)
        on_stack.add(root)
        dfs_stack: list[tuple[str, int]] = [(root, 0)]

        while dfs_stack:
            u, idx = dfs_stack[-1]
            nbrs = adj[u]
            if idx < len(nbrs):
                dfs_stack[-1] = (u, idx + 1)
                v = nbrs[idx]
                if v not in indices:
                    indices[v] = lowlink[v] = index_counter
                    index_counter += 1
                    tarjan_stack.append(v)
                    on_stack.add(v)
                    dfs_stack.append((v, 0))
                elif v in on_stack:
                    if indices[v] < lowlink[u]:
                        lowlink[u] = indices[v]
            else:
                dfs_stack.pop()
                if dfs_stack:
                    parent = dfs_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == indices[u]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == u:
                            break
                    comp.sort()
                    raw_sccs.append(tuple(comp))

    # Tarjan pops components in reverse topological order; reverse for DAG order.
    ordered_sccs = tuple(reversed(raw_sccs))
    node_to_comp: dict[str, int] = {}
    for cid, members in enumerate(ordered_sccs):
        for member in members:
            node_to_comp[member] = cid

    condensation = Graph(directed=True)
    for cid, members in enumerate(ordered_sccs):
        condensation.add_node(f"SCC_{cid}", members=members, size=len(members))

    seen_edges: set[tuple[int, int]] = set()
    for edge in graph.edges():
        cu = node_to_comp[edge.source]
        cv = node_to_comp[edge.target]
        if cu != cv and (cu, cv) not in seen_edges:
            seen_edges.add((cu, cv))
            condensation.add_edge(f"SCC_{cu}", f"SCC_{cv}", auto_add_nodes=False)

    return SCCResult(
        components=ordered_sccs,
        node_to_component=node_to_comp,
        condensation=condensation,
    )


def find_bridges_and_articulation_points(graph: Graph) -> ConnectivityReport:
    """Iterative Tarjan low-link search on the undirected projection (handles parallel edges)."""
    nodes = graph.nodes()
    adj: dict[str, list[tuple[str, Edge]]] = {n: [] for n in nodes}
    for edge in graph.edges():
        if edge.source == edge.target:
            continue
        adj[edge.source].append((edge.target, edge))
        adj[edge.target].append((edge.source, edge))

    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    timer = 0
    bridges: list[Edge] = []
    articulation: set[str] = set()
    components: list[tuple[str, ...]] = []

    for root in nodes:
        if root in disc:
            continue
        disc[root] = low[root] = timer
        timer += 1
        root_children = 0
        comp_nodes = [root]
        # Stack frame: [node, next_neighbor_idx, parent_node, parent_edge_id]
        stack: list[list[object]] = [[root, 0, None, -1]]

        while stack:
            frame = stack[-1]
            u = str(frame[0])
            idx = int(frame[1])  # type: ignore[arg-type]
            parent_node = frame[2]
            parent_edge_id = int(frame[3])  # type: ignore[arg-type]
            nbrs = adj[u]

            if idx < len(nbrs):
                frame[1] = idx + 1
                v, edge = nbrs[idx]
                if edge.edge_id == parent_edge_id:
                    continue
                if v not in disc:
                    if u == root:
                        root_children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    comp_nodes.append(v)
                    stack.append([v, 0, u, edge.edge_id])
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if stack:
                    parent = str(stack[-1][0])
                    if low[u] < low[parent]:
                        low[parent] = low[u]
                    if low[u] > disc[parent]:
                        # Locate the tree edge matching parent_edge_id
                        for _, pe in adj[parent]:
                            if pe.edge_id == parent_edge_id:
                                bridges.append(pe)
                                break
                    if parent != root and low[u] >= disc[parent]:
                        articulation.add(parent)
                else:
                    if root_children > 1:
                        articulation.add(root)
                _ = parent_node

        components.append(tuple(sorted(comp_nodes)))

    bridges.sort(key=lambda e: e.edge_id)
    return ConnectivityReport(
        bridges=tuple(bridges),
        articulation_points=tuple(sorted(articulation)),
        connected_components=tuple(components),
    )


def critical_path_schedule(
    durations: Mapping[str, float],
    dependencies: Iterable[tuple[str, str]],
) -> CPMResult:
    """Compute forward/backward PERT/CPM schedule, slack, and critical path."""
    dag = Graph(directed=True)
    clean_durations: dict[str, float] = {}
    for task_id, dur in durations.items():
        val = float(dur)
        if val < 0.0:
            raise InvalidEdgeError(f"Task duration must be >= 0 for {task_id!r}, got {dur!r}")
        clean_durations[task_id] = val
        dag.add_node(task_id, duration=val)

    for before, after in dependencies:
        if before not in clean_durations:
            raise UnknownNodeError(before)
        if after not in clean_durations:
            raise UnknownNodeError(after)
        dag.add_edge(before, after, auto_add_nodes=False)

    order = topological_sort(dag)
    if not order:
        return CPMResult(
            makespan=0.0,
            topological_order=(),
            tasks={},
            critical_tasks=(),
            critical_path=(),
        )

    es: dict[str, float] = {}
    ef: dict[str, float] = {}
    for u in order:
        preds = [e.source for e in dag.in_edges(u)]
        start = max((ef[p] for p in preds), default=0.0)
        es[u] = start
        ef[u] = start + clean_durations[u]

    makespan = max(ef.values(), default=0.0)

    ls: dict[str, float] = {}
    lf: dict[str, float] = {}
    for u in reversed(order):
        succs = [nbr for nbr, _ in dag.neighbors(u)]
        finish = min((ls[s] for s in succs), default=makespan)
        lf[u] = finish
        ls[u] = finish - clean_durations[u]

    eps = 1e-9
    schedules: dict[str, TaskSchedule] = {}
    critical_list: list[str] = []

    for u in order:
        succs = [nbr for nbr, _ in dag.neighbors(u)]
        total_slack = max(0.0, ls[u] - es[u])
        if abs(ls[u] - es[u]) <= eps:
            total_slack = 0.0
        min_succ_es = min((es[s] for s in succs), default=makespan)
        free_slack = max(0.0, min_succ_es - ef[u])
        if abs(free_slack) <= eps:
            free_slack = 0.0
        is_crit = total_slack <= eps
        if is_crit:
            critical_list.append(u)
        schedules[u] = TaskSchedule(
            task_id=u,
            duration=clean_durations[u],
            earliest_start=es[u],
            earliest_finish=ef[u],
            latest_start=ls[u],
            latest_finish=lf[u],
            total_slack=total_slack,
            free_slack=free_slack,
            is_critical=is_crit,
        )

    # Extract one canonical zero-gap critical path through the DAG.
    crit_set = set(critical_list)
    crit_path: list[str] = []
    start_candidates = [
        u for u in order if u in crit_set and abs(es[u]) <= eps
    ]
    if start_candidates:
        cur: str | None = start_candidates[0]
        while cur is not None:
            crit_path.append(cur)
            nxt: str | None = None
            for succ, _ in dag.neighbors(cur):
                if succ in crit_set and abs(es[succ] - ef[cur]) <= eps:
                    nxt = succ
                    break
            cur = nxt

    return CPMResult(
        makespan=makespan,
        topological_order=order,
        tasks=schedules,
        critical_tasks=tuple(critical_list),
        critical_path=tuple(crit_path),
    )
