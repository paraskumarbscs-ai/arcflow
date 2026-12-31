"""Network flow, min-cut, min-cost max-flow, and bipartite matching algorithms."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable

from arcflow.errors import InvalidEdgeError, NegativeCycleError, UnknownNodeError
from arcflow.graph import Edge, Graph


@dataclass(slots=True)
class _FlowArc:
    to: str
    rev: int
    cap: float
    cost: float
    edge_id: int | None
    is_forward: bool


@dataclass(frozen=True, slots=True)
class FlowResult:
    """Maximum flow and canonical s-t minimum cut result."""

    source: str
    sink: str
    max_flow: float
    edge_flows: dict[int, float]
    min_cut_source_side: frozenset[str]
    min_cut_sink_side: frozenset[str]
    cut_edges: tuple[Edge, ...]
    augmenting_phases: int


@dataclass(frozen=True, slots=True)
class MinCostFlowResult:
    """Minimum-cost flow result via successive shortest augmenting paths."""

    source: str
    sink: str
    flow: float
    total_cost: float
    edge_flows: dict[int, float]
    augmentations: int


@dataclass(frozen=True, slots=True)
class MatchingResult:
    """Maximum bipartite matching plus König minimum vertex cover."""

    size: int
    pairs: tuple[tuple[str, str], ...]
    left_matched: frozenset[str]
    right_matched: frozenset[str]
    minimum_vertex_cover: frozenset[str]


def _validate_flow_endpoints(graph: Graph, source: str, sink: str) -> None:
    graph.require_node(source)
    graph.require_node(sink)
    if source == sink:
        raise InvalidEdgeError(f"Source and sink must be distinct nodes, got {source!r}")


def _build_residual(
    graph: Graph,
    *,
    split_undirected: bool = False,
) -> tuple[dict[str, list[_FlowArc]], list[tuple[Edge, str, int, str | None, int | None]]]:
    adj: dict[str, list[_FlowArc]] = {n: [] for n in graph.nodes()}
    # Track (edge, fwd_owner, fwd_idx, rev_owner_for_split_undirected, rev_idx_for_split_undirected)
    records: list[tuple[Edge, str, int, str | None, int | None]] = []

    for edge in graph.edges():
        if edge.source == edge.target or edge.capacity == 0.0:
            continue
        u, v = edge.source, edge.target
        if graph.directed:
            fwd_idx = len(adj[u])
            rev_idx = len(adj[v])
            adj[u].append(_FlowArc(v, rev_idx, edge.capacity, edge.cost, edge.edge_id, True))
            adj[v].append(_FlowArc(u, fwd_idx, 0.0, -edge.cost, None, False))
            records.append((edge, u, fwd_idx, None, None))
        elif split_undirected:
            # For min-cost flow on undirected edges, split into two opposite directed pairs
            # so cancelling flow on either direction properly refunds -edge.cost.
            fwd1 = len(adj[u])
            rev1 = len(adj[v])
            adj[u].append(_FlowArc(v, rev1, edge.capacity, edge.cost, edge.edge_id, True))
            adj[v].append(_FlowArc(u, fwd1, 0.0, -edge.cost, None, False))

            fwd2 = len(adj[v])
            rev2 = len(adj[u])
            adj[v].append(_FlowArc(u, rev2, edge.capacity, edge.cost, edge.edge_id, True))
            adj[u].append(_FlowArc(v, fwd2, 0.0, -edge.cost, None, False))
            records.append((edge, u, fwd1, v, fwd2))
        else:
            # Undirected capacity edge allows flow in either orientation up to capacity.
            fwd_idx = len(adj[u])
            rev_idx = len(adj[v])
            adj[u].append(_FlowArc(v, rev_idx, edge.capacity, edge.cost, edge.edge_id, True))
            adj[v].append(_FlowArc(u, fwd_idx, edge.capacity, edge.cost, edge.edge_id, False))
            records.append((edge, u, fwd_idx, None, None))
    return adj, records


def _extract_edge_flows(
    adj: dict[str, list[_FlowArc]],
    records: list[tuple[Edge, str, int, str | None, int | None]],
    *,
    directed: bool,
) -> dict[int, float]:
    flows: dict[int, float] = {}
    for edge, owner, idx, split_owner, split_idx in records:
        arc = adj[owner][idx]
        if split_owner is not None and split_idx is not None:
            f_uv = edge.capacity - arc.cap
            f_vu = edge.capacity - adj[split_owner][split_idx].cap
            net = abs(f_uv - f_vu)
            flows[edge.edge_id] = net if net > 1e-12 else 0.0
        elif not directed:
            net = abs(edge.capacity - arc.cap)
            flows[edge.edge_id] = net if net > 1e-12 else 0.0
        else:
            used = edge.capacity - arc.cap
            flows[edge.edge_id] = used if used > 1e-12 else 0.0
    return flows


def _dinic_bfs(
    nodes: tuple[str, ...],
    adj: dict[str, list[_FlowArc]],
    source: str,
    eps: float = 1e-12,
) -> dict[str, int]:
    level: dict[str, int] = {n: -1 for n in nodes}
    level[source] = 0
    queue: deque[str] = deque([source])
    while queue:
        u = queue.popleft()
        next_lvl = level[u] + 1
        for arc in adj[u]:
            if arc.cap > eps and level[arc.to] == -1:
                level[arc.to] = next_lvl
                queue.append(arc.to)
    return level


def _dinic_blocking_flow(
    adj: dict[str, list[_FlowArc]],
    level: dict[str, int],
    source: str,
    sink: str,
    eps: float = 1e-12,
) -> float:
    """Iterative blocking flow over Dinic's level graph using current-arc pointers."""
    ptr: dict[str, int] = {u: 0 for u in adj}
    total_pushed = 0.0

    while True:
        # Stack items: (node, parent_arc_idx_from_parent)
        stack: list[tuple[str, int]] = [(source, -1)]
        while stack:
            u, _ = stack[-1]
            if u == sink:
                break
            arcs = adj[u]
            i = ptr[u]
            advanced = False
            while i < len(arcs):
                arc = arcs[i]
                if arc.cap > eps and level[arc.to] == level[u] + 1:
                    ptr[u] = i
                    stack.append((arc.to, i))
                    advanced = True
                    break
                i += 1
            if not advanced:
                ptr[u] = len(arcs)
                stack.pop()
                if stack:
                    parent, _ = stack[-1]
                    ptr[parent] += 1

        if not stack:
            break

        bottleneck = math.inf
        for k in range(1, len(stack)):
            parent = stack[k - 1][0]
            arc_idx = stack[k][1]
            cap = adj[parent][arc_idx].cap
            if cap < bottleneck:
                bottleneck = cap

        if bottleneck <= eps or math.isinf(bottleneck):
            if math.isinf(bottleneck):
                raise InvalidEdgeError("Infinite-capacity augmenting path from source to sink")
            break

        for k in range(1, len(stack)):
            parent = stack[k - 1][0]
            arc_idx = stack[k][1]
            fwd = adj[parent][arc_idx]
            fwd.cap -= bottleneck
            adj[fwd.to][fwd.rev].cap += bottleneck

        total_pushed += bottleneck

    return total_pushed


def dinic_max_flow(graph: Graph, source: str, sink: str) -> FlowResult:
    """Compute maximum s-t flow and minimum s-t cut using Dinic's algorithm."""
    _validate_flow_endpoints(graph, source, sink)
    nodes = graph.nodes()
    adj, records = _build_residual(graph, split_undirected=False)

    max_flow = 0.0
    phases = 0
    while True:
        level = _dinic_bfs(nodes, adj, source)
        if level[sink] == -1:
            break
        pushed = _dinic_blocking_flow(adj, level, source, sink)
        if pushed <= 1e-12:
            break
        max_flow += pushed
        phases += 1

    # Final reachability defines canonical s-t min cut.
    final_level = _dinic_bfs(nodes, adj, source)
    source_side = frozenset(n for n, lvl in final_level.items() if lvl != -1)
    sink_side = frozenset(n for n in nodes if n not in source_side)

    cut_edges: list[Edge] = []
    for edge in graph.edges():
        if graph.directed:
            if edge.source in source_side and edge.target in sink_side:
                cut_edges.append(edge)
        else:
            if (edge.source in source_side and edge.target in sink_side) or (
                edge.target in source_side and edge.source in sink_side
            ):
                cut_edges.append(edge)

    return FlowResult(
        source=source,
        sink=sink,
        max_flow=max_flow,
        edge_flows=_extract_edge_flows(adj, records, directed=graph.directed),
        min_cut_source_side=source_side,
        min_cut_sink_side=sink_side,
        cut_edges=tuple(cut_edges),
        augmenting_phases=phases,
    )


def min_cost_max_flow(
    graph: Graph,
    source: str,
    sink: str,
    *,
    target_flow: float | None = None,
) -> MinCostFlowResult:
    """Compute min-cost flow using SPFA successive shortest augmenting paths."""
    _validate_flow_endpoints(graph, source, sink)
    if target_flow is not None and target_flow < 0.0:
        raise InvalidEdgeError(f"target_flow must be >= 0, got {target_flow!r}")
    if not graph.directed and any(e.cost < 0.0 for e in graph.edges()):
        raise InvalidEdgeError("Undirected min-cost flow does not permit negative edge costs")

    nodes = graph.nodes()
    v_count = len(nodes)
    adj, records = _build_residual(graph, split_undirected=True)

    flow_sent = 0.0
    total_cost = 0.0
    augmentations = 0
    eps = 1e-12

    while target_flow is None or flow_sent + eps < target_flow:
        dist: dict[str, float] = {n: math.inf for n in nodes}
        parent_node: dict[str, str | None] = {n: None for n in nodes}
        parent_arc: dict[str, int] = {}
        in_queue: set[str] = {source}
        relax_count: dict[str, int] = {n: 0 for n in nodes}

        dist[source] = 0.0
        queue: deque[str] = deque([source])

        while queue:
            u = queue.popleft()
            in_queue.remove(u)
            du = dist[u]
            for idx, arc in enumerate(adj[u]):
                if arc.cap <= eps:
                    continue
                cand = du + arc.cost
                if cand + 1e-12 < dist[arc.to]:
                    dist[arc.to] = cand
                    parent_node[arc.to] = u
                    parent_arc[arc.to] = idx
                    relax_count[arc.to] += 1
                    if relax_count[arc.to] > v_count:
                        raise NegativeCycleError((arc.to,), cand)
                    if arc.to not in in_queue:
                        queue.append(arc.to)
                        in_queue.add(arc.to)

        if math.isinf(dist[sink]):
            break

        bottleneck = math.inf if target_flow is None else (target_flow - flow_sent)
        cur = sink
        while cur != source:
            p = parent_node[cur]
            if p is None:
                break
            cap = adj[p][parent_arc[cur]].cap
            if cap < bottleneck:
                bottleneck = cap
            cur = p

        if bottleneck <= eps or math.isinf(bottleneck):
            if math.isinf(bottleneck):
                raise InvalidEdgeError("Infinite-capacity augmenting path from source to sink")
            break

        cur = sink
        while cur != source:
            p = parent_node[cur]
            assert p is not None
            arc = adj[p][parent_arc[cur]]
            arc.cap -= bottleneck
            adj[cur][arc.rev].cap += bottleneck
            cur = p

        flow_sent += bottleneck
        total_cost += bottleneck * dist[sink]
        augmentations += 1

    return MinCostFlowResult(
        source=source,
        sink=sink,
        flow=flow_sent,
        total_cost=total_cost,
        edge_flows=_extract_edge_flows(adj, records, directed=graph.directed),
        augmentations=augmentations,
    )


def bipartite_matching(
    left_nodes: Iterable[str],
    right_nodes: Iterable[str],
    edges: Iterable[tuple[str, str]],
) -> MatchingResult:
    """Compute maximum bipartite matching and König minimum vertex cover."""
    left = list(dict.fromkeys(left_nodes))
    right = list(dict.fromkeys(right_nodes))
    left_set = set(left)
    right_set = set(right)

    overlap = left_set & right_set
    if overlap:
        raise InvalidEdgeError(f"Left and right partitions must be disjoint, overlap: {sorted(overlap)}")

    src = "__arcflow_src__"
    snk = "__arcflow_snk__"
    if src in left_set or src in right_set or snk in left_set or snk in right_set:
        raise InvalidEdgeError("Node IDs cannot collide with reserved flow terminals")

    network = Graph(directed=True)
    network.add_node(src)
    network.add_node(snk)
    for l_node in left:
        network.add_node(l_node)
        network.add_edge(src, l_node, capacity=1.0, auto_add_nodes=False)
    for r_node in right:
        network.add_node(r_node)
        network.add_edge(r_node, snk, capacity=1.0, auto_add_nodes=False)

    match_edge_ids: dict[int, tuple[str, str]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for l_node, r_node in edges:
        if l_node not in left_set:
            raise UnknownNodeError(l_node)
        if r_node not in right_set:
            raise UnknownNodeError(r_node)
        if (l_node, r_node) in seen_pairs:
            continue
        seen_pairs.add((l_node, r_node))
        e = network.add_edge(l_node, r_node, capacity=1.0, auto_add_nodes=False)
        match_edge_ids[e.edge_id] = (l_node, r_node)

    flow_res = dinic_max_flow(network, src, snk)

    pairs: list[tuple[str, str]] = []
    left_matched: set[str] = set()
    right_matched: set[str] = set()
    for eid, pair in match_edge_ids.items():
        if flow_res.edge_flows.get(eid, 0.0) > 0.5:
            pairs.append(pair)
            left_matched.add(pair[0])
            right_matched.add(pair[1])

    # König's theorem via final residual reachability from source:
    # Cover = (L \ S) U (R ∩ S)
    cover = (left_set - flow_res.min_cut_source_side) | (right_set & flow_res.min_cut_source_side)

    return MatchingResult(
        size=len(pairs),
        pairs=tuple(pairs),
        left_matched=frozenset(left_matched),
        right_matched=frozenset(right_matched),
        minimum_vertex_cover=frozenset(cover),
    )
