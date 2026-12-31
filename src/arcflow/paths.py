"""Shortest-path and minimum-spanning-tree algorithms."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, overload

from arcflow.errors import InvalidEdgeError, NegativeCycleError
from arcflow.graph import DisjointSet, Edge, Graph


@dataclass(frozen=True, slots=True)
class PathResult:
    """Point-to-point shortest path outcome."""

    source: str
    target: str
    distance: float
    path: tuple[str, ...]
    reachable: bool
    explored_nodes: int


@dataclass(frozen=True, slots=True)
class ShortestPathTree:
    """Single-source shortest-path tree with path reconstruction."""

    source: str
    distances: dict[str, float]
    predecessors: dict[str, str | None]
    explored_nodes: int

    def path_to(self, target: str) -> tuple[str, ...]:
        if target not in self.distances:
            raise KeyError(f"Unknown target node {target!r}")
        if math.isinf(self.distances[target]):
            return ()
        rev: list[str] = []
        cur: str | None = target
        seen: set[str] = set()
        while cur is not None:
            if cur in seen:
                break
            seen.add(cur)
            rev.append(cur)
            if cur == self.source:
                break
            cur = self.predecessors.get(cur)
        rev.reverse()
        return tuple(rev) if rev and rev[0] == self.source else ()


@dataclass(frozen=True, slots=True)
class AllPairsResult:
    """All-pairs shortest-path distance matrix and next-hop table."""

    nodes: tuple[str, ...]
    distances: dict[str, dict[str, float]]
    next_hop: dict[str, dict[str, str | None]]

    def path_between(self, source: str, target: str) -> tuple[str, ...]:
        if source not in self.distances or target not in self.distances:
            raise KeyError(f"Unknown node in pair ({source!r}, {target!r})")
        if math.isinf(self.distances[source][target]):
            return ()
        if source == target:
            return (source,)
        nxt = self.next_hop[source][target]
        if nxt is None:
            return ()
        path = [source]
        cur: str | None = nxt
        limit = len(self.nodes) + 1
        while cur is not None and len(path) <= limit:
            path.append(cur)
            if cur == target:
                return tuple(path)
            cur = self.next_hop[cur][target]
        return ()


@dataclass(frozen=True, slots=True)
class MSTResult:
    """Minimum spanning tree / forest result."""

    edges: tuple[Edge, ...]
    total_weight: float
    components: int
    is_spanning: bool


def _ensure_non_negative_weights(graph: Graph, algo_name: str) -> None:
    for edge in graph.edges():
        if edge.weight < 0.0:
            raise InvalidEdgeError(
                f"{algo_name} requires non-negative edge weights (found {edge.weight:g} on {edge.source}->{edge.target})"
            )


def _reconstruct_path(source: str, target: str, predecessors: dict[str, str | None]) -> tuple[str, ...]:
    rev: list[str] = []
    cur: str | None = target
    while cur is not None:
        rev.append(cur)
        if cur == source:
            break
        cur = predecessors.get(cur)
    rev.reverse()
    return tuple(rev) if rev and rev[0] == source else ()


@overload
def dijkstra(graph: Graph, source: str, target: None = None) -> ShortestPathTree: ...


@overload
def dijkstra(graph: Graph, source: str, target: str) -> PathResult: ...


def dijkstra(graph: Graph, source: str, target: str | None = None) -> ShortestPathTree | PathResult:
    """Run binary-heap Dijkstra from ``source`` (or early-stop at ``target``)."""
    graph.require_node(source)
    if target is not None:
        graph.require_node(target)
    _ensure_non_negative_weights(graph, "Dijkstra")

    distances: dict[str, float] = {n: math.inf for n in graph.nodes()}
    predecessors: dict[str, str | None] = {n: None for n in graph.nodes()}
    distances[source] = 0.0

    heap: list[tuple[float, int, str]] = [(0.0, 0, source)]
    seq = 1
    explored = 0
    settled: set[str] = set()

    while heap:
        dist_u, _, u = heapq.heappop(heap)
        if u in settled:
            continue
        settled.add(u)
        explored += 1

        if target is not None and u == target:
            return PathResult(
                source=source,
                target=target,
                distance=dist_u,
                path=_reconstruct_path(source, target, predecessors),
                reachable=True,
                explored_nodes=explored,
            )

        for v, edge in graph.neighbors(u):
            if v in settled:
                continue
            cand = dist_u + edge.weight
            if cand < distances[v]:
                distances[v] = cand
                predecessors[v] = u
                heapq.heappush(heap, (cand, seq, v))
                seq += 1

    if target is not None:
        return PathResult(
            source=source,
            target=target,
            distance=math.inf,
            path=(),
            reachable=False,
            explored_nodes=explored,
        )
    return ShortestPathTree(
        source=source,
        distances=distances,
        predecessors=predecessors,
        explored_nodes=explored,
    )


def astar(
    graph: Graph,
    source: str,
    target: str,
    heuristic: Callable[[str, str], float] | None = None,
) -> PathResult:
    """Run A* search from ``source`` to ``target`` with an optional admissible heuristic."""
    graph.require_node(source)
    graph.require_node(target)
    _ensure_non_negative_weights(graph, "A*")

    h_fn = heuristic if heuristic is not None else (lambda _u, _v: 0.0)
    g_score: dict[str, float] = {source: 0.0}
    predecessors: dict[str, str | None] = {source: None}
    closed: set[str] = set()

    start_h = max(0.0, float(h_fn(source, target)))
    heap: list[tuple[float, float, int, str]] = [(start_h, 0.0, 0, source)]
    seq = 1
    explored = 0

    while heap:
        _, g_u, _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        explored += 1

        if u == target:
            return PathResult(
                source=source,
                target=target,
                distance=g_u,
                path=_reconstruct_path(source, target, predecessors),
                reachable=True,
                explored_nodes=explored,
            )

        for v, edge in graph.neighbors(u):
            if v in closed:
                continue
            tentative = g_u + edge.weight
            if tentative < g_score.get(v, math.inf):
                g_score[v] = tentative
                predecessors[v] = u
                f_score = tentative + float(h_fn(v, target))
                heapq.heappush(heap, (f_score, tentative, seq, v))
                seq += 1

    return PathResult(
        source=source,
        target=target,
        distance=math.inf,
        path=(),
        reachable=False,
        explored_nodes=explored,
    )


def _extract_negative_cycle(
    start_node: str,
    predecessors: dict[str, str | None],
    pred_weight: dict[str, float],
    node_count: int,
) -> tuple[tuple[str, ...], float]:
    cur: str | None = start_node
    for _ in range(node_count):
        if cur is None:
            break
        cur = predecessors.get(cur)
    if cur is None:
        return ((), 0.0)

    cycle_rev = [cur]
    total_weight = 0.0
    step = predecessors.get(cur)
    total_weight += pred_weight.get(cur, 0.0)
    seen = {cur}
    while step is not None and step != cur and step not in seen:
        seen.add(step)
        cycle_rev.append(step)
        total_weight += pred_weight.get(step, 0.0)
        step = predecessors.get(step)

    if step == cur:
        cycle_rev.append(cur)
        cycle_rev.reverse()
        return (tuple(cycle_rev), total_weight)
    cycle_rev.reverse()
    return (tuple(cycle_rev), total_weight)


def bellman_ford(graph: Graph, source: str) -> ShortestPathTree:
    """Run Bellman-Ford shortest paths, extracting exact negative cycles if present."""
    graph.require_node(source)
    nodes = graph.nodes()
    v_count = len(nodes)

    distances: dict[str, float] = {n: math.inf for n in nodes}
    predecessors: dict[str, str | None] = {n: None for n in nodes}
    pred_weight: dict[str, float] = {}
    distances[source] = 0.0

    # Build directed relaxation arcs so undirected graphs are relaxed symmetrically.
    arcs: list[tuple[str, str, float]] = []
    for edge in graph.edges():
        arcs.append((edge.source, edge.target, edge.weight))
        if not graph.directed and edge.source != edge.target:
            arcs.append((edge.target, edge.source, edge.weight))

    for _ in range(max(0, v_count - 1)):
        changed = False
        for u, v, w in arcs:
            du = distances[u]
            if not math.isinf(du) and du + w < distances[v]:
                distances[v] = du + w
                predecessors[v] = u
                pred_weight[v] = w
                changed = True
        if not changed:
            return ShortestPathTree(
                source=source,
                distances=distances,
                predecessors=predecessors,
                explored_nodes=sum(1 for d in distances.values() if not math.isinf(d)),
            )

    for u, v, w in arcs:
        du = distances[u]
        if not math.isinf(du) and du + w < distances[v]:
            predecessors[v] = u
            pred_weight[v] = w
            cycle, weight = _extract_negative_cycle(v, predecessors, pred_weight, v_count)
            raise NegativeCycleError(cycle, weight)

    return ShortestPathTree(
        source=source,
        distances=distances,
        predecessors=predecessors,
        explored_nodes=sum(1 for d in distances.values() if not math.isinf(d)),
    )


def floyd_warshall(graph: Graph) -> AllPairsResult:
    """Compute dense all-pairs shortest paths via Floyd-Warshall."""
    nodes = graph.nodes()
    dist: dict[str, dict[str, float]] = {
        u: {v: (0.0 if u == v else math.inf) for v in nodes} for u in nodes
    }
    nxt: dict[str, dict[str, str | None]] = {
        u: {v: (u if u == v else None) for v in nodes} for u in nodes
    }

    for edge in graph.edges():
        pairs = [(edge.source, edge.target)]
        if not graph.directed and edge.source != edge.target:
            pairs.append((edge.target, edge.source))
        for u, v in pairs:
            if edge.weight < dist[u][v]:
                dist[u][v] = edge.weight
                nxt[u][v] = v

    for k in nodes:
        dk = dist[k]
        for i in nodes:
            dik = dist[i][k]
            if math.isinf(dik):
                continue
            di = dist[i]
            ni = nxt[i]
            nik = ni[k]
            for j in nodes:
                cand = dik + dk[j]
                if cand < di[j]:
                    di[j] = cand
                    ni[j] = nik

    for v in nodes:
        if dist[v][v] < 0.0:
            cycle = _trace_fw_cycle(v, nxt, len(nodes))
            raise NegativeCycleError(cycle, dist[v][v])

    return AllPairsResult(nodes=nodes, distances=dist, next_hop=nxt)


def _trace_fw_cycle(
    start: str,
    nxt: dict[str, dict[str, str | None]],
    limit: int,
) -> tuple[str, ...]:
    path = [start]
    cur = nxt[start][start]
    seen = {start}
    steps = 0
    while cur is not None and cur not in seen and steps < limit:
        path.append(cur)
        seen.add(cur)
        cur = nxt[cur][start]
        steps += 1
    if cur == start:
        path.append(start)
    return tuple(path)


def johnson(graph: Graph) -> AllPairsResult:
    """Compute sparse all-pairs shortest paths via Johnson's potential reweighting."""
    nodes = graph.nodes()
    v_count = len(nodes)
    if v_count == 0:
        return AllPairsResult(nodes=(), distances={}, next_hop={})

    # Virtual source with 0-weight arcs to every node corresponds to initial h[v] = 0.
    h: dict[str, float] = {n: 0.0 for n in nodes}
    predecessors: dict[str, str | None] = {n: None for n in nodes}
    pred_weight: dict[str, float] = {}

    arcs: list[tuple[str, str, float]] = []
    for edge in graph.edges():
        arcs.append((edge.source, edge.target, edge.weight))
        if not graph.directed and edge.source != edge.target:
            arcs.append((edge.target, edge.source, edge.weight))

    for _ in range(v_count):
        changed = False
        for u, v, w in arcs:
            if h[u] + w < h[v]:
                h[v] = h[u] + w
                predecessors[v] = u
                pred_weight[v] = w
                changed = True
        if not changed:
            break

    for u, v, w in arcs:
        if h[u] + w < h[v]:
            predecessors[v] = u
            pred_weight[v] = w
            cycle, weight = _extract_negative_cycle(v, predecessors, pred_weight, v_count + 1)
            raise NegativeCycleError(cycle, weight)

    reweighted = Graph(directed=True)
    reweighted.add_nodes_from(nodes)
    for u, v, w in arcs:
        # Clamp tiny negative IEEE-754 rounding noise around 0.0
        rw = max(0.0, w + h[u] - h[v])
        reweighted.add_edge(u, v, weight=rw, auto_add_nodes=False)

    distances: dict[str, dict[str, float]] = {}
    nxt: dict[str, dict[str, str | None]] = {
        u: {v: (u if u == v else None) for v in nodes} for u in nodes
    }

    for src in nodes:
        tree = dijkstra(reweighted, src)
        row: dict[str, float] = {}
        for dst in nodes:
            if math.isinf(tree.distances[dst]):
                row[dst] = math.inf
            else:
                row[dst] = tree.distances[dst] - h[src] + h[dst]
                if src != dst:
                    path = tree.path_to(dst)
                    if len(path) >= 2:
                        nxt[src][dst] = path[1]
        distances[src] = row

    return AllPairsResult(nodes=nodes, distances=distances, next_hop=nxt)


def shortest_path(
    graph: Graph,
    source: str,
    target: str,
    *,
    algorithm: str = "auto",
) -> PathResult:
    """Unified point-to-point shortest-path dispatcher."""
    graph.require_node(source)
    graph.require_node(target)

    mode = algorithm.lower()
    if mode == "auto":
        has_negative = any(e.weight < 0.0 for e in graph.edges())
        mode = "bellman-ford" if has_negative else "dijkstra"

    if mode == "dijkstra":
        return dijkstra(graph, source, target=target)
    if mode == "astar":
        return astar(graph, source, target)
    if mode == "bellman-ford":
        tree = bellman_ford(graph, source)
        dist = tree.distances[target]
        return PathResult(
            source=source,
            target=target,
            distance=dist,
            path=tree.path_to(target),
            reachable=not math.isinf(dist),
            explored_nodes=tree.explored_nodes,
        )
    if mode == "johnson":
        all_pairs = johnson(graph)
        dist = all_pairs.distances[source][target]
        return PathResult(
            source=source,
            target=target,
            distance=dist,
            path=all_pairs.path_between(source, target),
            reachable=not math.isinf(dist),
            explored_nodes=graph.node_count,
        )
    raise ValueError(f"Unsupported shortest-path algorithm: {algorithm!r}")


def kruskal_mst(graph: Graph) -> MSTResult:
    """Compute minimum spanning tree (or forest) using Kruskal's algorithm."""
    nodes = graph.nodes()
    if not nodes:
        return MSTResult(edges=(), total_weight=0.0, components=0, is_spanning=True)

    dsu = DisjointSet(nodes)
    sorted_edges = sorted(graph.edges(), key=lambda e: (e.weight, e.edge_id))
    chosen: list[Edge] = []
    total = 0.0

    for edge in sorted_edges:
        if edge.source == edge.target:
            continue
        if dsu.union(edge.source, edge.target):
            chosen.append(edge)
            total += edge.weight

    comps = dsu.component_count
    return MSTResult(
        edges=tuple(chosen),
        total_weight=total,
        components=comps,
        is_spanning=comps <= 1,
    )


def prim_mst(graph: Graph, start: str | None = None) -> MSTResult:
    """Compute minimum spanning tree (or forest) using Prim's algorithm."""
    nodes = graph.nodes()
    if not nodes:
        return MSTResult(edges=(), total_weight=0.0, components=0, is_spanning=True)

    if start is not None:
        graph.require_node(start)
        ordered_starts = [start] + [n for n in nodes if n != start]
    else:
        ordered_starts = list(nodes)

    # Undirected adjacency projection so directed input graphs still yield spanning forests.
    adj: dict[str, list[tuple[str, Edge]]] = {n: [] for n in nodes}
    for edge in graph.edges():
        if edge.source == edge.target:
            continue
        adj[edge.source].append((edge.target, edge))
        adj[edge.target].append((edge.source, edge))

    visited: set[str] = set()
    chosen: list[Edge] = []
    total = 0.0
    components = 0

    for root in ordered_starts:
        if root in visited:
            continue
        components += 1
        visited.add(root)
        heap: list[tuple[float, int, str, Edge]] = []
        for nbr, edge in adj[root]:
            if nbr not in visited:
                heapq.heappush(heap, (edge.weight, edge.edge_id, nbr, edge))

        while heap:
            weight, _, node, edge = heapq.heappop(heap)
            if node in visited:
                continue
            visited.add(node)
            chosen.append(edge)
            total += weight
            for nbr, nxt_edge in adj[node]:
                if nbr not in visited:
                    heapq.heappush(heap, (nxt_edge.weight, nxt_edge.edge_id, nbr, nxt_edge))

    return MSTResult(
        edges=tuple(chosen),
        total_weight=total,
        components=components,
        is_spanning=components <= 1,
    )
