# arcflow

**Zero-dependency directed/undirected graph algorithms, network flow, matching, and CPM DAG scheduling engine in pure Python 3.**

`arcflow` implements classic combinatorial and graph-theoretic algorithms from scratch using only the Python standard library (`src/` package layout), with deterministic iteration order, iterative DFS traversals immune to Python's recursion limit, exact certificate/theorem witnesses (negative cycles, canonical `s-t` min-cuts, König minimum vertex covers), and a full CLI + DOT/Mermaid exporter.

---

## Architecture & Module Map

```mermaid
flowchart LR
  IO["io_export.py<br/>JSON / EdgeList / DOT / Mermaid"] --> G["graph.py<br/>Graph, Edge, DisjointSet"]
  G --> P["paths.py<br/>Dijkstra, A*, Bellman-Ford, Floyd-Warshall, Johnson, Kruskal, Prim"]
  G --> S["structure.py<br/>Topo Sort, Iterative Tarjan SCC, Bridges & APs, PERT/CPM"]
  G --> F["flow.py<br/>Iterative Dinic Max-Flow / Min-Cut, SPFA Min-Cost Flow, Bipartite Matching"]
  P & S & F --> CLI["cli.py<br/>Subcommands & Built-in Demos"]
```

| Module | Responsibilities | Key Highlights |
| --- | --- | --- |
| `src/arcflow/errors.py` | Domain exception hierarchy | `NegativeCycleError` (cycle + weight), `GraphCycleError`, `UnknownNodeError`, `InvalidEdgeError`, `FormatError` |
| `src/arcflow/graph.py` | Core graph & DSU primitives | Directed/undirected multigraph, reverse adjacency index, induced subgraphs, path-halving `DisjointSet` |
| `src/arcflow/paths.py` | Shortest paths & spanning forests | Dijkstra, A\*, Bellman-Ford, Floyd-Warshall, Johnson all-pairs, Kruskal & Prim MST |
| `src/arcflow/structure.py` | Connectivity & DAG scheduling | Lexicographic Kahn topo sort, iterative Tarjan SCC + condensation DAG, bridges/APs, CPM forward/backward slack |
| `src/arcflow/flow.py` | Network optimization & matching | Iterative Dinic max-flow + `s-t` min-cut, SPFA min-cost max-flow, König minimum vertex cover |
| `src/arcflow/io_export.py` | Serialization & diagrams | JSON, `#`-commented `u -> v w=... cap=... cost=...` edge lists, Graphviz DOT & Mermaid flowcharts |
| `src/arcflow/cli.py` | CLI & preset runners | `inspect`, `shortest-path`, `mst`, `scc`, `topo`, `cpm`, `maxflow`, `mincost`, `match`, `export`, `demo` |

---

## Algorithm Catalog & Complexity

| Family | Function | Complexity | Witness / Design Notes |
| --- | --- | --- | --- |
| Single-Source Shortest Path | `dijkstra` | $O((V + E)\log V)$ | Binary heap with monotonic sequence tie-breaking; rejects negative weights upfront |
| Heuristic Search | `astar` | $O((V + E)\log V)$ | Pluggable `heuristic(u, v)` + `explored_nodes` telemetry |
| Negative-Weight SSSP | `bellman_ford` | $O(V \cdot E)$ | Early-stops when relaxed; walks $V$ predecessor links to extract the exact negative cycle |
| Sparse All-Pairs | `johnson` | $O(V^2 \log V + V E)$ | Virtual-source potentials $h(v)$ via Bellman-Ford followed by $V$ non-negative Dijkstra passes |
| Dense All-Pairs | `floyd_warshall` | $O(V^3)$ | Next-hop matrix for path reconstruction + diagonal negative-cycle check |
| Minimum Spanning Forest | `kruskal_mst`, `prim_mst` | $O(E \log E)$ | Handles disconnected components (`is_spanning`, `components` count) and parallel edges |
| Topological Order | `topological_sort` | $O((V + E)\log V)$ | Min-heap Kahn ordering for deterministic lexicographic output; 3-color iterative DFS cycle witness |
| Strongly Connected Components | `strongly_connected_components` | $O(V + E)$ | Iterative Tarjan stack (tested on 2,500-node chains); outputs topological condensation DAG |
| Biconnectivity | `find_bridges_and_articulation_points` | $O(V + E)$ | Tracks `parent_edge_id` instead of parent node so parallel edges are never misclassified as bridges |
| Critical Path Method | `critical_path_schedule` | $O(V + E)$ | Computes `ES`, `EF`, `LS`, `LF`, `total_slack`, `free_slack`, `makespan`, and critical path |
| Max Flow / Min Cut | `dinic_max_flow` | $O(V^2 E)$ | BFS level graph + iterative DFS blocking flow with current-arc pointers + final residual `s-t` cut |
| Min-Cost Max Flow | `min_cost_max_flow` | $O(F \cdot V E)$ | SPFA successive shortest paths; splits undirected edges into paired opposite arcs so cancellation refunds `-cost` |
| Bipartite Matching | `bipartite_matching` | $O(E \sqrt{V})$ | Unit-capacity Dinic network plus König theorem minimum vertex cover $(L \setminus S) \cup (R \cap S)$ |

---

## Quick Start

### Python API

```python
from arcflow import (
    Graph,
    bipartite_matching,
    critical_path_schedule,
    dinic_max_flow,
    min_cost_max_flow,
    shortest_path,
)

# 1. Shortest path routing
net = Graph(directed=True)
net.add_edge("Edge-GW", "Core-B", weight=2.0)
net.add_edge("Core-B", "Core-A", weight=1.0)
net.add_edge("Core-A", "Transit-1", weight=5.0)
net.add_edge("Transit-1", "Region-East", weight=3.0)
route = shortest_path(net, "Edge-GW", "Region-East")
# route.distance == 11.0, route.path == ("Edge-GW", "Core-B", "Core-A", "Transit-1", "Region-East")

# 2. Max-flow / min-cut & min-cost flow
flow_net = Graph(directed=True)
flow_net.add_edge("S", "A", capacity=4, cost=1)
flow_net.add_edge("S", "B", capacity=2, cost=5)
flow_net.add_edge("A", "B", capacity=2, cost=1)
flow_net.add_edge("A", "T", capacity=2, cost=6)
flow_net.add_edge("B", "T", capacity=5, cost=2)

mf = dinic_max_flow(flow_net, "S", "T")          # mf.max_flow == 6.0
mcf = min_cost_max_flow(flow_net, "S", "T")      # mcf.total_cost == 36.0

# 3. Critical Path Method (CPM) DAG scheduling
cpm = critical_path_schedule(
    durations={"fetch": 2, "codegen": 3, "core": 5, "cli": 2, "test": 4},
    dependencies=[("fetch", "codegen"), ("codegen", "core"), ("codegen", "cli"), ("core", "test"), ("cli", "test")],
)
# cpm.makespan == 14.0, cpm.critical_path == ("fetch", "codegen", "core", "test")

# 4. Bipartite matching + König minimum vertex cover
match = bipartite_matching(
    ["W1", "W2", "W3"],
    ["J1", "J2", "J3"],
    [("W1", "J1"), ("W1", "J2"), ("W2", "J2"), ("W3", "J3")],
)
# match.size == len(match.minimum_vertex_cover) == 3
```

### CLI Usage

Install in editable mode (`pip install -e .`) or run directly from the repository with `PYTHONPATH=src`:

```bash
# Built-in deterministic demos
python -m arcflow demo routing --json
python -m arcflow demo logistics --json
python -m arcflow demo build-dag --json
python -m arcflow demo matching --json

# Graph inspection & optimization from files (.json or edge list)
python -m arcflow inspect network.json --json
python -m arcflow shortest-path network.json --source S --target T --algo johnson --json
python -m arcflow maxflow network.json --source S --sink T --json
python -m arcflow mincost network.json --source S --sink T --flow 5 --json
python -m arcflow mst roads.edgelist --undirected --algo prim --json
python -m arcflow cpm build.json --json
python -m arcflow match assignments.json --json

# Export highlighted min-cut or shortest path to Graphviz DOT or Mermaid
python -m arcflow export network.json --to dot --highlight-cut S T -o cut.dot
python -m arcflow export network.json --to mermaid --highlight-path S T
```

---

## Design Decisions

1. **Iterative Depth-First Traversals Everywhere**: Python's default recursion frame limit (~1,000) causes recursive Tarjan SCC, bridge discovery, and Dinic blocking-flow implementations to crash on tall pipelines. `arcflow` keeps explicit call-frame stacks across `strongly_connected_components`, `find_bridges_and_articulation_points`, `_find_directed_cycle`, and `_dinic_blocking_flow`, verified on 1,500–2,500-node chains.
2. **Parallel-Edge-Safe Biconnectivity**: Tracking `parent_edge_id` rather than `parent_node` ensures a multi-edge between two vertices registers as a 2-edge cycle rather than a false bridge.
3. **Symmetric Undirected Min-Cost Cancellation**: In min-cost flow on undirected graphs, sharing a single paired arc with `+cost` in both directions fails to refund `-cost` when flow cancels. `min_cost_max_flow` splits each undirected edge into two independent directed residual pairs (`split_undirected=True`) so cancellations strictly refund `-edge.cost`.
4. **Constructive Theorem Witnesses**: Every core solver emits verifiable proof witnesses—exact negative cycles, canonical saturated `s-t` cut partitions, and König vertex covers derived directly from Dinic's final residual reachability.

---

## Running Tests

```bash
python -m unittest discover -s tests -t . -v
```

---

## License

[MIT](LICENSE) © 2026 Paras Kumar
