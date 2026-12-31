"""arcflow — Pure-Python graph, shortest-path, network-flow, and DAG scheduling library."""

from __future__ import annotations

from arcflow.errors import (
    ArcFlowError,
    FormatError,
    GraphCycleError,
    InvalidEdgeError,
    NegativeCycleError,
    UnknownNodeError,
)
from arcflow.flow import (
    FlowResult,
    MatchingResult,
    MinCostFlowResult,
    bipartite_matching,
    dinic_max_flow,
    min_cost_max_flow,
)
from arcflow.graph import DisjointSet, Edge, Graph
from arcflow.paths import (
    AllPairsResult,
    MSTResult,
    PathResult,
    ShortestPathTree,
    astar,
    bellman_ford,
    dijkstra,
    floyd_warshall,
    johnson,
    kruskal_mst,
    prim_mst,
    shortest_path,
)
from arcflow.structure import (
    CPMResult,
    ConnectivityReport,
    SCCResult,
    TaskSchedule,
    critical_path_schedule,
    find_bridges_and_articulation_points,
    strongly_connected_components,
    topological_sort,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AllPairsResult",
    "ArcFlowError",
    "CPMResult",
    "ConnectivityReport",
    "DisjointSet",
    "Edge",
    "FlowResult",
    "FormatError",
    "Graph",
    "GraphCycleError",
    "InvalidEdgeError",
    "MSTResult",
    "MatchingResult",
    "MinCostFlowResult",
    "NegativeCycleError",
    "PathResult",
    "SCCResult",
    "ShortestPathTree",
    "TaskSchedule",
    "UnknownNodeError",
    "astar",
    "bellman_ford",
    "bipartite_matching",
    "critical_path_schedule",
    "dinic_max_flow",
    "dijkstra",
    "find_bridges_and_articulation_points",
    "floyd_warshall",
    "johnson",
    "kruskal_mst",
    "min_cost_max_flow",
    "prim_mst",
    "shortest_path",
    "strongly_connected_components",
    "topological_sort",
]
