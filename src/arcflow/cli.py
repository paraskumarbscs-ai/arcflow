"""Command-line interface and built-in deterministic graph demos for arcflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from arcflow.errors import ArcFlowError
from arcflow.flow import bipartite_matching, dinic_max_flow, min_cost_max_flow
from arcflow.graph import Graph
from arcflow.io_export import (
    dumps_json,
    load_bipartite_json,
    load_cpm_json,
    load_graph_file,
    to_dot,
    to_mermaid,
)
from arcflow.paths import kruskal_mst, prim_mst, shortest_path
from arcflow.structure import (
    critical_path_schedule,
    find_bridges_and_articulation_points,
    strongly_connected_components,
    topological_sort,
)


def _edge_ids_for_path(graph: Graph, path: tuple[str, ...]) -> list[int]:
    ids: list[int] = []
    for u, v in zip(path, path[1:]):
        best_id: int | None = None
        best_w = float("inf")
        for nbr, edge in graph.neighbors(u):
            if nbr == v and edge.weight < best_w:
                best_w = edge.weight
                best_id = edge.edge_id
        if best_id is not None:
            ids.append(best_id)
    return ids


def _run_demo(preset: str) -> dict[str, Any]:
    if preset == "routing":
        g = Graph(directed=True)
        edges = [
            ("Edge-GW", "Core-A", 4.0),
            ("Edge-GW", "Core-B", 2.0),
            ("Core-B", "Core-A", 1.0),
            ("Core-A", "Transit-1", 5.0),
            ("Core-B", "Transit-2", 8.0),
            ("Transit-1", "Region-East", 3.0),
            ("Transit-2", "Region-East", 2.0),
            ("Transit-1", "Transit-2", 1.0),
        ]
        for u, v, w in edges:
            g.add_edge(u, v, weight=w)
        res = shortest_path(g, "Edge-GW", "Region-East")
        return {
            "preset": "routing",
            "algorithm": "dijkstra",
            "source": res.source,
            "target": res.target,
            "distance": res.distance,
            "path": list(res.path),
            "explored_nodes": res.explored_nodes,
        }

    if preset == "logistics":
        g = Graph(directed=True)
        lanes = [
            ("Factory", "Hub-North", 10.0, 3.0),
            ("Factory", "Hub-South", 8.0, 2.0),
            ("Hub-North", "Depot-1", 6.0, 4.0),
            ("Hub-North", "Hub-South", 4.0, 1.0),
            ("Hub-South", "Depot-1", 5.0, 2.0),
            ("Hub-South", "Depot-2", 7.0, 5.0),
            ("Depot-1", "Port", 9.0, 2.0),
            ("Depot-2", "Port", 8.0, 1.0),
        ]
        for u, v, cap, cost in lanes:
            g.add_edge(u, v, capacity=cap, cost=cost)
        mf = dinic_max_flow(g, "Factory", "Port")
        mcf = min_cost_max_flow(g, "Factory", "Port")
        return {
            "preset": "logistics",
            "max_flow": mf.max_flow,
            "min_cut_edges": [f"{e.source}->{e.target}" for e in mf.cut_edges],
            "min_cost_total": mcf.total_cost,
            "augmentations": mcf.augmentations,
        }

    if preset == "build-dag":
        durations = {
            "fetch-deps": 2.0,
            "codegen": 3.0,
            "compile-core": 5.0,
            "compile-cli": 2.0,
            "unit-tests": 4.0,
            "lint": 1.5,
            "package": 2.0,
        }
        deps = [
            ("fetch-deps", "codegen"),
            ("fetch-deps", "lint"),
            ("codegen", "compile-core"),
            ("codegen", "compile-cli"),
            ("compile-core", "unit-tests"),
            ("compile-cli", "unit-tests"),
            ("unit-tests", "package"),
            ("lint", "package"),
        ]
        cpm = critical_path_schedule(durations, deps)
        return {
            "preset": "build-dag",
            "makespan": cpm.makespan,
            "topological_order": list(cpm.topological_order),
            "critical_path": list(cpm.critical_path),
            "slack": {tid: round(t.total_slack, 6) for tid, t in cpm.tasks.items()},
        }

    if preset == "matching":
        left = ["Worker-A", "Worker-B", "Worker-C", "Worker-D"]
        right = ["Job-1", "Job-2", "Job-3", "Job-4"]
        edges = [
            ("Worker-A", "Job-1"),
            ("Worker-A", "Job-2"),
            ("Worker-B", "Job-2"),
            ("Worker-C", "Job-1"),
            ("Worker-C", "Job-3"),
            ("Worker-D", "Job-3"),
            ("Worker-D", "Job-4"),
        ]
        match = bipartite_matching(left, right, edges)
        return {
            "preset": "matching",
            "matching_size": match.size,
            "pairs": [list(p) for p in match.pairs],
            "minimum_vertex_cover": sorted(match.minimum_vertex_cover),
        }

    raise ValueError(f"Unknown demo preset: {preset!r}")


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    for key, val in payload.items():
        if isinstance(val, (dict, list)):
            print(f"{key}: {json.dumps(val)}")
        else:
            print(f"{key}: {val}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arcflow",
        description="Graph algorithms, network flow, matching, and CPM DAG scheduling CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_graph_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("file", help="Path to graph file (.json or edge list)")
        p.add_argument("--format", choices=["auto", "json", "edgelist"], default="auto")
        p.add_argument("--undirected", action="store_true", help="Treat edge list as undirected")
        p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_inspect = sub.add_parser("inspect", help="Inspect node/edge stats, SCCs, and bridges")
    add_graph_opts(p_inspect)

    p_sp = sub.add_parser("shortest-path", help="Compute shortest paths from a source")
    add_graph_opts(p_sp)
    p_sp.add_argument("--source", required=True)
    p_sp.add_argument("--target", required=True)
    p_sp.add_argument(
        "--algo",
        choices=["auto", "dijkstra", "astar", "bellman-ford", "johnson"],
        default="auto",
    )

    p_mst = sub.add_parser("mst", help="Compute minimum spanning tree / forest")
    add_graph_opts(p_mst)
    p_mst.add_argument("--algo", choices=["kruskal", "prim"], default="kruskal")
    p_mst.add_argument("--start", default=None)

    p_scc = sub.add_parser("scc", help="Compute Tarjan strongly connected components")
    add_graph_opts(p_scc)

    p_topo = sub.add_parser("topo", help="Compute topological ordering of a DAG")
    add_graph_opts(p_topo)

    p_cpm = sub.add_parser("cpm", help="Compute Critical Path Method schedule from task JSON")
    p_cpm.add_argument("file", help="Path to CPM JSON file")
    p_cpm.add_argument("--json", action="store_true", dest="as_json")

    p_mf = sub.add_parser("maxflow", help="Compute Dinic max-flow and s-t min-cut")
    add_graph_opts(p_mf)
    p_mf.add_argument("--source", required=True)
    p_mf.add_argument("--sink", required=True)

    p_mcf = sub.add_parser("mincost", help="Compute min-cost max-flow")
    add_graph_opts(p_mcf)
    p_mcf.add_argument("--source", required=True)
    p_mcf.add_argument("--sink", required=True)
    p_mcf.add_argument("--flow", type=float, default=None, dest="target_flow")

    p_match = sub.add_parser("match", help="Compute maximum bipartite matching and vertex cover")
    p_match.add_argument("file", help="Path to bipartite JSON file")
    p_match.add_argument("--json", action="store_true", dest="as_json")

    p_exp = sub.add_parser("export", help="Export graph to DOT, Mermaid, or JSON")
    p_exp.add_argument("file")
    p_exp.add_argument("--format", choices=["auto", "json", "edgelist"], default="auto")
    p_exp.add_argument("--undirected", action="store_true")
    p_exp.add_argument("--to", choices=["dot", "mermaid", "json"], required=True)
    p_exp.add_argument("--highlight-path", nargs=2, metavar=("SOURCE", "TARGET"))
    p_exp.add_argument("--highlight-cut", nargs=2, metavar=("SOURCE", "SINK"))
    p_exp.add_argument("-o", "--output", default=None)

    p_demo = sub.add_parser("demo", help="Run built-in deterministic graph algorithm demos")
    p_demo.add_argument("preset", choices=["routing", "logistics", "build-dag", "matching"])
    p_demo.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            _emit(_run_demo(args.preset), as_json=args.as_json)
            return 0

        if args.command == "cpm":
            text = Path(args.file).read_text(encoding="utf-8")
            durations, deps = load_cpm_json(text)
            cpm = critical_path_schedule(durations, deps)
            payload = {
                "makespan": cpm.makespan,
                "topological_order": list(cpm.topological_order),
                "critical_tasks": list(cpm.critical_tasks),
                "critical_path": list(cpm.critical_path),
                "tasks": {
                    tid: {
                        "duration": t.duration,
                        "es": t.earliest_start,
                        "ef": t.earliest_finish,
                        "ls": t.latest_start,
                        "lf": t.latest_finish,
                        "total_slack": t.total_slack,
                        "free_slack": t.free_slack,
                    }
                    for tid, t in cpm.tasks.items()
                },
            }
            _emit(payload, as_json=args.as_json)
            return 0

        if args.command == "match":
            text = Path(args.file).read_text(encoding="utf-8")
            left, right, edges = load_bipartite_json(text)
            res = bipartite_matching(left, right, edges)
            payload = {
                "size": res.size,
                "pairs": [list(p) for p in res.pairs],
                "minimum_vertex_cover": sorted(res.minimum_vertex_cover),
            }
            _emit(payload, as_json=args.as_json)
            return 0

        graph = load_graph_file(args.file, fmt=args.format, directed=not args.undirected)

        if args.command == "inspect":
            conn = find_bridges_and_articulation_points(graph)
            payload: dict[str, Any] = {
                "directed": graph.directed,
                "nodes": graph.node_count,
                "edges": graph.edge_count,
                "density": round(graph.density(), 6),
                "connected_components": len(conn.connected_components),
                "bridges": [f"{e.source}->{e.target}" for e in conn.bridges],
                "articulation_points": list(conn.articulation_points),
            }
            if graph.directed:
                scc_res = strongly_connected_components(graph)
                payload["sccs"] = len(scc_res.components)
            _emit(payload, as_json=args.as_json)
            return 0

        if args.command == "shortest-path":
            res = shortest_path(graph, args.source, args.target, algorithm=args.algo)
            payload = {
                "source": res.source,
                "target": res.target,
                "reachable": res.reachable,
                "distance": res.distance if res.reachable else None,
                "path": list(res.path),
                "explored_nodes": res.explored_nodes,
            }
            _emit(payload, as_json=args.as_json)
            return 0

        if args.command == "mst":
            res = (
                kruskal_mst(graph)
                if args.algo == "kruskal"
                else prim_mst(graph, start=args.start)
            )
            payload = {
                "algorithm": args.algo,
                "total_weight": res.total_weight,
                "components": res.components,
                "is_spanning": res.is_spanning,
                "edges": [
                    {"source": e.source, "target": e.target, "weight": e.weight}
                    for e in res.edges
                ],
            }
            _emit(payload, as_json=args.as_json)
            return 0

        if args.command == "scc":
            res = strongly_connected_components(graph)
            payload = {
                "component_count": len(res.components),
                "components": [list(c) for c in res.components],
                "condensation_edges": [
                    [e.source, e.target] for e in res.condensation.edges()
                ],
            }
            _emit(payload, as_json=args.as_json)
            return 0

        if args.command == "topo":
            order = topological_sort(graph)
            _emit({"topological_order": list(order)}, as_json=args.as_json)
            return 0

        if args.command == "maxflow":
            res = dinic_max_flow(graph, args.source, args.sink)
            payload = {
                "source": res.source,
                "sink": res.sink,
                "max_flow": res.max_flow,
                "augmenting_phases": res.augmenting_phases,
                "min_cut_source_side": sorted(res.min_cut_source_side),
                "min_cut_sink_side": sorted(res.min_cut_sink_side),
                "cut_edges": [
                    {"source": e.source, "target": e.target, "capacity": e.capacity}
                    for e in res.cut_edges
                ],
            }
            _emit(payload, as_json=args.as_json)
            return 0

        if args.command == "mincost":
            res = min_cost_max_flow(
                graph,
                args.source,
                args.sink,
                target_flow=args.target_flow,
            )
            payload = {
                "source": res.source,
                "sink": res.sink,
                "flow": res.flow,
                "total_cost": res.total_cost,
                "augmentations": res.augmentations,
            }
            _emit(payload, as_json=args.as_json)
            return 0

        if args.command == "export":
            hl_edges: list[int] = []
            hl_nodes: list[str] = []
            edge_flows: dict[int, float] | None = None
            if args.highlight_path:
                sp = shortest_path(graph, args.highlight_path[0], args.highlight_path[1])
                hl_edges.extend(_edge_ids_for_path(graph, sp.path))
                hl_nodes.extend(sp.path)
            if args.highlight_cut:
                mf = dinic_max_flow(graph, args.highlight_cut[0], args.highlight_cut[1])
                hl_edges.extend(e.edge_id for e in mf.cut_edges)
                hl_nodes.extend(mf.min_cut_source_side)
                edge_flows = mf.edge_flows

            if args.to == "json":
                rendered = dumps_json(graph) + "\n"
            elif args.to == "dot":
                rendered = to_dot(
                    graph,
                    highlight_edges=hl_edges,
                    highlight_nodes=hl_nodes,
                    edge_flows=edge_flows,
                )
            else:
                rendered = to_mermaid(
                    graph,
                    highlight_edges=hl_edges,
                    edge_flows=edge_flows,
                )

            if args.output:
                Path(args.output).write_text(rendered, encoding="utf-8")
            else:
                sys.stdout.write(rendered)
            return 0

    except ArcFlowError as exc:
        print(f"arcflow error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2

    return 0
