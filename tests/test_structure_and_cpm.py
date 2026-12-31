"""Unit and stress tests for topological sort, Tarjan SCC, bridges/APs, and CPM."""

from __future__ import annotations

import unittest

from arcflow import (
    Graph,
    GraphCycleError,
    InvalidEdgeError,
    critical_path_schedule,
    find_bridges_and_articulation_points,
    strongly_connected_components,
    topological_sort,
)


class StructureAndCPMTests(unittest.TestCase):
    def test_topological_sort_deterministic_and_cycle_detection(self) -> None:
        g = Graph(directed=True)
        g.add_edge("b", "d")
        g.add_edge("a", "d")
        g.add_edge("c", "e")
        g.add_edge("d", "e")
        self.assertEqual(topological_sort(g), ("a", "b", "c", "d", "e"))

        g.add_edge("e", "b")
        with self.assertRaises(GraphCycleError) as ctx:
            topological_sort(g)
        self.assertEqual(ctx.exception.cycle[0], ctx.exception.cycle[-1])
        self.assertGreaterEqual(len(ctx.exception.cycle), 3)

        ug = Graph(directed=False)
        ug.add_edge("a", "b")
        with self.assertRaises(InvalidEdgeError):
            topological_sort(ug)

    def test_scc_and_condensation_dag(self) -> None:
        g = Graph(directed=True)
        # SCC1: {A, B, C}; SCC2: {D, E}; SCC3: {F}
        for u, v in [("A", "B"), ("B", "C"), ("C", "A"), ("B", "D"), ("D", "E"), ("E", "D"), ("E", "F")]:
            g.add_edge(u, v)

        res = strongly_connected_components(g)
        self.assertEqual(res.components, (("A", "B", "C"), ("D", "E"), ("F",)))
        self.assertEqual(
            topological_sort(res.condensation),
            ("SCC_0", "SCC_1", "SCC_2"),
        )

    def test_iterative_tarjan_handles_deep_graphs_without_recursion_error(self) -> None:
        depth = 2500
        dg = Graph(directed=True)
        for i in range(depth - 1):
            dg.add_edge(f"n{i}", f"n{i + 1}")
        dg.add_edge(f"n{depth - 1}", "n0")

        scc = strongly_connected_components(dg)
        self.assertEqual(len(scc.components), 1)
        self.assertEqual(len(scc.components[0]), depth)

        ug = Graph(directed=False)
        for i in range(depth - 1):
            ug.add_edge(f"n{i}", f"n{i + 1}")
        conn = find_bridges_and_articulation_points(ug)
        self.assertEqual(len(conn.bridges), depth - 1)
        self.assertEqual(len(conn.articulation_points), depth - 2)

    def test_bridges_and_articulation_points_respect_parallel_edges(self) -> None:
        g = Graph(directed=False)
        # Triangle A-B-C, single bridge C-D, parallel edges D=E (NOT a bridge!), single edge E-F
        g.add_edge("A", "B")
        g.add_edge("B", "C")
        g.add_edge("C", "A")
        g.add_edge("C", "D")
        g.add_edge("D", "E")
        g.add_edge("D", "E")
        g.add_edge("E", "F")

        report = find_bridges_and_articulation_points(g)
        bridge_pairs = {tuple(sorted((e.source, e.target))) for e in report.bridges}
        self.assertEqual(bridge_pairs, {("C", "D"), ("E", "F")})
        self.assertEqual(report.articulation_points, ("C", "D", "E"))

    def test_critical_path_schedule(self) -> None:
        durations = {
            "start": 0.0,
            "design": 4.0,
            "backend": 6.0,
            "frontend": 3.0,
            "docs": 2.0,
            "integrate": 3.0,
        }
        deps = [
            ("start", "design"),
            ("start", "docs"),
            ("design", "backend"),
            ("design", "frontend"),
            ("backend", "integrate"),
            ("frontend", "integrate"),
            ("docs", "integrate"),
        ]
        cpm = critical_path_schedule(durations, deps)
        self.assertEqual(cpm.makespan, 13.0)
        self.assertEqual(cpm.critical_path, ("start", "design", "backend", "integrate"))
        self.assertEqual(cpm.tasks["frontend"].total_slack, 3.0)
        self.assertEqual(cpm.tasks["frontend"].free_slack, 3.0)
        self.assertEqual(cpm.tasks["docs"].total_slack, 8.0)
        self.assertEqual(cpm.tasks["backend"].total_slack, 0.0)
