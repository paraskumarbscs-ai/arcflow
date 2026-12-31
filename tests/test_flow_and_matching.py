"""Unit and theorem-invariant tests for Dinic max-flow, min-cost flow, and matching."""

from __future__ import annotations

import unittest

from arcflow import (
    Graph,
    InvalidEdgeError,
    bipartite_matching,
    dinic_max_flow,
    min_cost_max_flow,
)


class FlowAndMatchingTests(unittest.TestCase):
    def test_dinic_max_flow_min_cut_theorem_and_conservation(self) -> None:
        # Classic network requiring flow cancellation / residual backtracking
        g = Graph(directed=True)
        g.add_edge("S", "A", capacity=10)
        g.add_edge("S", "B", capacity=10)
        g.add_edge("A", "B", capacity=2)
        g.add_edge("A", "C", capacity=4)
        g.add_edge("A", "D", capacity=8)
        g.add_edge("B", "D", capacity=9)
        g.add_edge("C", "T", capacity=10)
        g.add_edge("D", "C", capacity=6)
        g.add_edge("D", "T", capacity=10)

        res = dinic_max_flow(g, "S", "T")
        self.assertAlmostEqual(res.max_flow, 19.0)

        # Max-Flow Min-Cut invariant
        cut_cap = sum(e.capacity for e in res.cut_edges)
        self.assertAlmostEqual(cut_cap, res.max_flow)
        self.assertIn("S", res.min_cut_source_side)
        self.assertIn("T", res.min_cut_sink_side)
        self.assertEqual(res.min_cut_source_side & res.min_cut_sink_side, frozenset())
        self.assertEqual(len(res.min_cut_source_side | res.min_cut_sink_side), g.node_count)

        # Flow bounds & conservation at intermediate nodes
        for edge in g.edges():
            f = res.edge_flows[edge.edge_id]
            self.assertGreaterEqual(f, 0.0)
            self.assertLessEqual(f, edge.capacity + 1e-9)

        for node in ("A", "B", "C", "D"):
            inflow = sum(res.edge_flows[e.edge_id] for e in g.in_edges(node))
            outflow = sum(res.edge_flows[e.edge_id] for e in g.out_edges(node))
            self.assertAlmostEqual(inflow, outflow)

    def test_dinic_undirected_and_deep_pipeline(self) -> None:
        ug = Graph(directed=False)
        ug.add_edge("S", "U", capacity=5)
        ug.add_edge("S", "V", capacity=5)
        ug.add_edge("U", "V", capacity=3)
        ug.add_edge("U", "T", capacity=4)
        ug.add_edge("V", "T", capacity=4)
        res = dinic_max_flow(ug, "S", "T")
        self.assertAlmostEqual(res.max_flow, 8.0)
        self.assertAlmostEqual(sum(e.capacity for e in res.cut_edges), 8.0)

        # Deep 1500-node chain verifies iterative Dinic has no recursion overflow
        deep = Graph(directed=True)
        for i in range(1500):
            deep.add_edge(f"n{i}", f"n{i + 1}", capacity=7.0)
        deep_res = dinic_max_flow(deep, "n0", "n1500")
        self.assertAlmostEqual(deep_res.max_flow, 7.0)

    def test_min_cost_max_flow_directed_and_undirected(self) -> None:
        g = Graph(directed=True)
        g.add_edge("S", "A", capacity=4, cost=1)
        g.add_edge("S", "B", capacity=2, cost=5)
        g.add_edge("A", "B", capacity=2, cost=1)
        g.add_edge("A", "T", capacity=2, cost=6)
        g.add_edge("B", "T", capacity=5, cost=2)

        partial = min_cost_max_flow(g, "S", "T", target_flow=3.0)
        self.assertAlmostEqual(partial.flow, 3.0)
        # Send 2 via S->A->B->T (cost 1+1+2=4 each => 8) and 1 via S->A->T (cost 7) => 15
        self.assertAlmostEqual(partial.total_cost, 15.0)

        full = min_cost_max_flow(g, "S", "T")
        self.assertAlmostEqual(full.flow, 6.0)
        # Remaining 1 via S->A->T (7) and 2 via S->B->T (2*7=14) => 15 + 7 + 14 = 36
        self.assertAlmostEqual(full.total_cost, 36.0)

        # Undirected graph canceling flow along middle edge must refund cost properly
        ug = Graph(directed=False)
        ug.add_edge("S", "A", capacity=1, cost=1)
        ug.add_edge("A", "B", capacity=1, cost=1)
        ug.add_edge("B", "T", capacity=1, cost=1)
        ug.add_edge("S", "B", capacity=1, cost=4)
        ug.add_edge("A", "T", capacity=1, cost=4)
        ug_res = min_cost_max_flow(ug, "S", "T")
        self.assertAlmostEqual(ug_res.flow, 2.0)
        self.assertAlmostEqual(ug_res.total_cost, 10.0)

        with self.assertRaises(InvalidEdgeError):
            dinic_max_flow(g, "S", "S")

    def test_bipartite_matching_and_konig_vertex_cover_invariant(self) -> None:
        left = ["L1", "L2", "L3", "L4", "L5"]
        right = ["R1", "R2", "R3", "R4"]
        edges = [
            ("L1", "R1"),
            ("L1", "R2"),
            ("L2", "R1"),
            ("L3", "R2"),
            ("L3", "R3"),
            ("L4", "R3"),
            ("L5", "R3"),
            ("L5", "R4"),
        ]
        res = bipartite_matching(left, right, edges)
        self.assertEqual(res.size, 4)
        self.assertEqual(len(res.minimum_vertex_cover), res.size)
        self.assertEqual(len(res.left_matched), 4)
        self.assertEqual(len(res.right_matched), 4)
        # Every edge must touch the König minimum vertex cover
        for u, v in edges:
            self.assertTrue(
                u in res.minimum_vertex_cover or v in res.minimum_vertex_cover,
                f"Edge ({u}, {v}) not covered by {res.minimum_vertex_cover}",
            )

        with self.assertRaises(InvalidEdgeError):
            bipartite_matching(["X", "Y"], ["Y", "Z"], [("X", "Z")])
