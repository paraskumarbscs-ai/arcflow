"""Unit and property tests for Graph, DisjointSet, shortest paths, and MST algorithms."""

from __future__ import annotations

import math
import random
import unittest

from arcflow import (
    DisjointSet,
    Graph,
    InvalidEdgeError,
    NegativeCycleError,
    UnknownNodeError,
    astar,
    bellman_ford,
    dijkstra,
    floyd_warshall,
    johnson,
    kruskal_mst,
    prim_mst,
    shortest_path,
)


class GraphAndDSUTests(unittest.TestCase):
    def test_directed_and_undirected_invariants(self) -> None:
        dg = Graph(directed=True)
        dg.add_node("A", role="ingress")
        dg.add_edge("A", "B", weight=2.5, capacity=10, cost=1.5, label="e1")
        dg.add_edge("B", "C", weight=3.0)
        self.assertEqual(dg.node_count, 3)
        self.assertEqual(dg.edge_count, 2)
        self.assertEqual(dg.node_attrs("A"), {"role": "ingress"})
        self.assertEqual(dg.out_degree("A"), 1)
        self.assertEqual(dg.in_degree("B"), 1)
        self.assertEqual(dg.degree("B"), 2)
        self.assertAlmostEqual(dg.density(), 2 / 6)

        rev = dg.reversed()
        self.assertEqual([(e.source, e.target) for e in rev.edges()], [("B", "A"), ("C", "B")])

        sub = dg.subgraph(["A", "B"])
        self.assertEqual(sub.node_count, 2)
        self.assertEqual(sub.edge_count, 1)

        ug = dg.to_undirected()
        self.assertFalse(ug.directed)
        self.assertEqual(ug.degree("B"), 2)
        self.assertAlmostEqual(ug.density(), 2 / 3)

    def test_invalid_inputs_raise_domain_errors(self) -> None:
        g = Graph(directed=True)
        g.add_node("A")
        with self.assertRaises(UnknownNodeError):
            g.out_edges("MISSING")
        with self.assertRaises(InvalidEdgeError):
            g.add_edge("A", "B", capacity=-1.0)
        with self.assertRaises(InvalidEdgeError):
            g.add_edge("A", "B", weight=math.nan)
        with self.assertRaises(InvalidEdgeError):
            g.add_edge("", "B")

    def test_disjoint_set_operations(self) -> None:
        dsu = DisjointSet(["a", "b", "c", "d"])
        self.assertEqual(dsu.component_count, 4)
        self.assertTrue(dsu.union("a", "b"))
        self.assertFalse(dsu.union("a", "b"))
        self.assertTrue(dsu.union("c", "d"))
        self.assertEqual(dsu.component_count, 2)
        self.assertTrue(dsu.connected("a", "b"))
        self.assertFalse(dsu.connected("a", "c"))
        self.assertEqual(dsu.component_size("a"), 2)
        dsu.union("b", "c")
        self.assertEqual(dsu.component_count, 1)
        self.assertEqual(dsu.component_size("d"), 4)


class ShortestPathAndMSTTests(unittest.TestCase):
    def test_dijkstra_and_astar_grid(self) -> None:
        # 5x5 grid with a wall; Manhattan heuristic should guide A* to explore fewer nodes.
        g = Graph(directed=False)
        coords: dict[str, tuple[int, int]] = {}
        walls = {(1, 1), (1, 2), (1, 3), (3, 1), (3, 2)}
        for r in range(5):
            for c in range(5):
                if (r, c) in walls:
                    continue
                nid = f"{r},{c}"
                coords[nid] = (r, c)
                g.add_node(nid)
        for r, c in coords.values():
            for dr, dc in ((1, 0), (0, 1)):
                nr, nc = r + dr, c + dc
                nbr_id = f"{nr},{nc}"
                if nbr_id in coords:
                    g.add_edge(f"{r},{c}", nbr_id, weight=1.0)
        self.assertGreater(g.edge_count, 0)

        def manhattan(u: str, v: str) -> float:
            ur, uc = coords[u]
            vr, vc = coords[v]
            return abs(ur - vr) + abs(uc - vc)

        d_res = dijkstra(g, "0,0", "4,4")
        a_res = astar(g, "0,0", "4,4", heuristic=manhattan)
        self.assertTrue(d_res.reachable)
        self.assertTrue(a_res.reachable)
        self.assertEqual(d_res.distance, a_res.distance)
        self.assertEqual(d_res.distance, 8.0)
        self.assertLessEqual(a_res.explored_nodes, d_res.explored_nodes)

    def test_dijkstra_rejects_negative_weights(self) -> None:
        g = Graph(directed=True)
        g.add_edge("A", "B", weight=-2.0)
        with self.assertRaises(InvalidEdgeError):
            dijkstra(g, "A", "B")

    def test_bellman_ford_negative_edges_and_cycle_extraction(self) -> None:
        g = Graph(directed=True)
        g.add_edge("S", "A", weight=4.0)
        g.add_edge("S", "B", weight=5.0)
        g.add_edge("A", "B", weight=-2.0)
        g.add_edge("B", "C", weight=3.0)

        tree = bellman_ford(g, "S")
        self.assertEqual(tree.distances["B"], 2.0)
        self.assertEqual(tree.path_to("C"), ("S", "A", "B", "C"))
        self.assertEqual(shortest_path(g, "S", "C").distance, 5.0)

        # Introduce negative cycle A -> B -> D -> A: -2 + 1 - 3 = -4
        g.add_edge("B", "D", weight=1.0)
        g.add_edge("D", "A", weight=-3.0)
        with self.assertRaises(NegativeCycleError) as ctx:
            bellman_ford(g, "S")
        cycle = ctx.exception.cycle
        self.assertGreaterEqual(len(cycle), 3)
        self.assertEqual(cycle[0], cycle[-1])
        self.assertLess(ctx.exception.weight, 0.0)

    def test_johnson_matches_floyd_warshall_on_random_sparse_graphs(self) -> None:
        rng = random.Random(20261231)
        for trial in range(12):
            g = Graph(directed=True)
            nodes = [f"N{i}" for i in range(8)]
            g.add_nodes_from(nodes)
            # Build DAG backbone (safe negative edges) plus safe back-edges with large positive weights.
            for i in range(8):
                for j in range(i + 1, 8):
                    if rng.random() < 0.45:
                        w = float(rng.randint(-4, 9))
                        g.add_edge(nodes[i], nodes[j], weight=w)
                    if rng.random() < 0.15:
                        g.add_edge(nodes[j], nodes[i], weight=float(rng.randint(25, 40)))

            fw = floyd_warshall(g)
            jh = johnson(g)
            for u in nodes:
                for v in nodes:
                    with self.subTest(trial=trial, u=u, v=v):
                        duv_fw = fw.distances[u][v]
                        duv_jh = jh.distances[u][v]
                        if math.isinf(duv_fw):
                            self.assertTrue(math.isinf(duv_jh))
                            self.assertEqual(fw.path_between(u, v), ())
                            self.assertEqual(jh.path_between(u, v), ())
                        else:
                            self.assertAlmostEqual(duv_fw, duv_jh, places=9)
                            p_jh = jh.path_between(u, v)
                            self.assertTrue(p_jh and p_jh[0] == u and p_jh[-1] == v)
                            # Verify path edge sum equals reported shortest distance
                            total = 0.0
                            for x, y in zip(p_jh, p_jh[1:]):
                                total += min(e.weight for nbr, e in g.neighbors(x) if nbr == y)
                            self.assertAlmostEqual(total, duv_jh, places=9)

    def test_johnson_and_floyd_detect_negative_cycle(self) -> None:
        g = Graph(directed=True)
        g.add_edge("X", "Y", weight=1.0)
        g.add_edge("Y", "Z", weight=-4.0)
        g.add_edge("Z", "X", weight=1.0)
        with self.assertRaises(NegativeCycleError):
            floyd_warshall(g)
        with self.assertRaises(NegativeCycleError):
            johnson(g)

    def test_kruskal_and_prim_agree_on_mst_and_forests(self) -> None:
        g = Graph(directed=False)
        edges = [
            ("A", "B", 4.0),
            ("A", "H", 8.0),
            ("B", "H", 11.0),
            ("B", "C", 8.0),
            ("H", "I", 7.0),
            ("H", "G", 1.0),
            ("I", "G", 6.0),
            ("I", "C", 2.0),
            ("C", "D", 7.0),
            ("C", "F", 4.0),
            ("G", "F", 2.0),
            ("D", "F", 14.0),
            ("D", "E", 9.0),
            ("F", "E", 10.0),
        ]
        for u, v, w in edges:
            g.add_edge(u, v, weight=w)
        # Disconnected second component
        g.add_edge("X", "Y", weight=5.0)
        g.add_edge("Y", "Z", weight=3.0)
        g.add_edge("X", "Z", weight=9.0)

        k_res = kruskal_mst(g)
        p_res = prim_mst(g, start="A")
        self.assertFalse(k_res.is_spanning)
        self.assertEqual(k_res.components, 2)
        self.assertEqual(p_res.components, 2)
        self.assertAlmostEqual(k_res.total_weight, p_res.total_weight)
        self.assertAlmostEqual(k_res.total_weight, 37.0 + 8.0)
        self.assertEqual(len(k_res.edges), g.node_count - 2)
