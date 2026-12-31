"""Tests for JSON/edge-list serialization, DOT/Mermaid export, and CLI commands."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from arcflow import (
    FormatError,
    Graph,
    cli,
    dumps_edgelist,
    dumps_json,
    loads_edgelist,
    loads_json,
    to_dot,
    to_mermaid,
)


class IOAndCLITests(unittest.TestCase):
    def test_json_and_edgelist_roundtrips(self) -> None:
        g = Graph(directed=True)
        g.add_node("S", tier="edge")
        g.add_edge("S", "A", weight=2.5, capacity=10.0, cost=1.5, label="trunk")
        g.add_edge("A", "T", weight=4.0, capacity=5.0, cost=2.0)

        reloaded = loads_json(dumps_json(g))
        self.assertTrue(reloaded.directed)
        self.assertEqual(reloaded.node_attrs("S"), {"tier": "edge"})
        self.assertEqual(reloaded.edge_count, 2)
        self.assertEqual(reloaded.edges()[0].label, "trunk")

        el_text = "# comment\nS -> A w=2.5 cap=10 cost=1.5 label=trunk\nA T 4\n"
        el_graph = loads_edgelist(el_text, directed=True)
        self.assertEqual(el_graph.edge_count, 2)
        self.assertAlmostEqual(el_graph.edges()[0].capacity, 10.0)
        self.assertAlmostEqual(el_graph.edges()[1].weight, 4.0)
        self.assertIn("S -> A w=2.5 cap=10 cost=1.5 label=trunk", dumps_edgelist(el_graph))

        with self.assertRaises(FormatError):
            loads_edgelist("solo_token")
        with self.assertRaises(FormatError):
            loads_json("{bad json")

    def test_dot_and_mermaid_exporters(self) -> None:
        g = Graph(directed=True)
        e0 = g.add_edge("S", "A", weight=3.0, capacity=5.0)
        g.add_edge("A", "T", weight=2.0, capacity=4.0)

        dot = to_dot(g, highlight_edges=[e0.edge_id], highlight_nodes=["S"], edge_flows={0: 4.0, 1: 4.0})
        self.assertIn("digraph", dot)
        self.assertIn('color="#dc2626"', dot)
        self.assertIn("4/5", dot)

        mermaid = to_mermaid(g, highlight_edges=[e0.edge_id])
        self.assertIn("flowchart LR", mermaid)
        self.assertIn("linkStyle 0", mermaid)

    def test_cli_demos_and_file_commands(self) -> None:
        for preset in ("routing", "logistics", "build-dag", "matching"):
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli.main(["demo", preset, "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(out.getvalue())
            self.assertEqual(parsed["preset"], preset)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_file = root / "net.json"
            cpm_file = root / "build.json"
            match_file = root / "match.json"
            dot_file = root / "out.dot"

            g = Graph(directed=True)
            g.add_edge("S", "A", weight=2.0, capacity=6.0, cost=1.0)
            g.add_edge("A", "T", weight=3.0, capacity=4.0, cost=2.0)
            g.add_edge("S", "T", weight=10.0, capacity=3.0, cost=5.0)
            graph_file.write_text(dumps_json(g), encoding="utf-8")

            cpm_file.write_text(
                json.dumps({"tasks": {"a": 2, "b": 4, "c": 1}, "edges": [["a", "b"], ["b", "c"]]}),
                encoding="utf-8",
            )
            match_file.write_text(
                json.dumps({"left": ["u1", "u2"], "right": ["v1", "v2"], "edges": [["u1", "v1"], ["u2", "v2"]]}),
                encoding="utf-8",
            )

            cases = [
                (["inspect", str(graph_file), "--json"], lambda d: self.assertEqual(d["nodes"], 3)),
                (["shortest-path", str(graph_file), "--source", "S", "--target", "T", "--json"], lambda d: self.assertEqual(d["distance"], 5.0)),
                (["mst", str(graph_file), "--json"], lambda d: self.assertEqual(d["total_weight"], 5.0)),
                (["scc", str(graph_file), "--json"], lambda d: self.assertEqual(d["component_count"], 3)),
                (["topo", str(graph_file), "--json"], lambda d: self.assertEqual(d["topological_order"], ["S", "A", "T"])),
                (["maxflow", str(graph_file), "--source", "S", "--sink", "T", "--json"], lambda d: self.assertEqual(d["max_flow"], 7.0)),
                (["mincost", str(graph_file), "--source", "S", "--sink", "T", "--json"], lambda d: self.assertEqual(d["total_cost"], 27.0)),
                (["cpm", str(cpm_file), "--json"], lambda d: self.assertEqual(d["makespan"], 7.0)),
                (["match", str(match_file), "--json"], lambda d: self.assertEqual(d["size"], 2)),
            ]
            for argv, check in cases:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(argv)
                self.assertEqual(rc, 0, msg=f"CLI failed for {argv}")
                check(json.loads(buf.getvalue()))

            rc = cli.main(["export", str(graph_file), "--to", "dot", "--highlight-cut", "S", "T", "-o", str(dot_file)])
            self.assertEqual(rc, 0)
            self.assertIn("digraph", dot_file.read_text(encoding="utf-8"))

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                bad_rc = cli.main(["shortest-path", str(graph_file), "--source", "NOPE", "--target", "T"])
            self.assertEqual(bad_rc, 1)
