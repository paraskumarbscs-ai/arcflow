"""Serialization, edge-list parsing, and Graphviz DOT / Mermaid visualization exporters."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from arcflow.errors import FormatError
from arcflow.graph import Edge, Graph

_KV_TOKEN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.+)$")


def graph_to_dict(graph: Graph) -> dict[str, Any]:
    """Serialize a ``Graph`` to a JSON-compatible dictionary."""
    nodes_out: list[dict[str, Any]] = []
    for node_id in graph.nodes():
        attrs = graph.node_attrs(node_id)
        entry: dict[str, Any] = {"id": node_id}
        if attrs:
            entry["attrs"] = attrs
        nodes_out.append(entry)

    edges_out: list[dict[str, Any]] = []
    for edge in graph.edges():
        item: dict[str, Any] = {
            "source": edge.source,
            "target": edge.target,
            "weight": edge.weight,
            "capacity": edge.capacity,
            "cost": edge.cost,
        }
        if edge.label is not None:
            item["label"] = edge.label
        edges_out.append(item)

    return {
        "directed": graph.directed,
        "nodes": nodes_out,
        "edges": edges_out,
    }


def graph_from_dict(data: dict[str, Any]) -> Graph:
    """Deserialize a ``Graph`` from a dictionary payload."""
    if not isinstance(data, dict):
        raise FormatError("Graph JSON payload must be an object")

    directed = bool(data.get("directed", True))
    graph = Graph(directed=directed)

    raw_nodes = data.get("nodes", [])
    if not isinstance(raw_nodes, list):
        raise FormatError("'nodes' must be a list")
    for item in raw_nodes:
        if isinstance(item, str):
            graph.add_node(item)
        elif isinstance(item, dict) and isinstance(item.get("id"), str):
            attrs = item.get("attrs", {})
            if not isinstance(attrs, dict):
                raise FormatError(f"Node attrs for {item['id']!r} must be an object")
            graph.add_node(item["id"], **attrs)
        else:
            raise FormatError(f"Invalid node entry: {item!r}")

    raw_edges = data.get("edges", [])
    if not isinstance(raw_edges, list):
        raise FormatError("'edges' must be a list")
    for item in raw_edges:
        if isinstance(item, (list, tuple)) and 2 <= len(item) <= 3:
            src, dst = str(item[0]), str(item[1])
            weight = float(item[2]) if len(item) == 3 else 1.0
            graph.add_edge(src, dst, weight=weight)
        elif isinstance(item, dict):
            src = item.get("source")
            dst = item.get("target")
            if not isinstance(src, str) or not isinstance(dst, str):
                raise FormatError(f"Edge requires string 'source' and 'target': {item!r}")
            try:
                weight = float(item.get("weight", 1.0))
                capacity = float(item.get("capacity", 1.0))
                cost = float(item.get("cost", 0.0))
            except (TypeError, ValueError) as exc:
                raise FormatError(f"Non-numeric edge field in {item!r}: {exc}") from exc
            label = item.get("label")
            graph.add_edge(
                src,
                dst,
                weight=weight,
                capacity=capacity,
                cost=cost,
                label=str(label) if label is not None else None,
            )
        else:
            raise FormatError(f"Invalid edge entry: {item!r}")

    return graph


def dumps_json(graph: Graph, *, indent: int = 2) -> str:
    return json.dumps(graph_to_dict(graph), indent=indent)


def loads_json(text: str) -> Graph:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FormatError(f"Invalid JSON graph input: {exc}") from exc
    return graph_from_dict(payload)


def loads_edgelist(text: str, *, directed: bool = True) -> Graph:
    """Parse an edge-list text format.

    Supported per-line forms:
    - ``u v``
    - ``u v 2.5``
    - ``u -> v w=2.5 cap=10 cost=1 label=link``
    - ``u -- v w=4``
    """
    graph = Graph(directed=directed)
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) >= 3 and tokens[1] in {"->", "--"}:
            src, dst = tokens[0], tokens[2]
            rest = tokens[3:]
        elif len(tokens) >= 2:
            src, dst = tokens[0], tokens[1]
            rest = tokens[2:]
        else:
            raise FormatError(f"Line {lineno}: expected at least two tokens, got {raw_line!r}")

        weight = 1.0
        capacity = 1.0
        cost = 0.0
        label: str | None = None

        for idx, tok in enumerate(rest):
            match = _KV_TOKEN.match(tok)
            if match:
                key, val = match.group(1).lower(), match.group(2)
                try:
                    if key in {"w", "weight"}:
                        weight = float(val)
                    elif key in {"cap", "capacity"}:
                        capacity = float(val)
                    elif key == "cost":
                        cost = float(val)
                    elif key == "label":
                        label = val
                    else:
                        raise FormatError(f"Line {lineno}: unknown edge attribute {key!r}")
                except ValueError as exc:
                    raise FormatError(f"Line {lineno}: invalid numeric value in {tok!r}") from exc
            elif idx == 0:
                try:
                    weight = float(tok)
                except ValueError as exc:
                    raise FormatError(f"Line {lineno}: expected numeric weight or key=val, got {tok!r}") from exc
            else:
                raise FormatError(f"Line {lineno}: unexpected token {tok!r}")

        graph.add_edge(src, dst, weight=weight, capacity=capacity, cost=cost, label=label)

    return graph


def dumps_edgelist(graph: Graph) -> str:
    """Format a ``Graph`` as canonical edge-list lines."""
    arrow = "->" if graph.directed else "--"
    lines: list[str] = []
    for edge in graph.edges():
        parts = [f"{edge.source} {arrow} {edge.target}", f"w={edge.weight:g}"]
        if edge.capacity != 1.0:
            parts.append(f"cap={edge.capacity:g}")
        if edge.cost != 0.0:
            parts.append(f"cost={edge.cost:g}")
        if edge.label is not None:
            parts.append(f"label={edge.label}")
        lines.append(" ".join(parts))
    return "\n".join(lines) + ("\n" if lines else "")


def load_graph_file(path: str | Path, *, fmt: str = "auto", directed: bool = True) -> Graph:
    """Load a graph from a JSON or edge-list file."""
    file_path = Path(path)
    content = file_path.read_text(encoding="utf-8")
    mode = fmt.lower()
    if mode == "auto":
        mode = "json" if file_path.suffix.lower() == ".json" else "edgelist"
    if mode == "json":
        return loads_json(content)
    if mode == "edgelist":
        return loads_edgelist(content, directed=directed)
    raise FormatError(f"Unsupported graph format: {fmt!r}")


def load_cpm_json(text: str) -> tuple[dict[str, float], list[tuple[str, str]]]:
    """Load a CPM project specification ``{tasks: {id: dur}, edges: [[u, v], ...]}``."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FormatError(f"Invalid CPM JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), dict):
        raise FormatError("CPM JSON must contain a 'tasks' object mapping task IDs to durations")

    durations: dict[str, float] = {}
    for k, v in payload["tasks"].items():
        try:
            durations[str(k)] = float(v)
        except (TypeError, ValueError) as exc:
            raise FormatError(f"Invalid duration for task {k!r}: {v!r}") from exc

    raw_deps = payload.get("edges", payload.get("dependencies", []))
    if not isinstance(raw_deps, list):
        raise FormatError("CPM JSON 'edges'/'dependencies' must be a list of pairs")

    deps: list[tuple[str, str]] = []
    for item in raw_deps:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            deps.append((str(item[0]), str(item[1])))
        elif isinstance(item, dict) and "source" in item and "target" in item:
            deps.append((str(item["source"]), str(item["target"])))
        else:
            raise FormatError(f"Invalid dependency pair: {item!r}")

    return durations, deps


def load_bipartite_json(text: str) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Load a bipartite matching specification ``{left: [...], right: [...], edges: [[u, v], ...]}``."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FormatError(f"Invalid bipartite JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise FormatError("Bipartite JSON payload must be an object")

    left = payload.get("left")
    right = payload.get("right")
    edges_raw = payload.get("edges", [])
    if not isinstance(left, list) or not isinstance(right, list) or not isinstance(edges_raw, list):
        raise FormatError("Bipartite JSON requires 'left', 'right', and 'edges' lists")

    edges: list[tuple[str, str]] = []
    for pair in edges_raw:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            edges.append((str(pair[0]), str(pair[1])))
        else:
            raise FormatError(f"Invalid bipartite edge pair: {pair!r}")

    return [str(x) for x in left], [str(x) for x in right], edges


def _dot_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def to_dot(
    graph: Graph,
    *,
    name: str = "arcflow",
    highlight_edges: Iterable[int] = (),
    highlight_nodes: Iterable[str] = (),
    edge_flows: dict[int, float] | None = None,
) -> str:
    """Export a ``Graph`` to Graphviz DOT notation with optional highlighting."""
    hl_edges = set(highlight_edges)
    hl_nodes = set(highlight_nodes)
    kind = "digraph" if graph.directed else "graph"
    op = "->" if graph.directed else "--"

    lines = [f"{kind} {_dot_quote(name)} {{", "  rankdir=LR;"]
    for node_id in graph.nodes():
        if node_id in hl_nodes:
            lines.append(f'  {_dot_quote(node_id)} [style=filled, fillcolor="#fde68a", color="#b45309"];')
        else:
            lines.append(f"  {_dot_quote(node_id)};")

    for edge in graph.edges():
        if edge_flows is not None and edge.edge_id in edge_flows:
            lbl = f"{edge_flows[edge.edge_id]:g}/{edge.capacity:g}"
        elif edge.label is not None:
            lbl = f"{edge.label} ({edge.weight:g})"
        else:
            lbl = f"{edge.weight:g}"
        attrs = [f"label={_dot_quote(lbl)}"]
        if edge.edge_id in hl_edges:
            attrs.extend(['color="#dc2626"', "penwidth=2.4"])
        lines.append(f"  {_dot_quote(edge.source)} {op} {_dot_quote(edge.target)} [{', '.join(attrs)}];")

    lines.append("}")
    return "\n".join(lines) + "\n"


def to_mermaid(
    graph: Graph,
    *,
    direction: str = "LR",
    highlight_edges: Iterable[int] = (),
    edge_flows: dict[int, float] | None = None,
) -> str:
    """Export a ``Graph`` to Mermaid flowchart syntax."""
    hl_edges = set(highlight_edges)
    op = "-->" if graph.directed else "---"
    node_ids = {node: f"n{idx}" for idx, node in enumerate(graph.nodes())}

    lines = [f"flowchart {direction}"]
    for node, alias in node_ids.items():
        safe_label = node.replace('"', "'")
        lines.append(f'  {alias}["{safe_label}"]')

    hl_indices: list[int] = []
    for edge_pos, edge in enumerate(graph.edges()):
        u_alias = node_ids[edge.source]
        v_alias = node_ids[edge.target]
        if edge_flows is not None and edge.edge_id in edge_flows:
            lbl = f"{edge_flows[edge.edge_id]:g}/{edge.capacity:g}"
        elif edge.label is not None:
            lbl = f"{edge.label} ({edge.weight:g})"
        else:
            lbl = f"{edge.weight:g}"
        safe_lbl = lbl.replace('"', "'")
        lines.append(f'  {u_alias} {op}|"{safe_lbl}"| {v_alias}')
        if edge.edge_id in hl_edges:
            hl_indices.append(edge_pos)

    for idx in hl_indices:
        lines.append(f"  linkStyle {idx} stroke:#dc2626,stroke-width:3px")

    return "\n".join(lines) + "\n"
