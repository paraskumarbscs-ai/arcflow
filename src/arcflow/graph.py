"""Core graph and disjoint-set data structures."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

from arcflow.errors import InvalidEdgeError, UnknownNodeError


@dataclass(frozen=True, slots=True)
class Edge:
    """Immutable weighted/capacitated graph edge."""

    source: str
    target: str
    weight: float = 1.0
    capacity: float = 1.0
    cost: float = 0.0
    label: str | None = None
    edge_id: int = 0

    def other(self, node_id: str) -> str:
        """Return the opposite endpoint of this edge relative to ``node_id``."""
        if node_id == self.source:
            return self.target
        if node_id == self.target:
            return self.source
        raise UnknownNodeError(node_id)


def _validate_finite(value: float, field_name: str) -> float:
    val = float(value)
    if math.isnan(val) or math.isinf(val):
        raise InvalidEdgeError(f"Edge {field_name} must be finite, got {value!r}")
    return val


def _validate_capacity(value: float) -> float:
    val = float(value)
    if math.isnan(val) or val < 0.0:
        raise InvalidEdgeError(f"Edge capacity must be >= 0 (or inf), got {value!r}")
    return val


class Graph:
    """Directed or undirected multigraph supporting weights, capacities, and costs."""

    def __init__(self, *, directed: bool = True) -> None:
        self.directed = directed
        self._nodes: dict[str, dict[str, Any]] = {}
        self._out: dict[str, list[Edge]] = {}
        self._in: dict[str, list[Edge]] = {}
        self._edges: list[Edge] = []

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    def require_node(self, node_id: str) -> None:
        if node_id not in self._nodes:
            raise UnknownNodeError(node_id)

    def add_node(self, node_id: str, **attrs: Any) -> None:
        """Add a node or merge attributes into an existing node."""
        if not isinstance(node_id, str) or not node_id:
            raise InvalidEdgeError(f"Node ID must be a non-empty string, got {node_id!r}")
        if node_id not in self._nodes:
            self._nodes[node_id] = dict(attrs)
            self._out[node_id] = []
            self._in[node_id] = []
        elif attrs:
            self._nodes[node_id].update(attrs)

    def add_nodes_from(self, nodes: Iterable[str]) -> None:
        for node_id in nodes:
            self.add_node(node_id)

    def node_attrs(self, node_id: str) -> dict[str, Any]:
        self.require_node(node_id)
        return dict(self._nodes[node_id])

    def add_edge(
        self,
        source: str,
        target: str,
        *,
        weight: float = 1.0,
        capacity: float = 1.0,
        cost: float = 0.0,
        label: str | None = None,
        auto_add_nodes: bool = True,
    ) -> Edge:
        """Add an edge between ``source`` and ``target`` and return it."""
        if auto_add_nodes:
            self.add_node(source)
            self.add_node(target)
        else:
            self.require_node(source)
            self.require_node(target)

        clean_weight = _validate_finite(weight, "weight")
        clean_capacity = _validate_capacity(capacity)
        clean_cost = _validate_finite(cost, "cost")

        edge = Edge(
            source=source,
            target=target,
            weight=clean_weight,
            capacity=clean_capacity,
            cost=clean_cost,
            label=label,
            edge_id=len(self._edges),
        )
        self._edges.append(edge)
        self._out[source].append(edge)
        if self.directed:
            self._in[target].append(edge)
        else:
            if source != target:
                self._out[target].append(edge)
            self._in[source].append(edge)
            if source != target:
                self._in[target].append(edge)
        return edge

    def nodes(self) -> tuple[str, ...]:
        return tuple(self._nodes.keys())

    def edges(self) -> tuple[Edge, ...]:
        return tuple(self._edges)

    def out_edges(self, node_id: str) -> tuple[Edge, ...]:
        self.require_node(node_id)
        return tuple(self._out[node_id])

    def in_edges(self, node_id: str) -> tuple[Edge, ...]:
        self.require_node(node_id)
        return tuple(self._in[node_id])

    def neighbors(self, node_id: str) -> Iterator[tuple[str, Edge]]:
        """Yield ``(neighbor_id, edge)`` for outgoing (or incident if undirected) edges."""
        self.require_node(node_id)
        for edge in self._out[node_id]:
            yield (edge.target if edge.source == node_id else edge.source, edge)

    def out_degree(self, node_id: str) -> int:
        self.require_node(node_id)
        return len(self._out[node_id])

    def in_degree(self, node_id: str) -> int:
        self.require_node(node_id)
        return len(self._in[node_id])

    def degree(self, node_id: str) -> int:
        self.require_node(node_id)
        if not self.directed:
            return len(self._out[node_id])
        return len(self._out[node_id]) + len(self._in[node_id])

    def density(self) -> float:
        """Compute graph edge density (simple-graph denominator V*(V-1))."""
        v = self.node_count
        if v < 2:
            return 0.0
        possible = v * (v - 1) if self.directed else (v * (v - 1)) / 2.0
        return self.edge_count / possible

    def reversed(self) -> Graph:
        """Return a new graph with edge directions reversed."""
        rev = Graph(directed=self.directed)
        for node_id, attrs in self._nodes.items():
            rev.add_node(node_id, **attrs)
        for edge in self._edges:
            rev.add_edge(
                edge.target if self.directed else edge.source,
                edge.source if self.directed else edge.target,
                weight=edge.weight,
                capacity=edge.capacity,
                cost=edge.cost,
                label=edge.label,
                auto_add_nodes=False,
            )
        return rev

    def to_undirected(self) -> Graph:
        """Return an undirected projection preserving all nodes and edges."""
        proj = Graph(directed=False)
        for node_id, attrs in self._nodes.items():
            proj.add_node(node_id, **attrs)
        for edge in self._edges:
            proj.add_edge(
                edge.source,
                edge.target,
                weight=edge.weight,
                capacity=edge.capacity,
                cost=edge.cost,
                label=edge.label,
                auto_add_nodes=False,
            )
        return proj

    def subgraph(self, node_ids: Iterable[str]) -> Graph:
        """Return the induced subgraph over ``node_ids``."""
        wanted = set(node_ids)
        for node_id in wanted:
            self.require_node(node_id)
        sub = Graph(directed=self.directed)
        for node_id in self._nodes:
            if node_id in wanted:
                sub.add_node(node_id, **self._nodes[node_id])
        for edge in self._edges:
            if edge.source in wanted and edge.target in wanted:
                sub.add_edge(
                    edge.source,
                    edge.target,
                    weight=edge.weight,
                    capacity=edge.capacity,
                    cost=edge.cost,
                    label=edge.label,
                    auto_add_nodes=False,
                )
        return sub


@dataclass
class DisjointSet:
    """Iterative Union-Find structure with path halving and union by size."""

    _parent: dict[str, str] = field(default_factory=dict)
    _size: dict[str, int] = field(default_factory=dict)
    _components: int = 0

    def __init__(self, items: Iterable[str] = ()) -> None:
        self._parent = {}
        self._size = {}
        self._components = 0
        for item in items:
            self.make_set(item)

    @property
    def component_count(self) -> int:
        return self._components

    def make_set(self, item: str) -> None:
        if item not in self._parent:
            self._parent[item] = item
            self._size[item] = 1
            self._components += 1

    def find(self, item: str) -> str:
        if item not in self._parent:
            raise UnknownNodeError(item)
        cur = item
        while self._parent[cur] != cur:
            self._parent[cur] = self._parent[self._parent[cur]]
            cur = self._parent[cur]
        return cur

    def union(self, a: str, b: str) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self._size[ra] < self._size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        self._components -= 1
        return True

    def connected(self, a: str, b: str) -> bool:
        return self.find(a) == self.find(b)

    def component_size(self, item: str) -> int:
        return self._size[self.find(item)]

    def components(self) -> list[tuple[str, ...]]:
        groups: dict[str, list[str]] = {}
        for item in self._parent:
            root = self.find(item)
            groups.setdefault(root, []).append(item)
        return [tuple(members) for members in groups.values()]
