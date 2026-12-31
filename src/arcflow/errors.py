"""Domain-specific exception types for the arcflow graph and network engine."""

from __future__ import annotations


class ArcFlowError(Exception):
    """Base exception for all arcflow graph, flow, and serialization errors."""


class UnknownNodeError(ArcFlowError, KeyError):
    """Raised when an operation references a node ID absent from the graph."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        super().__init__(f"Unknown node: {node_id!r}")


class InvalidEdgeError(ArcFlowError, ValueError):
    """Raised when an edge violates graph invariants (e.g., negative capacity)."""


class NegativeCycleError(ArcFlowError):
    """Raised when a shortest-path or potential pass detects a negative cycle."""

    def __init__(self, cycle: tuple[str, ...], weight: float) -> None:
        self.cycle = cycle
        self.weight = weight
        rendered = " -> ".join(cycle) if cycle else "<cycle>"
        super().__init__(f"Negative-weight cycle detected ({weight:g}): {rendered}")


class GraphCycleError(ArcFlowError):
    """Raised when an acyclic operation (topological sort, CPM) encounters a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        rendered = " -> ".join(cycle) if cycle else "<cycle>"
        super().__init__(f"Cycle detected in graph: {rendered}")


class FormatError(ArcFlowError, ValueError):
    """Raised when parsing a malformed JSON or edge-list graph input."""
