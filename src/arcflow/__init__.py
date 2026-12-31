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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ArcFlowError",
    "FormatError",
    "GraphCycleError",
    "InvalidEdgeError",
    "NegativeCycleError",
    "UnknownNodeError",
]
