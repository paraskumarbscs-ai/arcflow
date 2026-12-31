"""Ensure ``src`` package root is importable under ``python -m unittest discover``."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)
