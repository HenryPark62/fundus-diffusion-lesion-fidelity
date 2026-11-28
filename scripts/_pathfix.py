"""Ensures the repo root is importable as ``src.*`` regardless of how a
script under ``scripts/`` is invoked (``python scripts/foo.py`` vs.
``python -m scripts.foo``)."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
