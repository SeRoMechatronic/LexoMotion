"""Repository paths. Model weights live in ``models/`` (override with the
``LEXOMOTION_MODELS`` environment variable); trained checkpoints live in
``runs/``, with the same layout as the released archives."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("LEXOMOTION_MODELS", ROOT / "models"))
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
KNOWLEDGE_BASE = ROOT / "knowledge_base"
MAPS = ROOT / "scenarios" / "maps"
