"""Repository-relative paths so configs and scripts work from any working directory.

Data lives under ``$NEUROSEG_DATA_DIR`` (default ``<repo>/data``). Overriding it is useful on
Windows without long-path support: LGG file names are long, and a deeply nested checkout can
push them past the 260-character MAX_PATH limit.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("NEUROSEG_DATA_DIR", REPO_ROOT / "data")).resolve()
LGG_RAW_DIR = DATA_DIR / "raw" / "lgg"
SYNTHETIC_DIR = DATA_DIR / "synthetic" / "lgg_like"
SPLITS_DIR = REPO_ROOT / "ml" / "splits"
RUNS_DIR = REPO_ROOT / "ml" / "runs"
REPORTS_DIR = REPO_ROOT / "reports"


def resolve(path: str | Path) -> Path:
    """Resolve a path relative to the repository root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def resolve_data(path: str | Path) -> Path:
    """Resolve a dataset path relative to ``DATA_DIR`` (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else (DATA_DIR / p).resolve()
