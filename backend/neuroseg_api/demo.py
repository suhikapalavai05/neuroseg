"""Bundled demo cases: held-out test slices from the LGG dataset (CC BY-NC-SA 4.0)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEMO_DIR = Path(__file__).parent / "demo_cases"
_ID = re.compile(r"^case-\d{2}$")


@lru_cache
def demo_meta() -> dict[str, Any]:
    p = DEMO_DIR / "cases.json"
    if not p.exists():
        return {"source": "", "note": "", "cases": []}
    return json.loads(p.read_text())


def demo_ids() -> set[str]:
    return {c["id"] for c in demo_meta()["cases"]}


def demo_path(case_id: str, kind: str = "image") -> Path | None:
    if not _ID.match(case_id) or case_id not in demo_ids():
        return None
    p = DEMO_DIR / (f"{case_id}.png" if kind == "image" else f"{case_id}_mask.png")
    return p if p.exists() else None


def demo_image(case_id: str) -> np.ndarray | None:
    p = demo_path(case_id)
    if p is None:
        return None
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def demo_mask(case_id: str) -> np.ndarray | None:
    p = demo_path(case_id, "mask")
    if p is None:
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 127


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    inter = float(np.logical_and(pred, ref).sum())
    total = float(pred.sum() + ref.sum())
    return 1.0 if total == 0 else 2 * inter / total
