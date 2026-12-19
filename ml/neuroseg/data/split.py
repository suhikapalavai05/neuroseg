"""Patient-level train/val/test split.

Slices of one patient are highly correlated, so splitting by slice leaks anatomy into the
test set and inflates Dice. We split by *patient* only, stratified by tumor burden so each
split sees a similar mix of small and large tumors, and persist the result as JSON so every
experiment (and the README numbers) uses the exact same partition.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def make_patient_split(
    df: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Deterministic, burden-stratified split of patient ids.

    Patients are ordered by tumor-slice fraction (ties broken by a seeded shuffle) and then
    assigned with systematic sampling, which yields exact global proportions while spreading
    every burden level across the three splits.
    """
    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to < 1")

    burden = df.groupby("patient_id")["has_tumor"].mean().sort_index()
    rng = np.random.default_rng(seed)
    order = pd.DataFrame({"burden": burden, "tiebreak": rng.random(len(burden))})
    ordered = order.sort_values(["burden", "tiebreak"]).index.tolist()

    split: dict[str, list[str]] = {s: [] for s in SPLITS}
    t_acc, v_acc = rng.random(), rng.random()  # random phase so the first patient isn't biased
    for pid in ordered:
        t_acc += test_frac
        v_acc += val_frac
        if t_acc >= 1:
            split["test"].append(pid)
            t_acc -= 1
        elif v_acc >= 1:
            split["val"].append(pid)
            v_acc -= 1
        else:
            split["train"].append(pid)
    for s in SPLITS:
        split[s].sort()
    _assert_disjoint(split)
    return split


def _assert_disjoint(split: dict[str, list[str]]) -> None:
    seen: set[str] = set()
    for s in SPLITS:
        ids = set(split[s])
        overlap = seen & ids
        if overlap:
            raise AssertionError(f"Patient leakage across splits: {sorted(overlap)[:5]}")
        seen |= ids


def split_fingerprint(split: dict[str, list[str]]) -> str:
    payload = json.dumps({s: sorted(split[s]) for s in SPLITS}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def save_split(
    split: dict[str, list[str]],
    df: pd.DataFrame,
    path: str | Path,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _assert_disjoint(split)
    stats = {}
    for s in SPLITS:
        sub = df[df["patient_id"].isin(split[s])]
        stats[s] = {
            "patients": len(split[s]),
            "slices": len(sub),
            "tumor_slices": int(sub["has_tumor"].sum()),
        }
    record = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "fingerprint": split_fingerprint(split),
        "stats": stats,
        **(meta or {}),
        "splits": split,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def load_split(path: str | Path) -> dict[str, list[str]]:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    split = {s: list(record["splits"][s]) for s in SPLITS}
    _assert_disjoint(split)
    return split


def apply_split(df: pd.DataFrame, split: dict[str, list[str]]) -> dict[str, pd.DataFrame]:
    """Return per-split slice tables. Raises if the split references unknown patients."""
    known = set(df["patient_id"])
    missing = {pid for s in SPLITS for pid in split[s]} - known
    if missing:
        raise ValueError(
            f"Split references {len(missing)} patient(s) absent from the data, e.g. "
            f"{sorted(missing)[:3]}. Is the split file for a different dataset?"
        )
    return {s: df[df["patient_id"].isin(split[s])].reset_index(drop=True) for s in SPLITS}
