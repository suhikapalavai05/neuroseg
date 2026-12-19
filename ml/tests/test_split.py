from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from neuroseg.data.split import (
    SPLITS,
    apply_split,
    load_split,
    make_patient_split,
    save_split,
)
from neuroseg.paths import REPO_ROOT


def _toy(n_patients: int = 40) -> pd.DataFrame:
    rows = []
    for p in range(n_patients):
        for s in range(10):
            rows.append({"patient_id": f"P{p:03d}", "has_tumor": s < (p % 10)})
    return pd.DataFrame(rows)


def test_split_is_disjoint_and_complete() -> None:
    df = _toy()
    split = make_patient_split(df, 0.15, 0.15, seed=1)
    all_ids = [pid for s in SPLITS for pid in split[s]]
    assert len(all_ids) == len(set(all_ids)) == df["patient_id"].nunique()


def test_split_proportions() -> None:
    split = make_patient_split(_toy(100), 0.15, 0.15, seed=3)
    assert abs(len(split["test"]) - 15) <= 1
    assert abs(len(split["val"]) - 15) <= 1


def test_split_is_deterministic_and_seed_sensitive() -> None:
    df = _toy()
    assert make_patient_split(df, seed=7) == make_patient_split(df, seed=7)
    assert make_patient_split(df, seed=7) != make_patient_split(df, seed=8)


def test_no_slice_of_a_patient_crosses_splits() -> None:
    df = _toy()
    parts = apply_split(df, make_patient_split(df, seed=0))
    sets = [set(parts[s]["patient_id"]) for s in SPLITS]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(parts[s]) for s in SPLITS) == len(df)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    df = _toy()
    split = make_patient_split(df, seed=0)
    rec = save_split(split, df, tmp_path / "s.json", meta={"seed": 0})
    assert load_split(tmp_path / "s.json") == split
    assert rec["stats"]["train"]["patients"] == len(split["train"])


def test_apply_split_rejects_foreign_split() -> None:
    with pytest.raises(ValueError, match="absent"):
        apply_split(_toy(5), {"train": ["NOPE"], "val": [], "test": []})


def test_load_rejects_leaky_file(tmp_path: Path) -> None:
    p = tmp_path / "leak.json"
    p.write_text(json.dumps({"splits": {"train": ["A"], "val": ["A"], "test": []}}))
    with pytest.raises(AssertionError, match="leakage"):
        load_split(p)


@pytest.mark.parametrize("name", ["lgg_split.json", "synthetic_split.json"])
def test_committed_split_files_are_valid(name: str) -> None:
    path = REPO_ROOT / "ml" / "splits" / name
    split = load_split(path)
    rec = json.loads(path.read_text())
    assert rec["unit"] == "patient"
    assert sum(len(v) for v in split.values()) == sum(s["patients"] for s in rec["stats"].values())
