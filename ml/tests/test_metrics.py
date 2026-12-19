from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from neuroseg.metrics import (
    add_slice_scores,
    confusion,
    dice_score,
    iou_score,
    per_patient,
    summarize,
)


def test_confusion_counts() -> None:
    gt = np.array([[1, 1, 0, 0]])
    pred = np.array([[1, 0, 1, 0]])
    assert confusion(pred, gt) == {"tp": 1, "fp": 1, "fn": 1, "pred_px": 2, "gt_px": 2}


def test_dice_iou_values_and_empty_convention() -> None:
    assert dice_score(1, 1, 1) == pytest.approx(0.5)
    assert iou_score(1, 1, 1) == pytest.approx(1 / 3)
    assert dice_score(0, 0, 0) == 1.0  # empty prediction on empty slice is correct
    assert dice_score(0, 5, 0) == 0.0  # any false positive on an empty slice -> 0


def _slices() -> pd.DataFrame:
    rows = [
        # patient A: one perfect tumor slice, one empty slice with a FP
        {"patient_id": "A", "tp": 10, "fp": 0, "fn": 0},
        {"patient_id": "A", "tp": 0, "fp": 4, "fn": 0},
        # patient B: tumor fully missed, one clean empty slice
        {"patient_id": "B", "tp": 0, "fp": 0, "fn": 8},
        {"patient_id": "B", "tp": 0, "fp": 0, "fn": 0},
    ]
    df = pd.DataFrame(rows)
    df["pred_px"] = df.tp + df.fp
    df["gt_px"] = df.tp + df.fn
    return add_slice_scores(df)


def test_per_patient_pools_counts_volumetrically() -> None:
    p = per_patient(_slices()).set_index("patient_id")
    assert p.loc["A", "dice"] == pytest.approx(2 * 10 / (2 * 10 + 4))
    assert p.loc["A", "dice_tumor_slices"] == 1.0
    assert p.loc["A", "fp_slice_rate"] == 1.0
    assert p.loc["B", "dice"] == 0.0
    assert math.isnan(p.loc["B", "precision"])  # nothing predicted -> undefined
    assert p.loc["B", "recall"] == 0.0
    assert p.loc["B", "fp_slice_rate"] == 0.0


def test_summarize_skips_undefined_values() -> None:
    s = summarize(per_patient(_slices()), _slices())
    assert s["n_patients"] == 2
    assert s["precision"]["n"] == 1
    assert s["slice_level"]["n_tumor_slices"] == 2
    assert s["slice_level"]["mean_dice_tumor_slices"] == pytest.approx(0.5)
