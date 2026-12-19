"""Segmentation metrics, aggregated per patient.

Conventions (stated once, used everywhere):

* Per-slice counts (TP/FP/FN) are computed at the *native* mask resolution.
* **Patient Dice / IoU / precision / recall** pool the counts over all slices of a patient
  (volumetric metrics). They are then reported as mean ± std *across patients*, so one large
  tumor can't dominate the score.
* **Dice on tumor-present slices**: mean slice Dice over slices whose ground truth is non-empty,
  averaged per patient, then mean ± std across patients. This removes the easy "empty slice,
  empty prediction" cases that inflate naive per-slice averages.
* Precision is undefined when nothing is predicted (NaN, skipped in the mean); likewise recall
  for a patient without tumor.
* ``fp_slice_rate``: fraction of tumor-free slices with any predicted pixel.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def confusion(pred: np.ndarray, gt: np.ndarray) -> dict[str, int]:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "pred_px": tp + fp, "gt_px": tp + fn}


def dice_score(tp: float, fp: float, fn: float, empty: float = 1.0) -> float:
    denom = 2 * tp + fp + fn
    return empty if denom == 0 else 2 * tp / denom


def iou_score(tp: float, fp: float, fn: float, empty: float = 1.0) -> float:
    denom = tp + fp + fn
    return empty if denom == 0 else tp / denom


def _ratio(num: float, den: float) -> float:
    return math.nan if den == 0 else num / den


def add_slice_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Expects columns tp, fp, fn; adds dice and iou (empty/empty slice = 1)."""
    df = df.copy()
    df["dice"] = [dice_score(a, b, c) for a, b, c in zip(df.tp, df.fp, df.fn, strict=True)]
    df["iou"] = [iou_score(a, b, c) for a, b, c in zip(df.tp, df.fp, df.fn, strict=True)]
    return df


def per_patient(slices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, g in slices.groupby("patient_id"):
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        pos = g[g.gt_px > 0]
        neg = g[g.gt_px == 0]
        rows.append(
            {
                "patient_id": pid,
                "n_slices": len(g),
                "tumor_slices": len(pos),
                "dice": dice_score(tp, fp, fn),
                "iou": iou_score(tp, fp, fn),
                "precision": _ratio(tp, tp + fp),
                "recall": _ratio(tp, tp + fn),
                "dice_tumor_slices": pos.dice.mean() if len(pos) else math.nan,
                "fp_slice_rate": (neg.pred_px > 0).mean() if len(neg) else math.nan,
                "gt_px": int(g.gt_px.sum()),
                "pred_px": int(g.pred_px.sum()),
            }
        )
    return pd.DataFrame(rows)


SUMMARY_METRICS = ("dice", "iou", "precision", "recall", "dice_tumor_slices", "fp_slice_rate")


def summarize(patients: pd.DataFrame, slices: pd.DataFrame | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"n_patients": len(patients)}
    for m in SUMMARY_METRICS:
        v = patients[m].dropna()
        out[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "n": int(len(v))}
    if slices is not None:
        pos = slices[slices.gt_px > 0]
        out["slice_level"] = {
            "n_slices": len(slices),
            "n_tumor_slices": len(pos),
            "mean_dice_all_slices": float(slices.dice.mean()),
            "mean_dice_tumor_slices": float(pos.dice.mean()),
            "pooled_dice": dice_score(slices.tp.sum(), slices.fp.sum(), slices.fn.sum()),
        }
    return out
