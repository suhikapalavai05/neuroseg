"""Evaluate a trained run on a split at native resolution and run error analysis.

    python -m neuroseg.evaluate --run-dir ml/runs/unet_scratch            # test split
    python -m neuroseg.evaluate --run-dir ml/runs/unet_scratch --split val

Writes ``reports/<name>/``: ``metrics_<split>.json``, ``per_patient_<split>.csv``,
``per_slice_<split>.csv``, ``history.csv`` and (test split) ``error_analysis.{md,json}`` +
``worst20.png``. Probabilities are cached as ``ml/runs/<name>/probs_<split>.npz`` (uint8).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from neuroseg.checkpoint import load_checkpoint
from neuroseg.data.lgg import build_index, read_mask
from neuroseg.data.split import apply_split, load_split, split_fingerprint
from neuroseg.engine import get_device
from neuroseg.error_analysis import run_error_analysis
from neuroseg.inference import iter_predictions
from neuroseg.metrics import add_slice_scores, confusion, per_patient, summarize
from neuroseg.paths import REPORTS_DIR, resolve, resolve_data

SLICE_COLS = ["patient_id", "case_id", "slice_idx", "rel_pos", "tumor_px"]


def evaluate_run(
    run_dir: Path,
    split: str = "test",
    checkpoint: str = "best.pt",
    batch_size: int = 16,
    reports_dir: Path = REPORTS_DIR,
    tta: bool = False,
) -> dict[str, Any]:
    device = get_device()
    model, cfg, meta = load_checkpoint(run_dir / checkpoint, device)
    if cfg.train.num_threads:
        torch.set_num_threads(cfg.train.num_threads)
    thr = cfg.train.threshold

    df = build_index(resolve_data(cfg.data.root))
    split_ids = load_split(resolve(cfg.data.split_file))
    sdf = apply_split(df, split_ids)[split]

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    probs: np.ndarray | None = None
    for i, _img, prob in iter_predictions(
        model, sdf.image_path.tolist(), cfg.data.img_size, device, batch_size, tta
    ):
        if probs is None:
            probs = np.zeros((len(sdf), *prob.shape), np.uint8)
        probs[i] = np.round(prob * 255).astype(np.uint8)
        rows.append(confusion(prob > thr, read_mask(sdf.mask_path.iloc[i])))
    assert probs is not None
    seconds = time.time() - t0

    slices = add_slice_scores(pd.concat([sdf[SLICE_COLS], pd.DataFrame(rows)], axis=1))
    patients = per_patient(slices)
    summary = summarize(patients, slices)

    out = reports_dir / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{split}_tta" if tta else split
    slices.to_csv(out / f"per_slice_{tag}.csv", index=False)
    patients.to_csv(out / f"per_patient_{tag}.csv", index=False)
    np.savez_compressed(run_dir / f"probs_{tag}.npz", probs=probs)
    if (run_dir / "history.csv").exists():
        shutil.copy(run_dir / "history.csv", out / "history.csv")
    train_summary = {}
    if (run_dir / "train_summary.json").exists():
        train_summary = json.loads((run_dir / "train_summary.json").read_text())

    record = {
        "name": cfg.name,
        "model": cfg.model.name,
        "recipe": cfg.recipe,
        "split": split,
        "split_fingerprint": split_fingerprint(split_ids),
        "checkpoint": checkpoint,
        "checkpoint_epoch": meta.get("epoch"),
        "threshold": thr,
        "tta": "identity + horizontal flip" if tta else None,
        "img_size": cfg.data.img_size,
        "eval_resolution": "native (256x256), probabilities upsampled bilinearly",
        "inference_seconds": round(seconds, 1),
        "metrics": summary,
        "train": train_summary,
    }
    (out / f"metrics_{tag}.json").write_text(json.dumps(record, indent=2))

    if split == "test" and not tta:
        record["error_analysis"] = run_error_analysis(cfg.name, slices, probs, sdf, out, thr)
    return record


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows consoles
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--tta", action="store_true", help="horizontal-flip test-time augmentation")
    args = ap.parse_args(argv)
    rec = evaluate_run(resolve(args.run_dir), args.split, args.checkpoint, tta=args.tta)
    m = rec["metrics"]
    print(
        f"[eval] {rec['name']} {args.split}{' +TTA' if args.tta else ''}: "
        f"patients={m['n_patients']}"
    )
    for k in ("dice", "iou", "precision", "recall", "dice_tumor_slices", "fp_slice_rate"):
        print(f"  {k:18s} {m[k]['mean']:.4f} ± {m[k]['std']:.4f}  (n={m[k]['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
