"""Does MC-dropout uncertainty point at the model's mistakes? Measured on the test patients.

    python -m neuroseg.uncertainty_eval --run-dir ml/runs/unet_resnet34 --samples 10

Reported (``reports/<name>/uncertainty_test.json`` + figures in ``reports/explain/``):

* Dice of the MC-mean prediction vs the deterministic prediction (per patient, mean ± std).
* Pixel-level AUROC of predictive entropy for detecting *wrong* pixels (FP ∪ FN), over pixels
  inside the head (image intensity > 0), pooled across slices with a fixed random subsample.
* Slice-level Spearman correlation between mean entropy over the predicted ∪ true tumor region
  and (1 − Dice), on tumor-present slices.
* Expected calibration error (15 bins) of the deterministic vs MC-mean probabilities.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from neuroseg.checkpoint import load_checkpoint  # noqa: E402
from neuroseg.data.lgg import build_index, read_image, read_mask  # noqa: E402
from neuroseg.data.split import apply_split, load_split  # noqa: E402
from neuroseg.engine import get_device  # noqa: E402
from neuroseg.explain import grad_cam  # noqa: E402
from neuroseg.inference import prepare, to_native  # noqa: E402
from neuroseg.metrics import add_slice_scores, confusion, per_patient  # noqa: E402
from neuroseg.paths import REPORTS_DIR, resolve, resolve_data  # noqa: E402
from neuroseg.seed import seed_everything  # noqa: E402
from neuroseg.uncertainty import (  # noqa: E402
    auroc,
    expected_calibration_error,
    mc_dropout_predict,
)

PIXELS_PER_SLICE = 2000  # random head pixels per slice for pooled AUROC / ECE


def run(
    run_dir: Path, n_samples: int = 10, batch_size: int = 16, reports_dir: Path = REPORTS_DIR
) -> dict[str, Any]:
    seed_everything(0)
    device = get_device()
    model, cfg, _ = load_checkpoint(run_dir / "best.pt", device)
    if cfg.train.num_threads:
        torch.set_num_threads(cfg.train.num_threads)
    thr = cfg.train.threshold
    df = build_index(resolve_data(cfg.data.root))
    sdf = apply_split(df, load_split(resolve(cfg.data.split_file)))["test"]
    rng = np.random.default_rng(0)

    det_rows, mc_rows, slice_unc = [], [], []
    pix_ent, pix_err, cal_det, cal_mc, cal_y = [], [], [], [], []
    for start in range(0, len(sdf), batch_size):
        chunk = sdf.iloc[start : start + batch_size]
        images = [read_image(p) for p in chunk.image_path]
        gts = [read_mask(p) for p in chunk.mask_path]
        x = torch.from_numpy(np.stack([prepare(im, cfg.data.img_size) for im in images]))
        x = x.to(device)
        with torch.no_grad():
            det = torch.sigmoid(model(x).float())[:, 0].cpu().numpy()
        mc = mc_dropout_predict(model, x, n_samples)
        for j, (im, gt) in enumerate(zip(images, gts, strict=True)):
            size = im.shape[:2]
            p_det = to_native(det[j], size)
            p_mc = to_native(mc.mean[j], size)
            ent = to_native(mc.entropy[j], size)
            det_rows.append(confusion(p_det > thr, gt))
            mc_rows.append(confusion(p_mc > thr, gt))
            err = (p_det > thr) != gt.astype(bool)
            head = im.max(axis=2) > 0
            idx = np.flatnonzero(head)
            pick = rng.choice(idx, size=min(PIXELS_PER_SLICE, len(idx)), replace=False)
            pix_ent.append(ent.ravel()[pick])
            pix_err.append(err.ravel()[pick])
            cal_det.append(p_det.ravel()[pick])
            cal_mc.append(p_mc.ravel()[pick])
            cal_y.append(gt.ravel()[pick])
            region = (p_det > thr) | gt.astype(bool)
            slice_unc.append(float(ent[region].mean()) if region.any() else float(ent.mean()))

    meta = sdf[["patient_id", "slice_idx", "rel_pos"]].reset_index(drop=True)
    s_det = add_slice_scores(pd.concat([meta, pd.DataFrame(det_rows)], axis=1))
    s_mc = add_slice_scores(pd.concat([meta, pd.DataFrame(mc_rows)], axis=1))
    s_det["entropy"] = slice_unc
    pts_det, pts_mc = per_patient(s_det), per_patient(s_mc)
    pos = s_det[s_det.gt_px > 0]
    rho = spearmanr(pos.entropy, 1 - pos.dice)
    ent_all, err_all = np.concatenate(pix_ent), np.concatenate(pix_err)
    y = np.concatenate(cal_y)
    result = {
        "name": cfg.name,
        "recipe": cfg.recipe,
        "mc_samples": n_samples,
        "dropout_p": cfg.model.dropout,
        "dice_deterministic": _ms(pts_det.dice),
        "dice_mc_mean": _ms(pts_mc.dice),
        "pixel_auroc_entropy_vs_error": auroc(ent_all, err_all),
        "pixel_sample_size": int(len(ent_all)),
        "pixel_error_rate": float(err_all.mean()),
        "slice_spearman_entropy_vs_1_minus_dice": {
            "rho": float(rho.statistic),
            "p": float(rho.pvalue),
            "n_slices": len(pos),
        },
        "ece_deterministic": expected_calibration_error(np.concatenate(cal_det), y),
        "ece_mc_mean": expected_calibration_error(np.concatenate(cal_mc), y),
    }
    out = reports_dir / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "uncertainty_test.json").write_text(json.dumps(result, indent=2))
    _figure(model, cfg.data.img_size, sdf, s_det, n_samples, thr, reports_dir / "explain", cfg.name)
    return result


def _ms(s: pd.Series) -> dict[str, float]:
    return {"mean": float(s.mean()), "std": float(s.std(ddof=1))}


def _figure(
    model: torch.nn.Module,
    img_size: int,
    sdf: pd.DataFrame,
    slices: pd.DataFrame,
    n_samples: int,
    thr: float,
    out_dir: Path,
    name: str,
) -> None:
    """Rows: 4 tumor slices (2 good, 2 poor). Cols: image+GT, prediction, uncertainty, Grad-CAM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = slices[slices.gt_px > 500].sort_values("dice")
    picks = list(pos.index[:2]) + list(pos.index[-2:])
    fig, axes = plt.subplots(len(picks), 4, figsize=(10, 2.6 * len(picks)), facecolor="#0b0f17")
    titles = ["FLAIR + expert mask", "prediction", "MC-dropout entropy", "Grad-CAM (encoder)"]
    for r, i in enumerate(picks):
        im, gt = read_image(sdf.image_path.iloc[i]), read_mask(sdf.mask_path.iloc[i])
        x = torch.from_numpy(prepare(im, img_size))[None]
        with torch.no_grad():
            prob = to_native(torch.sigmoid(model(x).float())[0, 0].numpy(), im.shape[:2])
        mc = mc_dropout_predict(model, x, n_samples)
        ent = to_native(mc.entropy[0], im.shape[:2])
        cam = to_native(grad_cam(model, x, thr)[0].numpy(), im.shape[:2])
        pred_mask = prob > thr
        heat = {2: ent, 3: cam}
        for c, ax in enumerate(axes[r]):
            ax.imshow(im[..., 1], cmap="gray")
            if c == 0:
                ax.contour(gt, levels=[0.5], colors="#3ddc97", linewidths=1)
            elif c == 1:
                ax.imshow(np.ma.masked_where(~pred_mask, pred_mask), cmap="autumn", alpha=0.55)
                ax.contour(gt, levels=[0.5], colors="#3ddc97", linewidths=0.8)
            else:
                ax.imshow(heat[c], cmap="magma" if c == 2 else "jet", alpha=0.55, vmin=0, vmax=1)
            ax.axis("off")
            if r == 0:
                ax.set_title(titles[c], color="#e6edf3", fontsize=9)
        axes[r][0].text(
            4, 14, f"Dice {slices.dice[i]:.2f}", color="#e6edf3", fontsize=8,
            bbox={"facecolor": "#0b0f17", "alpha": 0.7, "pad": 2},
        )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_uncertainty_gradcam.png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--samples", type=int, default=10)
    args = ap.parse_args(argv)
    print(json.dumps(run(resolve(args.run_dir), args.samples), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
