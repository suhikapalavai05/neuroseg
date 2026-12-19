"""Compare two evaluated models on the same patients (paired), and write the results table.

    python -m neuroseg.compare --a unet_scratch --b unet_resnet34

Writes ``reports/results.md``, ``reports/comparison.json``, ``reports/comparison.png`` and
``reports/training_curves.png``. The difference B − A is computed per patient (both models see
exactly the same test patients), with a percentile-bootstrap 95% CI over patients and a
Wilcoxon signed-rank test. With ~16 test patients these intervals are wide; that is reported,
not hidden.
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
from scipy.stats import wilcoxon  # noqa: E402

from neuroseg.paths import REPORTS_DIR  # noqa: E402

TABLE_METRICS = [
    ("dice", "Dice (per patient)"),
    ("iou", "IoU (per patient)"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("dice_tumor_slices", "Dice, tumor-present slices"),
    ("fp_slice_rate", "False-positive rate, tumor-free slices"),
]
PAIRED = ["dice", "iou", "dice_tumor_slices"]
LABELS = {"unet_scratch": "U-Net (scratch)", "unet_resnet34": "U-Net + ResNet34 (ImageNet)"}
COLORS = {"unet_scratch": "#7aa2f7", "unet_resnet34": "#ff3b6b"}


def bootstrap_ci(
    diff: np.ndarray, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_stats(pa: pd.DataFrame, pb: pd.DataFrame, metric: str) -> dict[str, Any]:
    m = pa[["patient_id", metric]].merge(pb[["patient_id", metric]], on="patient_id",
                                         suffixes=("_a", "_b")).dropna()  # fmt: skip
    diff = (m[f"{metric}_b"] - m[f"{metric}_a"]).to_numpy()
    lo, hi = bootstrap_ci(diff)
    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    return {
        "n_patients": len(diff),
        "mean_diff": float(diff.mean()),
        "ci95": [lo, hi],
        "wilcoxon_p": p,
        "b_better_patients": int((diff > 0).sum()),
    }


def _fmt(d: dict[str, float]) -> str:
    return f"{d['mean']:.3f} ± {d['std']:.3f}"


def compare(a: str, b: str, reports: Path = REPORTS_DIR, split: str = "test") -> dict[str, Any]:
    ma = json.loads((reports / a / f"metrics_{split}.json").read_text())
    mb = json.loads((reports / b / f"metrics_{split}.json").read_text())
    if ma["split_fingerprint"] != mb["split_fingerprint"]:
        raise ValueError("Models were evaluated on different splits — refusing to compare")
    pa = pd.read_csv(reports / a / f"per_patient_{split}.csv")
    pb = pd.read_csv(reports / b / f"per_patient_{split}.csv")
    paired = {m: paired_stats(pa, pb, m) for m in PAIRED}
    result = {"a": a, "b": b, "split": split, "paired_b_minus_a": paired,
              "a_metrics": ma["metrics"], "b_metrics": mb["metrics"]}  # fmt: skip
    (reports / "comparison.json").write_text(json.dumps(result, indent=2))
    epoch_minutes = {
        n: float(pd.read_csv(reports / n / "history.csv").seconds.median() / 60)
        for n in (a, b)
        if (reports / n / "history.csv").exists()
    }
    (reports / "results.md").write_text(
        results_markdown(ma, mb, paired, epoch_minutes), encoding="utf-8"
    )
    plot_comparison(a, b, pa, pb, ma, mb, reports / "comparison.png")
    plot_curves([a, b], reports, reports / "training_curves.png")
    return result


def results_markdown(
    ma: dict[str, Any],
    mb: dict[str, Any],
    paired: dict[str, Any],
    epoch_minutes: dict[str, float] | None = None,
) -> str:
    la, lb = LABELS.get(ma["name"], ma["name"]), LABELS.get(mb["name"], mb["name"])
    n = ma["metrics"]["n_patients"]
    lines = [
        f"| Metric (test, {n} patients, mean ± std across patients) | {la} | {lb} |",
        "|---|---:|---:|",
    ]
    for key, label in TABLE_METRICS:
        lines.append(f"| {label} | {_fmt(ma['metrics'][key])} | {_fmt(mb['metrics'][key])} |")
    sa, sb = ma["metrics"]["slice_level"], mb["metrics"]["slice_level"]
    lines.append(
        f"| Pooled Dice (all test pixels) | {sa['pooled_dice']:.3f} | {sb['pooled_dice']:.3f} |"
    )
    ta, tb = ma.get("train", {}), mb.get("train", {})
    if ta and tb:
        lines.append(f"| Parameters | {ta['params'] / 1e6:.1f} M | {tb['params'] / 1e6:.1f} M |")
        lines.append(
            f"| Best epoch / epochs run | {ta['best_epoch']} / {ta['epochs_run']} | "
            f"{tb['best_epoch']} / {tb['epochs_run']} |"
        )
        if epoch_minutes:
            # Median epoch time, not wall-clock: the dev laptop slept mid-run, which inflates
            # the total wall-clock in train_summary.json.
            ea, eb = epoch_minutes.get(ma["name"]), epoch_minutes.get(mb["name"])
            if ea is not None and eb is not None:
                lines.append(
                    f"| Median epoch time ({ta['device']}, both runs in parallel) | "
                    f"{ea:.1f} min | {eb:.1f} min |"
                )
    lines += ["", f"**Paired difference ({lb} − {la}), per patient:**", ""]
    lines += [
        "| Metric | Mean Δ | 95% bootstrap CI | Wilcoxon p | B better in |",
        "|---|---:|---:|---:|---:|",
    ]  # noqa: E501
    for key, st in paired.items():
        label = dict(TABLE_METRICS)[key]
        lines.append(
            f"| {label} | {st['mean_diff']:+.3f} | [{st['ci95'][0]:+.3f}, {st['ci95'][1]:+.3f}] | "
            f"{st['wilcoxon_p']:.3g} | {st['b_better_patients']}/{st['n_patients']} patients |"
        )
    recipe = {ma.get("recipe"), mb.get("recipe")}
    lines += [
        "",
        f"Recipe: `{'/'.join(sorted(r for r in recipe if r))}` — trained at "
        f"{ma['img_size']}×{ma['img_size']} px, evaluated at native 256×256 against the expert "
        "masks. Threshold 0.5, no test-time augmentation. Patient-level split "
        f"`{ma['split_fingerprint']}`.",
    ]
    return "\n".join(lines) + "\n"


def plot_comparison(
    a: str, b: str, pa: pd.DataFrame, pb: pd.DataFrame,
    ma: dict[str, Any], mb: dict[str, Any], out: Path,
) -> None:  # fmt: skip
    keys = ["dice", "iou", "precision", "recall", "dice_tumor_slices"]
    names = ["Dice", "IoU", "Precision", "Recall", "Dice\n(tumor slices)"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(len(keys))
    for off, (name, m) in zip([-0.2, 0.2], [(a, ma), (b, mb)], strict=True):
        means = [m["metrics"][k]["mean"] for k in keys]
        stds = [m["metrics"][k]["std"] for k in keys]
        ax.bar(x + off, means, 0.38, yerr=stds, capsize=3, label=LABELS.get(name, name),
               color=COLORS.get(name, "gray"), alpha=0.9)  # fmt: skip
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Test metrics (mean ± std across patients)")
    ax.legend(loc="lower right", fontsize=8)
    pairs = pa[["patient_id", "dice"]].merge(pb[["patient_id", "dice"]], on="patient_id")
    for _, r in pairs.iterrows():
        better = r.dice_y >= r.dice_x
        ax2.plot([0, 1], [r.dice_x, r.dice_y], color="#3ddc97" if better else "#f7768e", alpha=0.7)
    ax2.scatter(np.zeros(len(pairs)), pairs.dice_x, color=COLORS.get(a, "gray"), zorder=3)
    ax2.scatter(np.ones(len(pairs)), pairs.dice_y, color=COLORS.get(b, "gray"), zorder=3)
    ax2.set_xticks([0, 1], ["scratch", "pretrained"])
    ax2.set_xlim(-0.3, 1.3)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Per-patient Dice (paired)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_curves(names: list[str], reports: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for n in names:
        p = reports / n / "history.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p)
        c = COLORS.get(n)
        axes[0].plot(h.epoch, h.train_loss, color=c, label=f"{LABELS.get(n, n)} train")
        axes[0].plot(h.epoch, h.val_loss, color=c, ls="--", label=f"{LABELS.get(n, n)} val")
        axes[1].plot(h.epoch, h.val_dice_patient, color=c, marker="o", ms=3, label=LABELS.get(n, n))
    axes[0].set(title="Dice+BCE loss", xlabel="epoch")
    axes[1].set(title="Validation Dice (per patient)", xlabel="epoch", ylim=(0, 1))
    for ax in axes:
        ax.legend(fontsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows consoles
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="unet_scratch")
    ap.add_argument("--b", default="unet_resnet34")
    args = ap.parse_args(argv)
    compare(args.a, args.b)
    print((REPORTS_DIR / "results.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
