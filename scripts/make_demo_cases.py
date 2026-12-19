"""Copy a handful of held-out *test* slices into the backend as demo cases.

    NEUROSEG_DATA_DIR=... python scripts/make_demo_cases.py

Picks (deterministically, from the ResNet34 per-slice test results): three well-segmented
tumors of different sizes, one hard case the model gets wrong, and one tumor-free slice.
Images come from the LGG MRI Segmentation dataset (CC BY-NC-SA 4.0); see docs/DATASET.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from neuroseg.data.lgg import build_index, read_image, read_mask  # noqa: E402
from neuroseg.paths import resolve_data  # noqa: E402

OUT = ROOT / "backend" / "neuroseg_api" / "demo_cases"


def main() -> int:
    slices = pd.read_csv(ROOT / "reports/unet_resnet34/per_slice_test.csv")
    idx = build_index(resolve_data("raw/lgg"))
    df = slices.merge(
        idx[["case_id", "slice_idx", "image_path", "mask_path"]], on=["case_id", "slice_idx"]
    )
    pos = df[df.gt_px > 0]
    picks: list[tuple[str, str, pd.Series]] = []
    used: set[str] = set()

    def take(frame: pd.DataFrame, title: str, note: str) -> None:
        for _, row in frame.iterrows():
            if row.patient_id not in used:
                used.add(row.patient_id)
                picks.append((title, note, row))
                return

    take(
        pos[pos.gt_px > 3000].sort_values("dice", ascending=False),
        "Large lesion",
        "A large FLAIR-hyperintense lesion; the model segments it well.",
    )
    take(
        pos[(pos.gt_px > 1000) & (pos.gt_px < 2500)].sort_values("dice", ascending=False),
        "Medium lesion",
        "A medium-sized lesion.",
    )
    take(
        pos[(pos.gt_px > 300) & (pos.gt_px < 900)].sort_values("dice", ascending=False),
        "Small lesion",
        "A small lesion, the size class where the model is weakest overall.",
    )
    take(
        pos[pos.gt_px > 1500].sort_values("dice"),
        "Hard case",
        "A failure case kept on purpose: the model misses most of this lesion.",
    )
    neg = df[(df.gt_px == 0) & (df.rel_pos.between(0.35, 0.65))].sort_values("slice_idx")
    take(neg, "No lesion", "A slice without tumor; the expected output is an empty mask.")

    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, (title, note, row) in enumerate(picks, 1):
        cid = f"case-{i:02d}"
        img = read_image(row.image_path)
        cv2.imwrite(str(OUT / f"{cid}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT / f"{cid}_mask.png"), read_mask(row.mask_path) * 255)
        cases.append(
            {
                "id": cid,
                "title": title,
                "description": note,
                "tumor_px": int(row.gt_px),
                "reference_dice_resnet34": round(float(row.dice), 3),
                "split": "test",
            }
        )
    meta = {
        "source": "LGG MRI Segmentation (Buda et al. 2019; TCGA-LGG via TCIA), CC BY-NC-SA 4.0",
        "note": "Held-out test-set slices. Reference Dice from reports/unet_resnet34.",
        "cases": cases,
    }
    (OUT / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    for c in cases:
        print(c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
