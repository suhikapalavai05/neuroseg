"""Indexing for the LGG MRI Segmentation dataset (Buda et al., TCIA / Kaggle ``kaggle_3m``).

Layout on disk::

    kaggle_3m/
      TCGA_CS_4941_19960909/
        TCGA_CS_4941_19960909_1.tif        # 256x256x3 (pre-contrast, FLAIR, post-contrast)
        TCGA_CS_4941_19960909_1_mask.tif   # 256x256, values {0, 255}

The synthetic fallback (``neuroseg.data.synthetic``) writes the exact same layout, so every
downstream component works identically on either source.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SLICE_RE = re.compile(r"^(?P<case>.+)_(?P<idx>\d+)\.tif$")
INDEX_COLUMNS = [
    "patient_id",
    "case_id",
    "slice_idx",
    "n_slices",
    "rel_pos",
    "image_path",
    "mask_path",
    "tumor_px",
    "has_tumor",
]


def patient_id_from_case(case_id: str) -> str:
    """``TCGA_CS_4941_19960909`` -> ``TCGA_CS_4941``.

    A case folder is one *study*; grouping on the TCGA patient barcode guarantees that two
    studies of the same person can never land on different sides of the split.
    """
    parts = case_id.split("_")
    if parts[0] == "TCGA" and len(parts) >= 3:
        return "_".join(parts[:3])
    return case_id


def find_lgg_root(root: str | Path) -> Path:
    """Return the directory that directly contains case folders.

    Accepts the extracted Kaggle archive (which nests ``kaggle_3m`` and sometimes duplicates it)
    or a directory that already holds case folders.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Data root not found: {root}")
    if any(root.glob("*/*_mask.tif")):
        return root
    for candidate in sorted(root.rglob("kaggle_3m")):
        if candidate.is_dir() and any(candidate.glob("*/*_mask.tif")):
            return candidate
    raise FileNotFoundError(
        f"No LGG-style case folders under {root}. Run `python scripts/download_data.py` first."
    )


def read_image(path: str | Path) -> np.ndarray:
    """Read an MRI slice as uint8 RGB (H, W, 3)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise OSError(f"Could not read image: {path}")
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    elif img.shape[2] == 4:
        img = img[..., :3]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def read_mask(path: str | Path) -> np.ndarray:
    """Read a mask as uint8 {0, 1} (H, W)."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise OSError(f"Could not read mask: {path}")
    return (mask > 127).astype(np.uint8)


def build_index(root: str | Path, cache: bool = True) -> pd.DataFrame:
    """Scan the dataset into a per-slice table (cached as ``index.csv`` next to the cases)."""
    data_root = find_lgg_root(root)
    cache_path = data_root / "index.csv"
    if cache and cache_path.exists():
        df = pd.read_csv(cache_path)
        df["image_path"] = df["image_path"].map(lambda p: str(data_root / p))
        df["mask_path"] = df["mask_path"].map(lambda p: str(data_root / p))
        return df

    rows = []
    for img_path in sorted(data_root.glob("*/*.tif")):
        if img_path.stem.endswith("_mask"):
            continue
        m = SLICE_RE.match(img_path.name)
        if not m:
            continue
        mask_path = img_path.with_name(f"{img_path.stem}_mask.tif")
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask for {img_path}")
        tumor_px = int(read_mask(mask_path).sum())
        case_id = img_path.parent.name
        rows.append(
            {
                "patient_id": patient_id_from_case(case_id),
                "case_id": case_id,
                "slice_idx": int(m.group("idx")),
                "image_path": str(img_path),
                "mask_path": str(mask_path),
                "tumor_px": tumor_px,
            }
        )
    if not rows:
        raise FileNotFoundError(f"No slices found under {data_root}")

    df = pd.DataFrame(rows).sort_values(["case_id", "slice_idx"]).reset_index(drop=True)
    df["n_slices"] = df.groupby("case_id")["slice_idx"].transform("max")
    # 0 = first slice of the volume, 1 = last; used for "edge slice" error analysis.
    df["rel_pos"] = (df["slice_idx"] - 1) / (df["n_slices"] - 1).clip(lower=1)
    df["has_tumor"] = df["tumor_px"] > 0
    df = df[INDEX_COLUMNS]

    if cache:
        out = df.copy()
        out["image_path"] = out["image_path"].map(
            lambda p: Path(p).relative_to(data_root).as_posix()
        )
        out["mask_path"] = out["mask_path"].map(lambda p: Path(p).relative_to(data_root).as_posix())
        out.to_csv(cache_path, index=False)
    return df
