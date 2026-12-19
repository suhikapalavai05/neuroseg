"""PyTorch dataset over the per-slice index produced by :func:`neuroseg.data.lgg.build_index`."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from neuroseg.data.lgg import read_image, read_mask
from neuroseg.data.transforms import preprocess


def load_resized(
    image_path: str, mask_path: str, size: int | None
) -> tuple[np.ndarray, np.ndarray]:
    image, mask = read_image(image_path), read_mask(mask_path)
    if size is not None and image.shape[0] != size:
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return image, mask


class LGGSliceDataset(Dataset[dict[str, Any]]):
    """Slice dataset.

    ``cache_size`` pre-loads every slice into RAM, resized to that size (LGG at 256 px is
    ~0.8 GB; at 128 px ~0.2 GB). Augmentation still runs per access, so caching does not change
    what the model sees — it only removes repeated TIFF decoding, which dominates on CPU.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transform: A.Compose | None = None,
        cache_size: int | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self._cache: list[tuple[np.ndarray, np.ndarray]] | None = None
        if cache_size is not None:
            with ThreadPoolExecutor(max_workers=8) as pool:
                self._cache = list(
                    pool.map(
                        lambda r: load_resized(r[0], r[1], cache_size),
                        zip(self.df.image_path, self.df.mask_path, strict=True),
                    )
                )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict[str, Any]:
        row = self.df.iloc[i]
        if self._cache is not None:
            image, mask = self._cache[i]
        else:
            image, mask = read_image(row["image_path"]), read_mask(row["mask_path"])
        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        # Resize/affine use nearest for masks inside albumentations; re-binarise defensively.
        mask = (mask > 0).astype(np.float32)
        return {
            "image": torch.from_numpy(preprocess(image)),
            "mask": torch.from_numpy(mask)[None],
            "patient_id": row["patient_id"],
            "slice_idx": int(row["slice_idx"]),
            "index": i,
        }


def subsample_patients(df: pd.DataFrame, max_patients: int | None, seed: int) -> pd.DataFrame:
    """Keep a seeded random subset of patients (whole patients only — never partial volumes)."""
    if max_patients is None:
        return df
    patients = sorted(df["patient_id"].unique())
    if max_patients >= len(patients):
        return df
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(patients, size=max_patients, replace=False).tolist())
    return df[df["patient_id"].isin(keep)].reset_index(drop=True)


def drop_empty_slices(df: pd.DataFrame, keep_frac: float, seed: int) -> pd.DataFrame:
    """Randomly drop a fraction of tumor-free slices (training only) to rebalance classes."""
    if keep_frac >= 1.0:
        return df
    rng = np.random.default_rng(seed)
    empty = ~df["has_tumor"].astype(bool)
    drop = empty & (rng.random(len(df)) > keep_frac)
    return df[~drop].reset_index(drop=True)


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
