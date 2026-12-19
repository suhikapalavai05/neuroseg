"""Tiny synthetic LGG-like dataset so the full pipeline runs offline (tests, CI, demos).

Each synthetic "patient" is a 3-D volume: an ellipsoidal brain with smoothed texture, a bright
skull rim, and (usually) one irregular ellipsoidal tumor that is hyperintense on the FLAIR
channel. Slices are written in the exact ``kaggle_3m`` layout. The data is obviously fake and
only exists to exercise code paths — never report metrics on it as if they were real.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _smooth_noise(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    noise = rng.standard_normal((size, size)).astype(np.float32)
    noise = np.asarray(cv2.GaussianBlur(noise, (0, 0), sigma), dtype=np.float32)
    return noise / (np.abs(noise).max() + 1e-6)


def _make_patient(
    rng: np.random.Generator, size: int, n_slices: int, tumor_prob: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size / 2 + rng.uniform(-8, 8)
    cy = size / 2 + rng.uniform(-8, 8)
    ax, ay = size * rng.uniform(0.30, 0.36), size * rng.uniform(0.36, 0.42)
    angle = rng.uniform(-0.15, 0.15)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    xr = (xx - cx) * cos_a + (yy - cy) * sin_a
    yr = -(xx - cx) * sin_a + (yy - cy) * cos_a

    has_tumor = rng.random() < tumor_prob
    # Tumor centre in slice units; extent from ~2 slices (small) to ~40% of the volume.
    tz = rng.uniform(0.3, 0.7) * n_slices
    tr_z = rng.uniform(1.5, max(2.0, 0.2 * n_slices))
    t_r = size * rng.uniform(0.03, 0.14)  # in-plane radius: small lesions are deliberate
    t_ang = rng.uniform(0, 2 * np.pi)
    t_dist = rng.uniform(0.15, 0.55)
    tcx = cx + np.cos(t_ang) * ax * t_dist
    tcy = cy + np.sin(t_ang) * ay * t_dist
    t_shape = _smooth_noise(rng, size, sigma=size / 40)
    texture = _smooth_noise(rng, size, sigma=2.0)
    gyri = np.sin(_smooth_noise(rng, size, sigma=size / 25) * 18.0)

    images, masks = [], []
    for z in range(n_slices):
        zn = (z - (n_slices - 1) / 2) / ((n_slices - 1) / 2)  # -1 .. 1
        scale = np.sqrt(max(1e-3, 1 - 0.85 * zn**2))
        r = np.sqrt((xr / (ax * scale)) ** 2 + (yr / (ay * scale)) ** 2)
        brain = (r < 1.0).astype(np.float32)
        skull = ((r >= 1.0) & (r < 1.12)).astype(np.float32)

        mask = np.zeros((size, size), np.uint8)
        if has_tumor and abs(z - tz) < tr_z:
            cs = np.sqrt(1 - ((z - tz) / tr_z) ** 2)
            d = np.sqrt((xx - tcx) ** 2 + (yy - tcy) ** 2) / (t_r * cs + 1e-6)
            mask = ((d + 0.35 * t_shape) < 1.0).astype(np.uint8) * (brain > 0)
            mask = mask.astype(np.uint8)

        base = brain * (0.45 + 0.12 * gyri + 0.05 * texture)
        pre = base * 0.9 + skull * 0.7
        flair = base * 0.75 + skull * 0.35 + mask * 0.45
        post = base * 0.85 + skull * 0.8 + mask * 0.2 * (1 + _ring(mask))
        img = np.stack([pre, flair, post], axis=-1)
        img += rng.normal(0, 0.02, img.shape).astype(np.float32)
        img = np.clip(img * 255 * rng.uniform(0.85, 1.05), 0, 255).astype(np.uint8)
        images.append(img)
        masks.append(mask * 255)
    return images, masks


def _ring(mask: np.ndarray) -> np.ndarray:
    """Rim enhancement on post-contrast, a common (if crude) tumor appearance."""
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=2)
    return (mask - eroded).astype(np.float32)


def generate_synthetic_dataset(
    out_dir: str | Path,
    n_patients: int = 16,
    n_slices: int = 24,
    size: int = 256,
    tumor_prob: float = 0.9,
    seed: int = 0,
) -> Path:
    """Write ``n_patients`` synthetic volumes into ``out_dir/kaggle_3m``. Returns that path."""
    rng = np.random.default_rng(seed)
    root = Path(out_dir) / "kaggle_3m"
    root.mkdir(parents=True, exist_ok=True)
    for p in range(1, n_patients + 1):
        case = f"SYNTH_{p:03d}"
        case_dir = root / case
        case_dir.mkdir(exist_ok=True)
        images, masks = _make_patient(rng, size, n_slices, tumor_prob)
        for i, (img, mask) in enumerate(zip(images, masks, strict=True), start=1):
            cv2.imwrite(str(case_dir / f"{case}_{i}.tif"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(case_dir / f"{case}_{i}_mask.tif"), mask)
    (root / "index.csv").unlink(missing_ok=True)
    (Path(out_dir) / "SYNTHETIC_DATA_NOT_REAL.txt").write_text(
        "Procedurally generated images for offline testing only. Not real MRI.\n",
        encoding="utf-8",
    )
    return root
