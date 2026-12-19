"""Inference on native-resolution slices.

The model runs at ``img_size``; probabilities are upsampled back to each slice's native size
so that all reported metrics compare against the *original* expert masks.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import cv2
import numpy as np
import torch
from torch import nn

from neuroseg.data.lgg import read_image
from neuroseg.data.transforms import preprocess


def prepare(image_rgb: np.ndarray, img_size: int) -> np.ndarray:
    """uint8 RGB at any size -> float32 CHW at model size (same resize as training cache)."""
    if image_rgb.shape[:2] != (img_size, img_size):
        image_rgb = cv2.resize(image_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return preprocess(image_rgb)


@torch.no_grad()
def predict_batch(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) normalised -> (B, H, W) probabilities."""
    model.eval()
    return torch.sigmoid(model(x).float())[:, 0]


def to_native(prob: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    if prob.shape == (h, w):
        return prob
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def iter_predictions(
    model: nn.Module,
    image_paths: Sequence[str],
    img_size: int,
    device: torch.device,
    batch_size: int = 16,
    tta: bool = False,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yields ``(index, image_rgb_native, prob_native)`` for each path, in order.

    ``tta=True`` averages the prediction with its horizontal-flip counterpart.
    """
    from neuroseg.uncertainty import tta_predict

    for start in range(0, len(image_paths), batch_size):
        chunk = image_paths[start : start + batch_size]
        images = [read_image(p) for p in chunk]
        x = torch.from_numpy(np.stack([prepare(im, img_size) for im in images])).to(device)
        probs = (tta_predict(model, x) if tta else predict_batch(model, x)).cpu().numpy()
        for j, (im, pr) in enumerate(zip(images, probs, strict=True)):
            yield start + j, im, to_native(pr, im.shape[:2])
