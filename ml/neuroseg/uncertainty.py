"""Test-time augmentation and Monte-Carlo dropout.

MC-dropout (Gal & Ghahramani, 2016): keep the decoder's Dropout2d layers *sampling* at inference
(BatchNorm stays in eval mode), run T stochastic passes, and read uncertainty from the spread.

``MCDropout2d`` implements channel dropout with ``torch.rand_like`` so that the same behaviour
survives ONNX export (it becomes a ``RandomUniformLike`` node that ONNX Runtime re-samples on
every run). ``nn.Dropout2d`` would be exported as a no-op.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

EPS = 1e-6


class MCDropout2d(nn.Module):
    """Channel dropout that can stay active in eval mode (``always_on``)."""

    def __init__(self, p: float, always_on: bool = False) -> None:
        super().__init__()
        self.p = p
        self.always_on = always_on

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (self.training or self.always_on) or self.p == 0:
            return x
        keep = (torch.rand_like(x[:, :, :1, :1]) >= self.p).to(x.dtype)
        return x * keep / (1.0 - self.p)


def set_mc_dropout(model: nn.Module, enabled: bool) -> int:
    """Swap every ``nn.Dropout2d`` for an ``MCDropout2d`` (or toggle existing ones).

    Dropout has no parameters, so checkpoints load unchanged. Returns the number of layers.
    """
    count = 0
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Dropout2d):
            replacement = MCDropout2d(child.p, always_on=enabled)
            replacement.train(child.training)  # new modules default to train mode
            setattr(model, name, replacement)
            count += 1
        elif isinstance(child, MCDropout2d):
            child.always_on = enabled
            count += 1
        else:
            count += set_mc_dropout(child, enabled)
    return count


@dataclass
class MCResult:
    mean: np.ndarray  # (B, H, W) mean foreground probability
    std: np.ndarray  # (B, H, W) std of the probability across samples
    entropy: np.ndarray  # (B, H, W) predictive entropy of the mean, in bits (0..1)
    mutual_info: np.ndarray  # (B, H, W) epistemic part (BALD), in bits


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def summarize_samples(samples: np.ndarray) -> MCResult:
    """``samples``: (T, B, H, W) probabilities."""
    mean = samples.mean(0)
    entropy = binary_entropy(mean)
    expected_entropy = binary_entropy(samples).mean(0)
    return MCResult(
        mean=mean,
        std=samples.std(0),
        entropy=entropy,
        mutual_info=np.clip(entropy - expected_entropy, 0, None),
    )


@torch.no_grad()
def mc_dropout_predict(model: nn.Module, x: torch.Tensor, n_samples: int = 10) -> MCResult:
    model.eval()
    set_mc_dropout(model, True)
    try:
        samples = torch.stack([torch.sigmoid(model(x).float())[:, 0] for _ in range(n_samples)])
    finally:
        set_mc_dropout(model, False)
    return summarize_samples(samples.cpu().numpy())


@torch.no_grad()
def tta_predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Average of identity + horizontal flip (the only flip used in training).

    Vertical flips/rotations are deliberately excluded: anatomy is not symmetric that way, and
    the model never saw such inputs.
    """
    model.eval()
    p = torch.sigmoid(model(x).float())
    p_flip = torch.sigmoid(model(torch.flip(x, dims=[-1])).float())
    return ((p + torch.flip(p_flip, dims=[-1])) / 2)[:, 0]


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under ROC via the Mann-Whitney U statistic (ties get average ranks)."""
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    # average ranks for ties
    _, first, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    probs, labels = probs.ravel(), labels.ravel().astype(np.float64)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(ece)
