"""Dice + BCE loss.

BCE gives well-behaved per-pixel gradients; soft Dice counteracts the ~1% tumor-pixel imbalance
found in EDA. Dice is computed over the whole batch (not per image) so tumor-free slices don't
produce a degenerate 0/0 term.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    target = target.float()
    inter = (probs * target).sum()
    denom = probs.sum() + target.sum()
    return 1 - (2 * inter + smooth) / (denom + smooth)


class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits.float(), target.float())
        return self.dice_weight * soft_dice_loss(logits, target) + self.bce_weight * bce
