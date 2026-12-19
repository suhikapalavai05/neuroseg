"""Plain U-Net (Ronneberger et al., 2015) trained from scratch.

Differences from the original paper: same-padding convolutions (output size == input size),
BatchNorm, and Dropout2d after every decoder block (enables MC-dropout uncertainty).
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = ConvBlock(out_ch * 2, out_ch)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        return self.dropout(self.conv(torch.cat([x, skip], dim=1)))


class UNet(nn.Module):
    def __init__(
        self, in_ch: int = 3, out_ch: int = 1, base: int = 32, depth: int = 4, dropout: float = 0.0
    ) -> None:
        super().__init__()
        chs = [base * 2**i for i in range(depth + 1)]
        self.inc = ConvBlock(in_ch, chs[0])
        self.downs = nn.ModuleList(ConvBlock(chs[i], chs[i + 1]) for i in range(depth - 1))
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(chs[depth - 1], chs[depth])
        self.ups = nn.ModuleList(Up(chs[i + 1], chs[i], dropout) for i in reversed(range(depth)))
        self.head = nn.Conv2d(chs[0], out_ch, 1)
        self.depth = depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 2**self.depth or x.shape[-2] % 2**self.depth:
            raise ValueError(f"Input H/W must be divisible by {2**self.depth}")
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(self.pool(skips[-1])))
        x = self.bottleneck(self.pool(skips[-1]))
        for up, skip in zip(self.ups, reversed(skips), strict=True):
            x = up(x, skip)
        return self.head(x)
