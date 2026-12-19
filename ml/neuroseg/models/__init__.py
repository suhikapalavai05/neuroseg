"""Model factory. Both models output raw logits of shape (B, 1, H, W)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from neuroseg.config import ModelConfig
from neuroseg.models.unet import UNet


class DropoutAfter(nn.Module):
    """Wrap a module and apply channel dropout to its output (keeps the wrapped signature)."""

    def __init__(self, module: nn.Module, p: float) -> None:
        super().__init__()
        self.module = module
        self.dropout = nn.Dropout2d(p)

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.dropout(self.module(*args, **kwargs))


def build_model(cfg: ModelConfig, pretrained: bool = True) -> nn.Module:
    """``pretrained=False`` skips downloading encoder weights (used when loading a checkpoint)."""
    if cfg.name == "unet_scratch":
        return UNet(cfg.in_channels, 1, base=cfg.base_channels, dropout=cfg.dropout)
    if cfg.name == "unet_resnet34":
        import segmentation_models_pytorch as smp

        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=cfg.encoder_weights if pretrained else None,
            in_channels=cfg.in_channels,
            classes=1,
        )
        # Same regularisation as the scratch model: Dropout2d after every decoder block.
        # This is also what MC-dropout samples at inference time.
        if cfg.dropout > 0:
            model.decoder.blocks = nn.ModuleList(
                DropoutAfter(b, cfg.dropout) for b in model.decoder.blocks
            )
        return model
    raise ValueError(f"Unknown model: {cfg.name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Deepest encoder stage — where Grad-CAM is computed."""
    if isinstance(model, UNet):
        return model.bottleneck
    encoder = getattr(model, "encoder", None)
    if encoder is not None and hasattr(encoder, "layer4"):
        return encoder.layer4
    raise ValueError("Unsupported model for Grad-CAM")
