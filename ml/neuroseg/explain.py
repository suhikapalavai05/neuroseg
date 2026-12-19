"""Grad-CAM (Selvaraju et al., 2017) adapted to segmentation.

Target score: the sum of logits over the pixels the model itself predicts as tumor (or over all
pixels when nothing is predicted). The CAM shows which regions of the deepest encoder stage
drive that prediction. It is a coarse (4x4 for ResNet34 at 128 px, 8x8 for the scratch
U-Net) map upsampled to the image — an explanation aid, not a segmentation.

``GradCAMModule`` returns ``(logits, activations)`` so it can be saved with ``torch.export``;
the backend worker then computes the gradient with plain ``torch.autograd`` and needs neither
segmentation_models_pytorch nor the training stack.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from neuroseg.models import gradcam_target_layer


class GradCAMModule(nn.Module):
    """Wraps a model; forward returns ``(logits, target_layer_activations)``."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._acts: list[torch.Tensor] = []
        self._handle = gradcam_target_layer(model).register_forward_hook(self._hook)

    def remove(self) -> None:
        """Detach the hook from the wrapped model."""
        self._handle.remove()

    def _hook(self, _m: nn.Module, _i: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        self._acts.append(out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._acts.clear()
        logits = self.model(x)
        return logits, self._acts[-1]


def cam_from(
    logits: torch.Tensor, acts: torch.Tensor, out_size: tuple[int, int], threshold: float = 0.5
) -> torch.Tensor:
    """Compute Grad-CAM maps in [0, 1], shape (B, H, W). ``acts`` must require grad."""
    with torch.no_grad():
        mask = (torch.sigmoid(logits) > threshold).float()
        empty = mask.flatten(1).sum(1) == 0
        mask[empty] = 1.0
    score = (logits * mask).sum()
    (grads,) = torch.autograd.grad(score, acts)
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    lo, hi = flat.min(1).values[:, None, None], flat.max(1).values[:, None, None]
    return ((cam - lo) / (hi - lo + 1e-8)).detach()


def grad_cam(model: nn.Module, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Convenience wrapper for an eager model. Returns (B, H, W) maps in [0, 1]."""
    model.eval()
    wrapper = GradCAMModule(model)
    try:
        with torch.enable_grad():
            logits, acts = wrapper(x)
            return cam_from(logits, acts, (x.shape[-2], x.shape[-1]), threshold)
    finally:
        wrapper.remove()
