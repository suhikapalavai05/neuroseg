from __future__ import annotations

import pytest
import torch

from neuroseg.config import ModelConfig
from neuroseg.losses import DiceBCELoss, soft_dice_loss
from neuroseg.models import DropoutAfter, build_model, gradcam_target_layer
from neuroseg.models.unet import UNet


@pytest.mark.parametrize("name", ["unet_scratch", "unet_resnet34"])
def test_models_keep_spatial_size_and_single_channel(name: str) -> None:
    model = build_model(ModelConfig(name=name, base_channels=8), pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    assert gradcam_target_layer(model) is not None


def test_resnet_unet_has_decoder_dropout() -> None:
    model = build_model(ModelConfig(name="unet_resnet34", dropout=0.3), pretrained=False)
    assert all(isinstance(b, DropoutAfter) for b in model.decoder.blocks)


def test_dropout_makes_train_mode_stochastic() -> None:
    torch.manual_seed(0)
    model = UNet(base=4, dropout=0.5).train()
    x = torch.randn(1, 3, 32, 32)
    assert not torch.allclose(model(x), model(x))
    model.eval()
    assert torch.allclose(model(x), model(x))


def test_unet_rejects_bad_size() -> None:
    with pytest.raises(ValueError, match="divisible"):
        UNet(base=4)(torch.randn(1, 3, 30, 30))


def test_dice_loss_bounds() -> None:
    y = torch.zeros(1, 1, 8, 8)
    y[..., :4, :4] = 1
    perfect = torch.where(y > 0, 20.0, -20.0)
    assert soft_dice_loss(perfect, y) < 1e-3
    assert soft_dice_loss(-perfect, y) > 0.95
    assert DiceBCELoss()(perfect, y) < DiceBCELoss()(-perfect, y)


def test_loss_finite_on_empty_batch() -> None:
    y = torch.zeros(2, 1, 8, 8)
    assert torch.isfinite(DiceBCELoss()(torch.randn(2, 1, 8, 8), y))
