from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroseg.config import ModelConfig
from neuroseg.explain import GradCAMModule, cam_from, grad_cam
from neuroseg.models import build_model
from neuroseg.models.unet import UNet
from neuroseg.uncertainty import (
    MCDropout2d,
    auroc,
    binary_entropy,
    expected_calibration_error,
    mc_dropout_predict,
    set_mc_dropout,
    summarize_samples,
    tta_predict,
)


def test_set_mc_dropout_swaps_and_restores() -> None:
    model = UNet(base=4, dropout=0.3).eval()
    n = set_mc_dropout(model, True)
    assert n == 4 and all(m.always_on for m in model.modules() if isinstance(m, MCDropout2d))
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        assert not torch.allclose(model(x), model(x))
        set_mc_dropout(model, False)
        assert torch.allclose(model(x), model(x))


def test_mc_dropout_keeps_batchnorm_in_eval() -> None:
    model = UNet(base=4, dropout=0.3).eval()
    before = [
        b.running_mean.clone() for b in model.modules() if isinstance(b, torch.nn.BatchNorm2d)
    ]
    mc_dropout_predict(model, torch.randn(2, 3, 32, 32), n_samples=3)
    after = [b.running_mean for b in model.modules() if isinstance(b, torch.nn.BatchNorm2d)]
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert not model.training


def test_mc_result_shapes_and_ranges() -> None:
    res = mc_dropout_predict(UNet(base=4, dropout=0.3), torch.randn(2, 3, 32, 32), 4)
    for arr in (res.mean, res.std, res.entropy, res.mutual_info):
        assert arr.shape == (2, 32, 32)
    assert (res.entropy >= 0).all() and (res.entropy <= 1 + 1e-6).all()
    assert (res.mutual_info <= res.entropy + 1e-6).all()


def test_summarize_samples_zero_spread_has_zero_mutual_info() -> None:
    s = np.full((5, 1, 2, 2), 0.3)
    res = summarize_samples(s)
    assert np.allclose(res.std, 0) and np.allclose(res.mutual_info, 0, atol=1e-6)
    assert np.allclose(res.entropy, binary_entropy(np.array(0.3)))


def test_tta_is_flip_equivariant() -> None:
    torch.manual_seed(0)
    model = UNet(base=4).eval()
    x = torch.randn(1, 3, 32, 32)
    a = tta_predict(model, x)
    b = torch.flip(tta_predict(model, torch.flip(x, dims=[-1])), dims=[-1])
    assert torch.allclose(a, b, atol=1e-6)


def test_auroc_matches_known_values() -> None:
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
    assert auroc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1])) == 0.5


def test_ece_perfectly_calibrated_is_zero() -> None:
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(probs, np.array([0, 0, 1, 1])) == pytest.approx(0.0)
    assert expected_calibration_error(probs, np.array([1, 1, 0, 0])) == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["unet_scratch", "unet_resnet34"])
def test_grad_cam_shape_range_and_no_leaked_hooks(name: str) -> None:
    model = build_model(ModelConfig(name=name, base_channels=8), pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    cam = grad_cam(model, x)
    assert cam.shape == (2, 64, 64)
    assert float(cam.min()) >= 0 and float(cam.max()) <= 1 + 1e-6
    grad_cam(model, x)
    from neuroseg.models import gradcam_target_layer

    assert len(gradcam_target_layer(model)._forward_hooks) == 0


def test_exported_gradcam_program_matches_eager(tmp_path) -> None:  # type: ignore[no-untyped-def]
    model = build_model(ModelConfig(name="unet_scratch", base_channels=4), pretrained=False).eval()
    x = torch.randn(2, 3, 32, 32)
    wrapper = GradCAMModule(model).eval()
    prog = torch.export.export(wrapper, (x,), dynamic_shapes=({0: torch.export.Dim.AUTO},))
    wrapper.remove()
    torch.export.save(prog, str(tmp_path / "gc.pt2"))
    loaded = torch.export.load(str(tmp_path / "gc.pt2")).module()
    x3 = torch.randn(3, 3, 32, 32)
    with torch.enable_grad():
        logits, acts = loaded(x3)
        cam = cam_from(logits, acts, (32, 32))
    assert torch.allclose(cam, grad_cam(model, x3), atol=1e-5)
