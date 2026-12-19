from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from neuroseg_api.engine import Engine, ModelNotFound, binary_entropy, torch_available
from tests.conftest import lesion_image


def _decode(url: str) -> np.ndarray:
    raw = base64.b64decode(url.split(",", 1)[1])
    out = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    assert out is not None
    return np.asarray(out)


@pytest.fixture
def engine(models_dir: Path) -> Engine:
    return Engine(models_dir, threads=1, mc_samples=4)


def test_catalogue(engine: Engine) -> None:
    assert engine.available() == ["tiny"]
    (info,) = engine.describe()
    assert info["capabilities"]["uncertainty"] is True
    assert info["capabilities"]["gradcam"] is torch_available()
    with pytest.raises(ModelNotFound):
        engine.get("nope")


def test_segment_finds_bright_blob(engine: Engine) -> None:
    img = lesion_image(96)
    res = engine.segment(img, "tiny", uncertainty=True, explain=False)
    mask = _decode(res["layers"]["mask"]) > 127
    truth = img[..., 1] > 200
    assert mask.shape == (96, 96)
    inter = (mask & truth).sum()
    assert 2 * inter / (mask.sum() + truth.sum()) > 0.9
    s = res["stats"]
    assert s["tumor_detected"] and s["components"] == 1
    x, y, w, h = s["bbox"]
    assert abs(x + w / 2 - 48) < 3 and abs(y + h / 2 - 48) < 3
    assert res["layers"]["uncertainty"] is not None
    assert res["layers"]["gradcam"] is None
    assert "Not a medical device" in res["disclaimer"]


def test_empty_image_gives_empty_mask(engine: Engine) -> None:
    res = engine.segment(np.full((80, 80, 3), 30, np.uint8), "tiny", uncertainty=False)
    assert res["stats"]["tumor_px"] == 0 and res["stats"]["bbox"] is None


def test_tta_is_flip_symmetric_on_symmetric_input(engine: Engine) -> None:
    img = lesion_image(96)
    a = engine.segment(img, "tiny", tta=False, uncertainty=False, explain=False)
    b = engine.segment(img, "tiny", tta=True, uncertainty=False, explain=False)
    assert a["stats"]["tumor_px"] == b["stats"]["tumor_px"]


def test_grayscale_warning(engine: Engine) -> None:
    g = np.repeat(lesion_image(96)[..., 1:2], 3, axis=2)
    res = engine.segment(g, "tiny", uncertainty=False, explain=False)
    assert any("Single-channel" in w for w in res["warnings"])


@pytest.mark.skipif(not torch_available(), reason="needs torch")
def test_gradcam_layer(engine: Engine) -> None:
    res = engine.segment(lesion_image(96), "tiny", uncertainty=False, explain=True)
    cam = _decode(res["layers"]["gradcam"])
    assert cam.shape == (96, 96) and cam.max() == 255


def test_binary_entropy_bounds() -> None:
    e = binary_entropy(np.array([0.0, 0.5, 1.0]))
    assert e[1] == pytest.approx(1.0) and e[0] < 1e-4 and e[2] < 1e-4
