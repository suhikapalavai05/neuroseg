"""Fixtures: tiny ONNX models built with onnx.helper (no PyTorch needed), a manifest, and
an app wired to an in-memory store."""

from __future__ import annotations

import io
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

from neuroseg_api.main import create_app
from neuroseg_api.settings import Settings

SIZE = 64


def _tiny_graph(path: Path, stochastic: bool) -> None:
    """logits = 3 * (FLAIR_normalised - 1): bright FLAIR pixels become 'tumor'."""
    w = np.zeros((1, 3, 1, 1), np.float32)
    w[0, 1] = 3.0
    nodes = [helper.make_node("Conv", ["image", "w", "b"], ["conv"])]
    inits = [
        helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.ravel()),
        helper.make_tensor("b", TensorProto.FLOAT, [1], [-3.0]),
    ]
    if stochastic:
        nodes += [
            helper.make_node("RandomUniformLike", ["conv"], ["noise"], low=-1.0, high=1.0),
            helper.make_node("Add", ["conv", "noise"], ["logits"]),
        ]
    else:
        nodes[0].output[0] = "logits"
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 1, SIZE, SIZE])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _tiny_gradcam(path: Path) -> bool:
    try:
        import torch
    except ImportError:
        return False

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = torch.nn.Conv2d(3, 4, 3, padding=1, stride=2)
            self.head = torch.nn.Conv2d(4, 1, 1)
            with torch.no_grad():  # positive weights → non-degenerate (non-zero) CAM
                self.enc.weight.abs_()
                self.head.weight.fill_(0.5)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = torch.relu(self.enc(x))
            up = torch.nn.functional.interpolate(a, scale_factor=2.0, mode="nearest")
            return self.head(up), a

    torch.manual_seed(0)
    ex = torch.randn(2, 3, SIZE, SIZE)
    prog = torch.export.export(Tiny().eval(), (ex,), dynamic_shapes=({0: torch.export.Dim.AUTO},))
    torch.export.save(prog, str(path))
    return True


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("models")
    _tiny_graph(d / "tiny.onnx", stochastic=False)
    _tiny_graph(d / "tiny_mc.onnx", stochastic=True)
    _tiny_gradcam(d / "tiny_gradcam.pt2")
    entry = {
        "name": "tiny",
        "architecture": "test",
        "recipe": "test",
        "params": 4,
        "img_size": SIZE,
        "output": {"name": "logits", "activation": "sigmoid", "threshold": 0.5},
        "files": {
            "onnx": {"path": "tiny.onnx", "mb": 0.0},
            "onnx_mc": {"path": "tiny_mc.onnx"},
            "gradcam_program": {"path": "tiny_gradcam.pt2"},
        },
        "metrics": {"test": {"dice": {"mean": 0.5, "std": 0.1}, "n_patients": 2}},
        "parity": {"max_abs_prob_diff_onnx_vs_torch": 0.0},
    }
    (d / "manifest.json").write_text(json.dumps({"models": {"tiny": entry}}))
    return d


@pytest.fixture
def settings(models_dir: Path) -> Settings:
    return Settings(
        models_dir=models_dir,
        default_model="tiny",
        log_json=True,
        rate_limit_segment=1000,
        rate_limit_default=1000,
        mc_samples=4,
        warmup=False,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


def lesion_image(size: int = 96, mode: str = "RGB") -> np.ndarray:
    """Dark head with a bright FLAIR blob in the centre."""
    img = np.full((size, size, 3), 40, np.uint8)
    yy, xx = np.mgrid[:size, :size]
    blob = (yy - size // 2) ** 2 + (xx - size // 2) ** 2 < (size // 6) ** 2
    img[blob] = (90, 250, 90)
    return img


def encode(img: np.ndarray, fmt: str = "PNG", **kw: Any) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format=fmt, **kw)
    return buf.getvalue()


def wait_done(client: TestClient, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")
