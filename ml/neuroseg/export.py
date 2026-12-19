"""Export trained models for serving, and verify them against PyTorch.

    python -m neuroseg.export --runs unet_scratch unet_resnet34

Per model, written to ``models/``:

* ``<name>.onnx`` — deterministic segmentation (input ``image`` (B,3,S,S) float32,
  ImageNet-normalised; output ``logits`` (B,1,S,S)). Dynamic batch.
* ``<name>_mc.onnx`` — same weights with MC-dropout *always on* (``RandomUniformLike`` masks,
  re-sampled by ONNX Runtime on every run) for uncertainty maps.
* ``<name>_gradcam.pt2`` — ``torch.export`` program returning ``(logits, encoder_activations)``.
  Gradients cannot be expressed in an ONNX inference graph (and TorchScript tracing no longer
  exists in recent PyTorch), so Grad-CAM loads this program with ``torch.export.load`` and runs
  ``torch.autograd`` on it — no segmentation_models_pytorch or training deps needed.
* ``manifest.json`` — preprocessing contract, file hashes, parity checks and test metrics.

The model files are not committed (the ResNet34 graph is ~98 MB); re-create them with this
command after training, or download them from the project's release assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neuroseg.checkpoint import load_checkpoint
from neuroseg.data.lgg import build_index, read_image
from neuroseg.data.split import apply_split, load_split
from neuroseg.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from neuroseg.explain import GradCAMModule, cam_from, grad_cam
from neuroseg.inference import prepare
from neuroseg.paths import REPO_ROOT, REPORTS_DIR, RUNS_DIR, resolve, resolve_data
from neuroseg.uncertainty import set_mc_dropout

MODELS_DIR = REPO_ROOT / "models"
OPSET = 17
DISCLAIMER = "Educational project. Not a medical device. Not for clinical decisions."


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _onnx_export(model: torch.nn.Module, example: torch.Tensor, path: Path) -> None:
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,
    )


def _sample_inputs(cfg: Any, n: int = 8) -> torch.Tensor:
    """Real test slices when the dataset is available, otherwise seeded noise."""
    try:
        df = build_index(resolve_data(cfg.data.root))
        sdf = apply_split(df, load_split(resolve(cfg.data.split_file)))["test"]
        pos = sdf[sdf.has_tumor].sample(min(n, int(sdf.has_tumor.sum())), random_state=0)
        arr = np.stack([prepare(read_image(p), cfg.data.img_size) for p in pos.image_path])
        return torch.from_numpy(arr)
    except FileNotFoundError:
        g = torch.Generator().manual_seed(0)
        return torch.randn(n, 3, cfg.data.img_size, cfg.data.img_size, generator=g)


def export_run(name: str, out_dir: Path = MODELS_DIR, runs_dir: Path = RUNS_DIR) -> dict[str, Any]:
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg, meta = load_checkpoint(runs_dir / name / "best.pt", "cpu")
    size = cfg.data.img_size
    x = _sample_inputs(cfg)
    with torch.no_grad():
        ref = torch.sigmoid(model(x)).numpy()

    # 1) deterministic graph
    det_path = out_dir / f"{name}.onnx"
    _onnx_export(model, x[:2], det_path)
    sess = ort.InferenceSession(str(det_path), providers=["CPUExecutionProvider"])
    onnx_prob = 1 / (1 + np.exp(-sess.run(None, {"image": x.numpy()})[0]))
    det_diff = float(np.abs(onnx_prob - ref).max())
    mask_agree = float(((onnx_prob > 0.5) == (ref > 0.5)).mean())

    # 2) MC-dropout graph (stochastic)
    mc_path = out_dir / f"{name}_mc.onnx"
    n_layers = set_mc_dropout(model, True)
    _onnx_export(model, x[:2], mc_path)
    set_mc_dropout(model, False)
    mc_sess = ort.InferenceSession(str(mc_path), providers=["CPUExecutionProvider"])
    a = mc_sess.run(None, {"image": x[:2].numpy()})[0]
    b = mc_sess.run(None, {"image": x[:2].numpy()})[0]
    mc_stochastic = not np.allclose(a, b)

    # 3) Grad-CAM exported program; check it reproduces eager Grad-CAM
    gc_path = out_dir / f"{name}_gradcam.pt2"
    wrapper = GradCAMModule(model).eval()
    # Example batch of 2 (a batch of 1 would be specialised as a constant).
    program = torch.export.export(wrapper, (x[:2],), dynamic_shapes=({0: torch.export.Dim.AUTO},))
    wrapper.remove()
    torch.export.save(program, str(gc_path))
    loaded = torch.export.load(str(gc_path)).module()
    with torch.enable_grad():
        logits, acts = loaded(x[:3])  # different batch size than the export example
        cam_ts = cam_from(logits, acts, (size, size))
    cam_eager = grad_cam(model, x[:3])
    cam_diff = float((cam_ts - cam_eager).abs().max())

    metrics: dict[str, Any] = {}
    for tag in ("test", "test_tta"):
        p = REPORTS_DIR / name / f"metrics_{tag}.json"
        if p.exists():
            metrics[tag] = json.loads(p.read_text())["metrics"]
    unc = REPORTS_DIR / name / "uncertainty_test.json"
    entry = {
        "name": name,
        "architecture": cfg.model.name,
        "recipe": cfg.recipe,
        "checkpoint_epoch": meta.get("epoch"),
        "params": sum(p.numel() for p in model.parameters()),
        "input": {
            "name": "image",
            "shape": ["batch", 3, size, size],
            "dtype": "float32",
            "channels": ["pre-contrast", "FLAIR", "post-contrast"],
            "resize": "cv2.INTER_AREA to img_size",
            "normalize": {
                "scale": 1 / 255,
                "mean": IMAGENET_MEAN.tolist(),
                "std": IMAGENET_STD.tolist(),
            },  # fmt: skip
        },
        "output": {"name": "logits", "activation": "sigmoid", "threshold": cfg.train.threshold},
        "img_size": size,
        "files": {
            "onnx": {
                "path": det_path.name,
                "sha256": sha256(det_path),
                "mb": round(det_path.stat().st_size / 2**20, 1),
            },  # fmt: skip
            "onnx_mc": {
                "path": mc_path.name,
                "sha256": sha256(mc_path),
                "dropout_layers": n_layers,
                "dropout_p": cfg.model.dropout,
            },  # fmt: skip
            "gradcam_program": {
                "path": gc_path.name,
                "sha256": sha256(gc_path),
                "format": "torch.export (.pt2)",
            },  # fmt: skip
        },
        "parity": {
            "n_inputs": len(x),
            "max_abs_prob_diff_onnx_vs_torch": det_diff,
            "mask_agreement_onnx_vs_torch": mask_agree,
            "mc_graph_is_stochastic": mc_stochastic,
            "max_abs_cam_diff_exported_vs_eager": cam_diff,
        },
        "metrics": metrics,
        "uncertainty": json.loads(unc.read_text()) if unc.exists() else None,
    }
    return entry


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["unet_scratch", "unet_resnet34"])
    ap.add_argument("--out", type=Path, default=MODELS_DIR)
    args = ap.parse_args(argv)
    torch.manual_seed(0)
    entries = [export_run(n, resolve(args.out)) for n in args.runs]
    manifest = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "opset": OPSET,
        "torch": torch.__version__,
        "disclaimer": DISCLAIMER,
        "models": {e["name"]: e for e in entries},
    }
    path = resolve(args.out) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    for e in entries:
        print(e["name"], json.dumps(e["parity"]), e["files"]["onnx"]["mb"], "MB")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
