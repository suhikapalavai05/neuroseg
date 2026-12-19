"""ONNX Runtime inference: segmentation, flip-TTA, MC-dropout uncertainty and Grad-CAM.

Grad-CAM needs gradients, which ONNX inference graphs cannot express; it runs the exported
``torch.export`` program with autograd when PyTorch is installed (worker image) and is reported
as unavailable otherwise.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from neuroseg_api import DISCLAIMER
from neuroseg_api.imaging import png_data_url, preprocess, to_native, to_u8

log = logging.getLogger(__name__)


class ModelNotFound(KeyError):
    pass


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class LoadedModel:
    name: str
    meta: dict[str, Any]
    det: ort.InferenceSession
    mc: ort.InferenceSession | None
    gradcam_path: Path | None
    _gradcam: Any = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def size(self) -> int:
        return int(self.meta["img_size"])

    @property
    def threshold(self) -> float:
        return float(self.meta["output"]["threshold"])

    def logits(self, x: np.ndarray, stochastic: bool = False) -> np.ndarray:
        sess = self.mc if stochastic and self.mc is not None else self.det
        out = sess.run(None, {"image": x.astype(np.float32)})[0]
        return np.asarray(out)[:, 0]

    def gradcam_module(self) -> Any:
        with self._lock:
            if self._gradcam is None and self.gradcam_path is not None:
                import torch

                self._gradcam = torch.export.load(str(self.gradcam_path)).module()
            return self._gradcam


class Engine:
    def __init__(
        self,
        models_dir: Path,
        threads: int = 2,
        mc_samples: int = 10,
        gradcam_enabled: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.threads = threads
        self.mc_samples = mc_samples
        manifest_path = self.models_dir / "manifest.json"
        self.manifest: dict[str, Any] = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": {}}
        )
        self.gradcam_enabled = gradcam_enabled and torch_available()
        self._models: dict[str, LoadedModel] = {}
        self._lock = threading.Lock()

    # ---- catalogue -------------------------------------------------------------------------
    def available(self) -> list[str]:
        return [
            name
            for name, m in self.manifest["models"].items()
            if (self.models_dir / m["files"]["onnx"]["path"]).exists()
        ]

    def capabilities(self) -> dict[str, Any]:
        """What this process can compute; a Redis worker publishes it for the API."""
        return {"models": self.available(), "gradcam": self.gradcam_enabled}

    def describe(self, gradcam: bool | None = None) -> list[dict[str, Any]]:
        """Model catalogue. ``gradcam`` overrides this process's own Grad-CAM capability with the
        worker's (Redis mode: the ONNX-only API image cannot run Grad-CAM, the worker can)."""
        can_gradcam = self.gradcam_enabled if gradcam is None else gradcam
        out = []
        for name in self.available():
            m = self.manifest["models"][name]
            files = m["files"]
            test = m.get("metrics", {}).get("test", {})
            unc = m.get("uncertainty") or {}
            out.append(
                {
                    "name": name,
                    "architecture": m["architecture"],
                    "recipe": m["recipe"],
                    "params": m["params"],
                    "img_size": m["img_size"],
                    "threshold": m["output"]["threshold"],
                    "size_mb": files["onnx"].get("mb"),
                    "capabilities": {
                        "tta": True,
                        "uncertainty": (self.models_dir / files["onnx_mc"]["path"]).exists(),
                        "gradcam": can_gradcam
                        and (self.models_dir / files["gradcam_program"]["path"]).exists(),
                    },
                    "test_metrics": {
                        k: test[k]
                        for k in ("dice", "iou", "precision", "recall", "dice_tumor_slices")
                        if k in test
                    }
                    | ({"n_patients": test["n_patients"]} if "n_patients" in test else {}),
                    "fp_slice_rate": test.get("fp_slice_rate"),
                    "uncertainty_eval": {
                        k: unc[k]
                        for k in ("pixel_auroc_entropy_vs_error", "dice_mc_mean")
                        if k in unc
                    }
                    or None,
                    "parity": m.get("parity"),
                }
            )
        return out

    def get(self, name: str) -> LoadedModel:
        with self._lock:
            if name in self._models:
                return self._models[name]
            if name not in self.available():
                raise ModelNotFound(name)
            meta = self.manifest["models"][name]
            files = meta["files"]
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]

            def session(rel: str) -> ort.InferenceSession | None:
                p = self.models_dir / rel
                return (
                    ort.InferenceSession(str(p), opts, providers=providers) if p.exists() else None
                )

            det = session(files["onnx"]["path"])
            assert det is not None
            gc = self.models_dir / files["gradcam_program"]["path"]
            model = LoadedModel(
                name=name,
                meta=meta,
                det=det,
                mc=session(files["onnx_mc"]["path"]),
                gradcam_path=gc if (self.gradcam_enabled and gc.exists()) else None,
            )
            self._models[name] = model
            log.info("model loaded", extra={"model": name})
            return model

    def warmup(self, name: str) -> None:
        m = self.get(name)
        m.logits(np.zeros((1, 3, m.size, m.size), np.float32))
        if m.gradcam_path is not None:
            m.gradcam_module()  # loading the exported program takes seconds; do it up front

    # ---- inference -------------------------------------------------------------------------
    def segment(
        self,
        image: np.ndarray,
        model_name: str,
        *,
        tta: bool = False,
        uncertainty: bool = True,
        explain: bool = True,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        m = self.get(model_name)
        thr = m.threshold if threshold is None else float(threshold)
        h, w = image.shape[:2]
        warnings: list[str] = []
        if np.array_equal(image[..., 0], image[..., 1]) and np.array_equal(
            image[..., 1], image[..., 2]
        ):
            warnings.append(
                "Single-channel image: replicated to the 3 channels the model expects "
                "(pre-contrast, FLAIR, post-contrast). This is outside the training data."
            )
        x = preprocess(image, m.size)[None]
        timing: dict[str, float] = {"preprocess": _ms(t0)}

        t = time.perf_counter()
        if tta:
            batch = np.concatenate([x, x[..., ::-1]], axis=0)
            p = _sigmoid(m.logits(np.ascontiguousarray(batch)))
            prob_s = 0.5 * (p[0] + p[1][..., ::-1])
        else:
            prob_s = _sigmoid(m.logits(x))[0]
        timing["inference"] = _ms(t)

        unc_s = None
        mi_s = None
        if uncertainty:
            if m.mc is None:
                warnings.append("Uncertainty unavailable: MC-dropout graph not exported.")
            else:
                t = time.perf_counter()
                samples = _sigmoid(m.logits(np.repeat(x, self.mc_samples, axis=0), True))
                mean = samples.mean(0)
                unc_s = binary_entropy(mean)
                mi_s = unc_s - binary_entropy(samples).mean(0)
                timing["uncertainty"] = _ms(t)

        cam_s = None
        if explain:
            if m.gradcam_path is None:
                warnings.append("Grad-CAM unavailable on this server (needs the PyTorch worker).")
            else:
                t = time.perf_counter()
                cam_s = self._gradcam(m, x, thr)
                timing["explain"] = _ms(t)

        t = time.perf_counter()
        prob = to_native(prob_s, (h, w))
        mask = prob > thr
        stats = _stats(image, prob, mask, None if unc_s is None else to_native(unc_s, (h, w)))
        stats["threshold"] = thr
        if mi_s is not None:
            stats["mean_epistemic_bits"] = float(np.clip(mi_s, 0, None).mean())
        layers = {
            "image": png_data_url(image),
            "probability": png_data_url(to_u8(prob)),
            "mask": png_data_url(mask.astype(np.uint8) * 255),
            "uncertainty": None if unc_s is None else png_data_url(to_u8(to_native(unc_s, (h, w)))),
            "gradcam": None if cam_s is None else png_data_url(to_u8(to_native(cam_s, (h, w)))),
        }
        timing["postprocess"] = _ms(t)
        timing["total"] = _ms(t0)
        return {
            "model": m.name,
            "image": {"width": w, "height": h},
            "layers": layers,
            "stats": stats,
            "timing_ms": timing,
            "warnings": warnings,
            "disclaimer": DISCLAIMER,
        }

    @staticmethod
    def _gradcam(m: LoadedModel, x: np.ndarray, thr: float) -> np.ndarray:
        import torch
        import torch.nn.functional as F  # noqa: N812

        module = m.gradcam_module()
        xt = torch.from_numpy(x)
        with torch.enable_grad():
            logits, acts = module(xt)
            if not acts.requires_grad:
                acts.requires_grad_(True)
            mask = (torch.sigmoid(logits) > thr).float()
            if mask.sum() == 0:
                mask = torch.ones_like(mask)
            (grads,) = torch.autograd.grad((logits * mask).sum(), acts)
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach()
        lo, hi = cam.min(), cam.max()
        return ((cam - lo) / (hi - lo + 1e-8)).numpy()


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def _stats(
    image: np.ndarray, prob: np.ndarray, mask: np.ndarray, unc: np.ndarray | None
) -> dict[str, Any]:
    head = image.max(axis=2) > 10
    head_px = int(head.sum())
    tumor_px = int(mask.sum())
    stats: dict[str, Any] = {
        "tumor_detected": tumor_px > 0,
        "tumor_px": tumor_px,
        "head_px": head_px,
        "tumor_fraction_of_head": (tumor_px / head_px) if head_px else None,
        "max_probability": float(prob.max()),
        "mean_probability_in_mask": float(prob[mask].mean()) if tumor_px else None,
        "bbox": None,
        "centroid": None,
        "components": 0,
        "mean_entropy_in_region": None,
    }
    if tumor_px:
        n, _, cc_stats, cents = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        ys, xs = np.nonzero(mask)
        stats["bbox"] = [int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)]
        stats["centroid"] = [float(xs.mean()), float(ys.mean())]
        stats["components"] = int(n - 1)
        stats["largest_component_px"] = int(cc_stats[1:, cv2.CC_STAT_AREA].max())
    if unc is not None:
        region = mask | (prob > 0.1)
        stats["mean_entropy_in_region"] = float(unc[region].mean()) if region.any() else 0.0
    return stats
