"""End-to-end: train (tiny) -> evaluate -> error analysis -> compare, on synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from neuroseg.compare import compare
from neuroseg.config import load_config
from neuroseg.data.split import make_patient_split, save_split
from neuroseg.evaluate import evaluate_run
from neuroseg.paths import REPO_ROOT
from neuroseg.train import train


@pytest.fixture(scope="module")
def split_file(synth_root: Path, synth_index: pd.DataFrame, tmp_path_factory) -> Path:  # type: ignore[no-untyped-def]
    path = tmp_path_factory.mktemp("split") / "split.json"
    save_split(make_patient_split(synth_index, 0.25, 0.25, seed=0), synth_index, path)
    return path


def test_end_to_end(synth_root: Path, split_file: Path, tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    for model in ["unet_scratch", "unet_resnet34"]:
        cfg = load_config(
            REPO_ROOT / "ml/configs/smoke_synthetic.yaml",
            {
                "name": model,
                "output_dir": str(tmp_path / "runs"),
                "data.root": str(synth_root),
                "data.split_file": str(split_file),
                "data.img_size": 32,
                "model.name": model,
                "model.encoder_weights": None,
                "train.epochs": 1,
                "train.max_steps_per_epoch": 2,
            },
        )
        summary = train(cfg, log=False)
        assert summary["epochs_run"] == 1
        run_dir = tmp_path / "runs" / model
        assert (run_dir / "best.pt").exists()
        rec = evaluate_run(run_dir, "test", reports_dir=reports)
        m = rec["metrics"]
        assert 0.0 <= m["dice"]["mean"] <= 1.0
        assert (reports / model / "worst20.png").exists()
        ea = json.loads((reports / model / "error_analysis.json").read_text())
        assert ea["worst"]["k"] <= 20
        per_slice = pd.read_csv(reports / model / "per_slice_test.csv")
        assert "image_path" not in per_slice.columns  # no local paths in shipped reports
    result = compare("unet_scratch", "unet_resnet34", reports)
    assert set(result["paired_b_minus_a"]) == {"dice", "iou", "dice_tumor_slices"}
    assert (reports / "results.md").read_text(encoding="utf-8").startswith("| Metric")


def test_export_parity(tmp_path: Path, synth_root: Path, split_file: Path) -> None:
    """Train a tiny model, export it, and check ONNX/MC/Grad-CAM parity."""
    from neuroseg.export import export_run

    cfg = load_config(
        REPO_ROOT / "ml/configs/smoke_synthetic.yaml",
        {
            "name": "tiny",
            "output_dir": str(tmp_path / "runs"),
            "data.root": str(synth_root),
            "data.split_file": str(split_file),
            "data.img_size": 32,
            "train.epochs": 1,
            "train.max_steps_per_epoch": 1,
        },
    )
    train(cfg, log=False)
    entry = export_run("tiny", tmp_path / "models", tmp_path / "runs")
    par = entry["parity"]
    assert par["max_abs_prob_diff_onnx_vs_torch"] < 1e-4
    assert par["mask_agreement_onnx_vs_torch"] > 0.999
    assert par["mc_graph_is_stochastic"]
    assert par["max_abs_cam_diff_exported_vs_eager"] < 1e-4
    for f in ("tiny.onnx", "tiny_mc.onnx", "tiny_gradcam.pt2"):
        assert (tmp_path / "models" / f).exists()
