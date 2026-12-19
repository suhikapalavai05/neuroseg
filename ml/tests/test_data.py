from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroseg.config import AugConfig, load_config
from neuroseg.data.dataset import LGGSliceDataset, drop_empty_slices, subsample_patients
from neuroseg.data.lgg import build_index, find_lgg_root, patient_id_from_case, read_image
from neuroseg.data.transforms import build_eval_transforms, build_train_transforms, preprocess
from neuroseg.paths import REPO_ROOT


def test_patient_id_groups_studies_of_same_patient() -> None:
    assert patient_id_from_case("TCGA_CS_4941_19960909") == "TCGA_CS_4941"
    assert patient_id_from_case("SYNTH_003") == "SYNTH_003"


def test_index_schema_and_counts(synth_index: pd.DataFrame) -> None:
    df = synth_index
    assert len(df) == 8 * 10
    assert df["patient_id"].nunique() == 8
    assert df["rel_pos"].between(0, 1).all()
    assert (df["has_tumor"] == (df["tumor_px"] > 0)).all()
    assert df.groupby("case_id")["slice_idx"].apply(lambda s: s.is_monotonic_increasing).all()


def test_index_cache_roundtrip(synth_root: Path) -> None:
    a = build_index(synth_root, cache=True)
    b = build_index(synth_root, cache=True)  # second call reads index.csv
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False
    )
    (synth_root / "index.csv").unlink()


def test_find_root_accepts_parent_dir(synth_root: Path) -> None:
    assert find_lgg_root(synth_root.parent) == synth_root


def test_read_image_is_rgb_uint8(synth_index: pd.DataFrame) -> None:
    img = read_image(synth_index["image_path"].iloc[0])
    assert img.dtype == np.uint8 and img.shape == (64, 64, 3)


@pytest.mark.parametrize("train", [True, False])
def test_dataset_item_shapes_and_binary_mask(synth_index: pd.DataFrame, train: bool) -> None:
    tf = (
        build_train_transforms(48, AugConfig(elastic_p=1.0, affine_p=1.0))
        if train
        else build_eval_transforms(48)
    )
    ds = LGGSliceDataset(synth_index, tf)
    for i in range(0, len(ds), 7):
        item = ds[i]
        assert item["image"].shape == (3, 48, 48)
        assert item["mask"].shape == (1, 48, 48)
        assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}


def test_preprocess_contract_is_pinned() -> None:
    """The backend re-implements this; if these numbers change, update both sides."""
    img = np.full((2, 2, 3), 128, np.uint8)
    out = preprocess(img)
    assert out.shape == (3, 2, 2) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 0, 0], [0.0741, 0.2052, 0.4265], atol=1e-3)


def test_subsample_keeps_whole_patients(synth_index: pd.DataFrame) -> None:
    sub = subsample_patients(synth_index, 3, seed=0)
    assert sub["patient_id"].nunique() == 3
    for pid, g in sub.groupby("patient_id"):
        assert len(g) == (synth_index["patient_id"] == pid).sum()


def test_drop_empty_slices_only_drops_empty(synth_index: pd.DataFrame) -> None:
    out = drop_empty_slices(synth_index, keep_frac=0.0, seed=0)
    assert out["has_tumor"].all()
    assert out["has_tumor"].sum() == synth_index["has_tumor"].sum()


@pytest.mark.parametrize("name", ["unet_scratch", "unet_resnet34", "smoke_synthetic"])
def test_shipped_configs_load(name: str) -> None:
    cfg = load_config(REPO_ROOT / "ml" / "configs" / f"{name}.yaml")
    assert cfg.name == name


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("train:\n  epoch: 3\n")
    with pytest.raises(ValueError, match="epoch"):
        load_config(p)


def test_config_overrides(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("name: x\n")
    cfg = load_config(p, {"train.epochs": 3, "data.aug.hflip_p": 0.0})
    assert cfg.train.epochs == 3 and cfg.data.aug.hflip_p == 0.0
