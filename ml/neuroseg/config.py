"""Typed, YAML-driven experiment configuration.

Every experiment is fully described by one YAML file under ``ml/configs``. Unknown keys raise
an error so typos never silently fall back to defaults.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml

ModelName = Literal["unet_scratch", "unet_resnet34"]


@dataclass
class AugConfig:
    hflip_p: float = 0.5
    rotate_limit: float = 15.0
    scale_limit: float = 0.1
    affine_p: float = 0.5
    elastic_p: float = 0.2
    brightness_contrast_p: float = 0.5


@dataclass
class DataConfig:
    root: str = "raw/lgg"  # relative to $NEUROSEG_DATA_DIR (default <repo>/data)
    split_file: str = "ml/splits/lgg_split.json"
    img_size: int = 256
    num_workers: int = 0
    # Decode every slice once into RAM (resized to img_size). Big CPU speed-up, same samples.
    cache_in_memory: bool = True
    # Subset controls (used when full training isn't feasible on the available hardware).
    max_train_patients: int | None = None
    max_eval_patients: int | None = None
    # Fraction of tumor-free slices kept in the *training* set (1.0 = keep all).
    empty_slice_keep: float = 1.0
    aug: AugConfig = field(default_factory=AugConfig)


@dataclass
class ModelConfig:
    name: ModelName = "unet_scratch"
    in_channels: int = 3
    base_channels: int = 32  # scratch U-Net only
    encoder_weights: str | None = "imagenet"  # pretrained U-Net only
    dropout: float = 0.2  # decoder dropout, enables MC-dropout at inference


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    amp: bool = True
    dice_weight: float = 1.0
    bce_weight: float = 1.0
    early_stop_patience: int = 8
    max_steps_per_epoch: int | None = None
    threshold: float = 0.5
    num_threads: int | None = None  # torch CPU threads (None = torch default)


@dataclass
class Config:
    name: str = "experiment"
    # Free-text label of the training budget, carried into every report ("full", "cpu-budget").
    recipe: str = "full"
    seed: int = 42
    output_dir: str = "ml/runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T = TypeVar("T")


def _build(cls: type[T], raw: dict[str, Any] | None, where: str) -> T:
    raw = raw or {}
    known = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"Unknown config keys in '{where}': {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        default = getattr(cls(), name)
        if is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), value, f"{where}.{name}")
        else:
            kwargs[name] = value
    return cls(**kwargs)


def config_from_dict(raw: dict[str, Any]) -> Config:
    return _build(Config, raw, "root")


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config. ``overrides`` uses dotted keys, e.g. ``{"train.epochs": 2}``."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return _build(Config, raw, "root")
