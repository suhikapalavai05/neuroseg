"""Checkpoint save/load. A checkpoint carries its full config, so it is self-describing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from neuroseg.config import Config, config_from_dict
from neuroseg.models import build_model


def save_checkpoint(path: Path, model: nn.Module, cfg: Config, **extra: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), **extra}, path)


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[nn.Module, Config, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = config_from_dict(ckpt["config"])
    model = build_model(cfg.model, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k not in ("model", "config")}
    return model, cfg, meta
