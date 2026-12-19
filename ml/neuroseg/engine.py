"""Training / validation loops."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from neuroseg.metrics import add_slice_scores, confusion


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextlib.contextmanager
def autocast(device: torch.device, enabled: bool) -> Iterator[None]:
    """Mixed precision on CUDA (fp16). On CPU it's a no-op: CPU autocast is slower than fp32
    for these convs on most hardware, so ``amp: true`` in a config is honoured only on GPU."""
    if enabled and device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            yield
    else:
        yield


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: bool,
    max_steps: int | None = None,
) -> float:
    model.train()
    total, n = 0.0, 0
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, amp):
            logits = model(x)
        loss = loss_fn(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        total += float(loss.detach()) * len(x)
        n += len(x)
    return total / max(n, 1)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    amp: bool = False,
) -> tuple[pd.DataFrame, float]:
    """Per-slice confusion counts at the loader's resolution (used for model selection)."""
    model.eval()
    rows, total, n = [], 0.0, 0
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        with autocast(device, amp):
            logits = model(x)
        total += float(loss_fn(logits, y)) * len(x)
        n += len(x)
        pred = (torch.sigmoid(logits.float()) > threshold).cpu().numpy()[:, 0]
        gt = y.cpu().numpy()[:, 0] > 0.5
        for i in range(len(x)):
            rows.append(
                {
                    "patient_id": batch["patient_id"][i],
                    "slice_idx": int(batch["slice_idx"][i]),
                    **confusion(pred[i], gt[i]),
                }
            )
    return add_slice_scores(pd.DataFrame(rows)), total / max(n, 1)


def seeded_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)  # noqa: NPY002 - albumentations uses the global RNG
