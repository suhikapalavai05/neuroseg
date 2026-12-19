"""Train a model from a YAML config.

    python -m neuroseg.train --config ml/configs/unet_scratch.yaml
    python -m neuroseg.train --config ml/configs/unet_scratch.yaml \\
        --set train.epochs=5 data.img_size=128

Outputs (``ml/runs/<name>/``): ``best.pt``, ``last.pt``, ``config.yaml``, ``history.csv``,
``train_summary.json``. Model selection uses mean per-patient Dice on the validation split;
the test split is never touched here.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from neuroseg.checkpoint import save_checkpoint
from neuroseg.config import Config, load_config
from neuroseg.data.dataset import LGGSliceDataset, drop_empty_slices, subsample_patients
from neuroseg.data.lgg import build_index
from neuroseg.data.split import apply_split, load_split
from neuroseg.data.transforms import build_eval_transforms, build_train_transforms
from neuroseg.engine import (
    evaluate_loader,
    get_device,
    seeded_generator,
    train_one_epoch,
    worker_init_fn,
)
from neuroseg.losses import DiceBCELoss
from neuroseg.metrics import per_patient
from neuroseg.models import build_model, count_parameters
from neuroseg.paths import resolve, resolve_data
from neuroseg.seed import seed_everything


def parse_overrides(items: list[str]) -> dict[str, Any]:
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def train(cfg: Config, log: bool = True) -> dict[str, Any]:
    seed_everything(cfg.seed)
    if cfg.train.num_threads:
        torch.set_num_threads(cfg.train.num_threads)
    device = get_device()
    run_dir = resolve(cfg.output_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    df = build_index(resolve_data(cfg.data.root))
    parts = apply_split(df, load_split(resolve(cfg.data.split_file)))
    train_df = subsample_patients(parts["train"], cfg.data.max_train_patients, cfg.seed)
    train_df = drop_empty_slices(train_df, cfg.data.empty_slice_keep, cfg.seed)
    val_df = subsample_patients(parts["val"], cfg.data.max_eval_patients, cfg.seed)

    size = cfg.data.img_size
    cache = size if cfg.data.cache_in_memory else None
    t0 = time.time()
    ds_train = LGGSliceDataset(train_df, build_train_transforms(size, cfg.data.aug), cache)
    ds_val = LGGSliceDataset(val_df, build_eval_transforms(size), cache)
    if log:
        print(
            f"[train] {cfg.name} on {device} | train {train_df.patient_id.nunique()} pts / "
            f"{len(train_df)} slices | val {val_df.patient_id.nunique()} pts / {len(val_df)} "
            f"slices | data load {time.time() - t0:.1f}s"
        )

    nw = cfg.data.num_workers
    train_loader = DataLoader(
        ds_train,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        worker_init_fn=worker_init_fn,
        generator=seeded_generator(cfg.seed),
        persistent_workers=nw > 0,
    )
    val_loader = DataLoader(ds_val, batch_size=cfg.train.batch_size * 2, num_workers=nw)

    model = build_model(cfg.model).to(device)
    loss_fn = DiceBCELoss(cfg.train.dice_weight, cfg.train.bce_weight)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    steps = len(train_loader)
    if cfg.train.max_steps_per_epoch is not None:
        steps = min(steps, cfg.train.max_steps_per_epoch)
    total_steps = steps * cfg.train.epochs
    # One-cycle (warm-up + cosine decay). Degenerate for tiny smoke runs -> constant LR there.
    sched = (
        torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=cfg.train.lr, total_steps=total_steps, pct_start=max(0.1, 3 / total_steps)
        )
        if total_steps >= 10
        else None
    )
    amp = cfg.train.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    history: list[dict[str, Any]] = []
    best, best_epoch, bad_epochs = -1.0, -1, 0
    t_train = time.time()
    for epoch in range(1, cfg.train.epochs + 1):
        t_ep = time.time()
        train_loss = train_one_epoch(
            model, train_loader, loss_fn, opt, sched, scaler, device, amp,
            cfg.train.max_steps_per_epoch,
        )  # fmt: skip
        slices, val_loss = evaluate_loader(
            model, val_loader, loss_fn, device, cfg.train.threshold, amp
        )
        pts = per_patient(slices)
        val_dice = float(pts.dice.mean())
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice_patient": val_dice,
            "val_dice_tumor_slices": float(pts.dice_tumor_slices.mean()),
            "lr": opt.param_groups[0]["lr"],
            "seconds": time.time() - t_ep,
        }
        history.append(rec)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        improved = val_dice > best
        if improved:
            best, best_epoch, bad_epochs = val_dice, epoch, 0
            save_checkpoint(run_dir / "best.pt", model, cfg, epoch=epoch, val_dice=val_dice)
        else:
            bad_epochs += 1
        save_checkpoint(run_dir / "last.pt", model, cfg, epoch=epoch, val_dice=val_dice)
        if log:
            print(
                f"[train] ep {epoch:3d} loss {train_loss:.4f} val_loss {val_loss:.4f} "
                f"val_dice {val_dice:.4f}{' *' if improved else ''} ({rec['seconds']:.0f}s)",
                flush=True,
            )
        if bad_epochs >= cfg.train.early_stop_patience:
            if log:
                print(f"[train] early stop: no improvement for {bad_epochs} epochs")
            break

    summary = {
        "name": cfg.name,
        "recipe": cfg.recipe,
        "model": cfg.model.name,
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_dice_patient": best,
        "epochs_run": len(history),
        "train_minutes": round((time.time() - t_train) / 60, 2),
        "train_patients": int(train_df.patient_id.nunique()),
        "train_slices": len(train_df),
        "val_patients": int(val_df.patient_id.nunique()),
        "img_size": size,
        "device": str(device),
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "amp_used": amp,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.epochs=5")
    args = ap.parse_args(argv)
    cfg = load_config(resolve(args.config), parse_overrides(args.set))
    summary = train(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
