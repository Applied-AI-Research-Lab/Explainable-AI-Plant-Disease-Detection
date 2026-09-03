#!/usr/bin/env python3
"""
Distributed training script for EfficientNet-B3 and ConvNeXt-Tiny on the
Cornell plant disease dataset (3-class: EB / LB / SE).

Supports PyTorch DistributedDataParallel (DDP) across multiple GPUs via torchrun.

Usage — 4x H100:
    torchrun --nproc_per_node=4 --master_port=29500 train.py --model efficientnet_b3
    torchrun --nproc_per_node=4 --master_port=29501 train.py --model convnext_tiny

Single GPU:
    python train.py --model efficientnet_b3
    python train.py --model convnext_tiny
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torchvision.models as models
from sklearn.metrics import f1_score
from tqdm import tqdm

from config import (
    CKPT_DIR, EFFICIENTNET_CFG, CONVNEXT_CFG,
)
from dataset import build_datasets, compute_class_weights
from losses import FocalLoss


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train vision models on Cornell dataset")
    p.add_argument(
        "--model", required=True,
        choices=["efficientnet_b3", "convnext_tiny"],
        help="Architecture to train",
    )
    p.add_argument("--epochs",      type=int,   default=None,
                   help="Override epoch count from config")
    p.add_argument("--batch_size",  type=int,   default=None,
                   help="Override total batch size (divided across GPUs)")
    p.add_argument("--resume",      type=str,   default=None,
                   help="Path to a checkpoint to resume from")
    return p.parse_args()


# ── DDP helpers ───────────────────────────────────────────────────────────────

def setup_ddp():
    """
    Initialise distributed training.

    Supports two modes:
      1. DDP via torchrun (LOCAL_RANK env var is set) → multi-GPU
      2. Single-GPU fallback (no torchrun)             → no DDP, plain training
    """
    is_ddp = "LOCAL_RANK" in os.environ

    if not is_ddp:
        # Single-GPU mode (python train.py ... without torchrun)
        if not torch.cuda.is_available():
            print("[ERROR] No GPUs available. Check CUDA installation.")
            sys.exit(1)
        local_rank = 0
        torch.cuda.set_device(0)
        return 0, local_rank, False

    # DDP mode (torchrun)
    local_rank = int(os.environ["LOCAL_RANK"])

    # Force CUDA init before NCCL
    if not torch.cuda.is_available():
        print(f"[ERROR] Rank {local_rank}: torch.cuda.is_available() == False inside torchrun.")
        print(f"        CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>')}")
        print(f"        torch.version.cuda   = {torch.version.cuda}")
        print(f"        torch.__version__    = {torch.__version__}")
        sys.exit(1)

    visible = torch.cuda.device_count()
    if local_rank >= visible:
        print(f"[ERROR] local_rank={local_rank} but only {visible} GPU(s) visible.")
        sys.exit(1)

    torch.cuda.set_device(local_rank)

    # Try NCCL first; fall back to gloo if NCCL fails
    try:
        dist.init_process_group(backend="nccl")
    except (ValueError, RuntimeError) as exc:
        print(f"[WARN] NCCL init failed ({exc}); falling back to gloo backend.")
        dist.init_process_group(backend="gloo")

    return dist.get_rank(), local_rank, True


def cleanup_ddp(is_ddp: bool):
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


# ── Model construction ────────────────────────────────────────────────────────

def build_model(model_name: str, num_classes: int, cfg: dict) -> nn.Module:
    """
    Build the model with an ImageNet-pretrained backbone and a custom head.

    EfficientNet-B3:
      - Freeze features[0..5] (early feature blocks).
      - Unfreeze features[6], [7], [8], avgpool, classifier (top ~30%).

    ConvNeXt-Tiny:
      - Full fine-tune (all layers unfrozen).
      - Light dropout (0.1) before the head; stochastic depth is built-in.
    """
    if model_name == "efficientnet_b3":
        model = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1
        )
        # Freeze all first
        for p in model.parameters():
            p.requires_grad = False

        # Unfreeze top stages + classifier
        unfreeze_from = cfg.get("unfreeze_from_stage", 6)
        for stage_idx in range(unfreeze_from, len(model.features)):
            for p in model.features[stage_idx].parameters():
                p.requires_grad = True
        for p in model.avgpool.parameters():
            p.requires_grad = True

        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes),
        )

    elif model_name == "convnext_tiny":
        model = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        )
        # Full fine-tune
        for p in model.parameters():
            p.requires_grad = True

        in_features  = model.classifier[2].in_features
        dropout_head = cfg.get("dropout_head", 0.1)
        model.classifier = nn.Sequential(
            model.classifier[0],   # LayerNorm
            model.classifier[1],   # Flatten
            nn.Dropout(p=dropout_head),
            nn.Linear(in_features, num_classes),
        )

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model


# ── Optimiser + scheduler ─────────────────────────────────────────────────────

def build_optimizer_scheduler(model, cfg: dict, steps_per_epoch: int, epochs: int):
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = cfg["lr"],
        weight_decay = cfg["weight_decay"],
    )

    total_steps  = epochs * steps_per_epoch
    warmup_steps = cfg.get("warmup_epochs", 0) * steps_per_epoch
    lr_min       = cfg["lr_min"]

    if warmup_steps > 0:
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return max(
                lr_min / cfg["lr"],
                0.5 * (1.0 + np.cos(np.pi * progress)),
            )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=lr_min
        )

    return optimizer, scheduler


# ── Training / evaluation loops ───────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, rank):
    model.train()
    total_loss = correct = total = 0

    for imgs, labels, _ in tqdm(loader, desc="  train", disable=(rank != 0)):
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    all_preds, all_labels = [], []

    for imgs, labels, _ in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(imgs)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return total_loss / total, correct / total, macro_f1


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args      = parse_args()
    rank, local_rank, is_ddp = setup_ddp()
    device    = torch.device(f"cuda:{local_rank}")
    is_main   = (rank == 0)

    cfg        = EFFICIENTNET_CFG if args.model == "efficientnet_b3" else CONVNEXT_CFG
    epochs     = args.epochs     or cfg["epochs"]
    batch_size = args.batch_size or cfg["batch_size"]

    # ── Data ─────────────────────────────────────────────────────────────────
    if is_main:
        print(f"\n[{args.model}] Building Cornell datasets …")
    train_ds, val_ds, _, classes, _ = build_datasets(args.model)
    num_classes   = len(classes)
    class_weights = compute_class_weights(train_ds.samples, num_classes)

    world_size = dist.get_world_size() if is_ddp else 1
    per_gpu_bs = max(1, batch_size // world_size)

    if is_ddp:
        train_sampler = DistributedSampler(train_ds, shuffle=True)
        val_sampler   = DistributedSampler(val_ds,   shuffle=False)
    else:
        train_sampler = None   # default shuffle=True
        val_sampler   = None

    train_loader = DataLoader(
        train_ds, batch_size=per_gpu_bs, sampler=train_sampler,
        num_workers=8, pin_memory=True, persistent_workers=True, drop_last=True,
        shuffle=(train_sampler is None),
    )
    val_loader = DataLoader(
        val_ds, batch_size=per_gpu_bs * 2, sampler=val_sampler,
        num_workers=4, pin_memory=True,
        shuffle=False,
    )

    if is_main:
        print(
            f"  Train: {len(train_ds)} | Val: {len(val_ds)} | "
            f"Classes: {num_classes} ({classes}) | Per-GPU batch: {per_gpu_bs} | "
            f"World size: {world_size} | DDP: {is_ddp}"
        )

    # ── Model, loss, optimiser ────────────────────────────────────────────────
    model = build_model(args.model, num_classes, cfg).to(device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    criterion = FocalLoss(gamma=cfg["focal_gamma"], weight=class_weights)

    steps_per_epoch = len(train_loader)
    optimizer, scheduler = build_optimizer_scheduler(
        model, cfg, steps_per_epoch, epochs
    )

    # ── Output directory ─────────────────────────────────────────────────────
    ckpt_dir = CKPT_DIR / args.model
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        json.dump(classes, open(ckpt_dir / "classes.json", "w"), indent=2)

    # ── Optionally resume ─────────────────────────────────────────────────────
    start_epoch = 0
    best_f1     = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model_to_load = model.module if is_ddp else model
        model_to_load.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_f1     = ckpt.get("best_f1", 0.0)
        if is_main:
            print(f"  Resumed from epoch {start_epoch}  (best F1 so far: {best_f1:.4f})")

    # ── Training loop ─────────────────────────────────────────────────────────
    if is_main:
        print(f"\n[{args.model}] Starting training for {epochs} epochs …\n")

    for epoch in range(start_epoch, epochs):
        if is_ddp:
            train_sampler.set_epoch(epoch)
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, rank
        )
        val_loss, val_acc, val_f1 = evaluate(
            model, val_loader, criterion, device
        )
        elapsed = time.time() - t0

        if is_main:
            print(
                f"Epoch [{epoch+1:>3}/{epochs}] "
                f"| tr_loss {tr_loss:.4f}  tr_acc {tr_acc:.4f} "
                f"| val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  val_F1 {val_f1:.4f} "
                f"| lr {scheduler.get_last_lr()[0]:.2e} "
                f"| {elapsed:.0f}s"
            )

            state = {
                "epoch":      epoch,
                "model":      (model.module if is_ddp else model).state_dict(),
                "optimizer":  optimizer.state_dict(),
                "scheduler":  scheduler.state_dict(),
                "val_f1":     val_f1,
                "best_f1":    best_f1,
                "classes":    classes,
                "model_name": args.model,
            }
            torch.save(state, ckpt_dir / "latest.pth")

            if val_f1 > best_f1:
                best_f1        = val_f1
                state["best_f1"] = best_f1
                torch.save(state, ckpt_dir / "best.pth")
                print(f"  ✓  New best model — Val F1: {best_f1:.4f}")

    if is_main:
        print(f"\n[{args.model}] Training complete.  Best Val Macro-F1: {best_f1:.4f}")
        print(f"  Best checkpoint → {ckpt_dir / 'best.pth'}\n")

    cleanup_ddp(is_ddp)


if __name__ == "__main__":
    main()