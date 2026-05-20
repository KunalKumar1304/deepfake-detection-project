"""
scripts/training/train.py
--------------------------
Main training loop: AMP, cosine LR + warmup, early stopping, TensorBoard.

Usage:
    python scripts/training/train.py \
        --config models/configs/efficientnet_config.yaml
"""

import os, sys, yaml, logging, argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.model import build_model, count_parameters
from scripts.utils.dataset import build_dataloaders
from scripts.utils.metrics import compute_metrics

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("training.log")])
log = logging.getLogger(__name__)


# ── Scheduler ─────────────────────────────────────────────────
def get_scheduler(optimizer, config):
    from torch.optim.lr_scheduler import (
        CosineAnnealingLR, StepLR, LinearLR, SequentialLR)
    sched = config["training"]["scheduler"]
    epochs = config["training"]["epochs"]
    warmup = config["training"].get("warmup_epochs", 0)
    if sched == "cosine":
        main = CosineAnnealingLR(optimizer, T_max=epochs - warmup, eta_min=1e-6)
    else:
        main = StepLR(optimizer, step_size=config["training"].get("step_size", 10),
                      gamma=config["training"].get("gamma", 0.1))
    if warmup > 0:
        warm = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup)
        return SequentialLR(optimizer, [warm, main], milestones=[warmup])
    return main


# ── Early Stopping ─────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=7, mode="max"):
        self.patience, self.mode = patience, mode
        self.counter = 0
        self.best = float("-inf") if mode == "max" else float("inf")
        self.triggered = False

    def step(self, value):
        improved = (value > self.best + 1e-4 if self.mode == "max"
                    else value < self.best - 1e-4)
        if improved:
            self.best, self.counter = value, 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ── One epoch ─────────────────────────────────────────────────
def run_epoch(model, loader, optimizer, criterion, scaler, device, grad_clip, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in tqdm(loader, desc="Train" if train else "Val  ", leave=False):
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad()

            with autocast(enabled=train):
                logits = model(x)
                loss = criterion(logits, y)

            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

            probs = torch.softmax(logits.detach() if train else logits, dim=1)[:, 1]
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
            total_loss += loss.item() * y.size(0)
            all_probs.extend(probs.cpu().tolist())
            all_labels.extend(y.cpu().tolist())

    m = compute_metrics(all_labels, all_probs)
    m["loss"] = total_loss / total
    m["acc"]  = correct / total
    return m


# ── Main ───────────────────────────────────────────────────────
def train(config):
    device = torch.device(config["hardware"]["device"]
                          if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    train_dl, val_dl, _ = build_dataloaders(config)
    model = build_model(config["model"]).to(device)
    total, trainable = count_parameters(model)
    log.info(f"Model: {config['model']['name']} | {trainable:,} params")

    criterion = nn.CrossEntropyLoss(
        label_smoothing=config["training"].get("label_smoothing", 0.0))

    lr = config["training"]["learning_rate"]
    wd = config["training"]["weight_decay"]
    opt_name = config["optimizer"]["name"].lower()
    betas = config["optimizer"].get("betas", (0.9, 0.999))
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)

    scheduler = get_scheduler(optimizer, config)
    scaler = GradScaler(enabled=config["training"].get("mixed_precision", True))
    es_cfg = config["training"].get("early_stopping", {})
    early_stop = EarlyStopping(es_cfg.get("patience", 7), es_cfg.get("mode", "max"))
    monitor_key = es_cfg.get("monitor", "val_auc").replace("val_", "")

    ckpt_dir = config["paths"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "best_model.pth")
    grad_clip = config["training"].get("gradient_clip", 1.0)

    writer = None
    if config["logging"].get("use_tensorboard", True):
        run_id = f"{config['model']['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        writer = SummaryWriter(os.path.join(config["paths"]["log_dir"], run_id))

    best_monitor = float("-inf")
    for epoch in range(1, config["training"]["epochs"] + 1):
        log.info(f"\nEpoch {epoch}/{config['training']['epochs']}")
        train_m = run_epoch(model, train_dl, optimizer, criterion, scaler, device,
                            grad_clip, train=True)
        val_m   = run_epoch(model, val_dl,   optimizer, criterion, scaler, device,
                            grad_clip, train=False)
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        log.info(f"  Train loss={train_m['loss']:.4f} acc={train_m['acc']:.4f} auc={train_m.get('auc',0):.4f}")
        log.info(f"  Val   loss={val_m['loss']:.4f}  acc={val_m['acc']:.4f}  auc={val_m.get('auc',0):.4f}  lr={lr_now:.2e}")

        if writer:
            for k, v in train_m.items():
                writer.add_scalar(f"train/{k}", v, epoch)
            for k, v in val_m.items():
                writer.add_scalar(f"val/{k}", v, epoch)

        monitor_val = val_m.get(monitor_key, val_m["loss"])
        if monitor_val > best_monitor:
            best_monitor = monitor_val
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_metric": best_monitor, "config": config
            }, best_ckpt)
            log.info(f"  ✅ Saved best model (val_{monitor_key}={best_monitor:.4f})")

        if early_stop.step(monitor_val):
            log.info(f"  ⚡ Early stopping at epoch {epoch}")
            break

    if writer:
        writer.close()
    log.info(f"\nTraining done. Best val_{monitor_key}: {best_monitor:.4f}")
    log.info(f"Checkpoint: {best_ckpt}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    train(config)


if __name__ == "__main__":
    main()
