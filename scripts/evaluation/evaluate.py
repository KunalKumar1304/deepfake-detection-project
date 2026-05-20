"""
scripts/evaluation/evaluate.py
--------------------------------
Full test-set evaluation: metrics, confusion matrix, ROC curve, PR curve.

Usage:
    python scripts/evaluation/evaluate.py \
        --model  models/checkpoints/best_model.pth \
        --data   data/test \
        --config models/configs/efficientnet_config.yaml \
        --output results
"""

import os, sys, json, yaml, argparse, logging
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.model import build_model
from scripts.utils.dataset import DeepfakeFrameDataset, DeepfakeVideoDataset, get_val_transforms
from scripts.utils.metrics import compute_metrics, find_best_threshold, print_metrics

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


@torch.no_grad()
def inference(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for x, y in tqdm(loader, desc="Evaluating"):
        probs = torch.softmax(model(x.to(device)), dim=1)[:, 1]
        all_probs.extend(probs.cpu().tolist())
        all_labels.extend(y.tolist())
    return np.array(all_labels), np.array(all_probs)


def plot_confusion_matrix(labels, preds, path):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Real","Fake"], yticklabels=["Real","Fake"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix", fontweight="bold")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    log.info(f"Saved: {path}")


def plot_roc(labels, probs, auc, path):
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0,1],[0,1],"k--", lw=1, alpha=0.5)
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC Curve", xlim=[0,1], ylim=[0,1.02])
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    log.info(f"Saved: {path}")


def plot_pr(labels, probs, ap, path):
    prec, rec, _ = precision_recall_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, color="#16A34A", lw=2, label=f"AP = {ap:.4f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
    ax.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    log.info(f"Saved: {path}")


def plot_score_dist(labels, probs, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for lbl, col, name in [(0,"#3B82F6","Real"),(1,"#EF4444","Fake")]:
        ax.hist(probs[labels==lbl], bins=50, alpha=0.6, color=col, label=name, density=True)
    ax.axvline(0.5, color="k", linestyle="--", lw=1, label="Threshold=0.5")
    ax.set(xlabel="Fake Probability", ylabel="Density", title="Score Distribution")
    ax.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    log.info(f"Saved: {path}")


def evaluate(args):
    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(config["hardware"]["device"]
                          if torch.cuda.is_available() else "cpu")
    img_size = config["data"]["image_size"]
    use_seq  = config["model"]["name"] == "EfficientNetLSTM"
    T        = config["model"].get("frames_per_video", 20)

    model = build_model(config["model"]).to(device)
    ckpt  = torch.load(args.model, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    log.info(f"Model loaded from {args.model}")

    Cls   = DeepfakeVideoDataset if use_seq else DeepfakeFrameDataset
    extra = {"frames_per_video": T} if use_seq else {}
    ds    = Cls(args.data, get_val_transforms(img_size), **extra)
    dl    = DataLoader(ds, batch_size=32, num_workers=4, pin_memory=True)

    labels, probs = inference(model, dl, device)
    best_t = find_best_threshold(labels.tolist(), probs.tolist())

    m05   = compute_metrics(labels.tolist(), probs.tolist(), 0.5)
    mbest = compute_metrics(labels.tolist(), probs.tolist(), best_t)
    print_metrics(m05,   "Threshold=0.50")
    print_metrics(mbest, f"Threshold={best_t:.2f} (best F1)")

    os.makedirs(args.output + "/metrics", exist_ok=True)
    os.makedirs(args.output + "/visualizations", exist_ok=True)

    report = {"model": args.model, "test_data": args.data, "n": len(labels),
              "threshold_0.5": m05, "best_threshold": best_t, "threshold_best": mbest}
    with open(f"{args.output}/metrics/test_metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    viz = args.output + "/visualizations"
    plot_confusion_matrix(labels, (probs>=0.5).astype(int), f"{viz}/confusion_matrix.png")
    plot_roc(labels, probs, m05["auc"],  f"{viz}/roc_curve.png")
    plot_pr(labels, probs, m05["ap"],    f"{viz}/pr_curve.png")
    plot_score_dist(labels, probs,       f"{viz}/score_distribution.png")

    log.info("Evaluation complete.")
    return mbest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  required=True)
    p.add_argument("--data",   required=True)
    p.add_argument("--config", default="models/configs/efficientnet_config.yaml")
    p.add_argument("--output", default="results")
    args = p.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
