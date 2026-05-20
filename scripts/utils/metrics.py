"""
scripts/utils/metrics.py
-------------------------
Classification metrics for deepfake detection evaluation.
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, average_precision_score
)
from typing import List, Dict


def compute_metrics(labels: List[int], probs: List[float],
                    threshold: float = 0.5) -> Dict[str, float]:
    """Compute accuracy, AUC, F1, precision, recall, confusion matrix."""
    labels = np.array(labels)
    probs  = np.array(probs)
    preds  = (probs >= threshold).astype(int)

    m = {}
    try:
        m["auc"] = float(roc_auc_score(labels, probs))
        m["ap"]  = float(average_precision_score(labels, probs))
    except ValueError:
        m["auc"] = m["ap"] = 0.0

    m["f1"]        = float(f1_score(labels, preds, zero_division=0))
    m["precision"] = float(precision_score(labels, preds, zero_division=0))
    m["recall"]    = float(recall_score(labels, preds, zero_division=0))

    if len(np.unique(labels)) > 1:
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    else:
        tn = fp = fn = tp = 0
    m["tp"] = int(tp); m["tn"] = int(tn)
    m["fp"] = int(fp); m["fn"] = int(fn)
    m["acc"] = float((tp + tn) / max(len(labels), 1))
    return m


def find_best_threshold(labels, probs) -> float:
    """Find threshold maximising F1-score."""
    labels, probs = np.array(labels), np.array(probs)
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        f1 = f1_score(labels, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)


def print_metrics(metrics: dict, prefix=""):
    pad = f"{prefix} " if prefix else ""
    print(f"\n{'─'*46}\n  {pad}Metrics\n{'─'*46}")
    for k in ["acc", "auc", "ap", "f1", "precision", "recall"]:
        if k in metrics:
            print(f"  {k:12s}: {metrics[k]:.4f}")
    print(f"  TP:{metrics.get('tp','?')}  FP:{metrics.get('fp','?')}  "
          f"TN:{metrics.get('tn','?')}  FN:{metrics.get('fn','?')}")
    print(f"{'─'*46}")
