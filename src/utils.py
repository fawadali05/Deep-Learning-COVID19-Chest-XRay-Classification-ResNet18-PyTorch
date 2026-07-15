"""
src/utils.py — Helper Functions
================================
Metrics computation, plotting utilities, and seed-setting.
"""

import random
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)
from typing import Tuple, List, Optional
from pathlib import Path

from src.config import RANDOM_SEED, CLASSES, PLOTS_DIR, DEVICE


# ============================================================================
# 1.  Reproducibility
# ============================================================================
def set_seed(seed: int = RANDOM_SEED) -> None:
    """
    Fix random seeds across Python, NumPy, and PyTorch so results are
    deterministic (as much as GPU non-determinism allows).
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)           # multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False     # slight slowdown but reproducible
    print(f"[INFO] Random seed set to {seed}")


# ============================================================================
# 2.  Epoch-level Metrics
# ============================================================================
def compute_epoch_metrics(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    all_probs: Optional[np.ndarray] = None,
) -> dict:
    """
    Compute accuracy, precision, recall, F1 (per-class + macro) and
    optionally ROC-AUC on the accumulated epoch predictions.

    Parameters
    ----------
    all_preds : np.ndarray  shape (N,)
    all_labels: np.ndarray  shape (N,)
    all_probs : np.ndarray or None  shape (N, C) — predicted probabilities

    Returns
    -------
    dict with keys: accuracy, precision (per-class list), recall (per-class
                    list), f1 (per-class list), precision_macro, recall_macro,
                    f1_macro, roc_auc (per-class list or None)
    """
    results = {}

    results["accuracy"] = float(accuracy_score(all_labels, all_preds))
    # zero_division=0 avoids warnings when a class never appears in a small batch
    results["precision"] = precision_score(
        all_labels, all_preds, average=None, zero_division=0
    ).tolist()
    results["recall"] = recall_score(
        all_labels, all_preds, average=None, zero_division=0
    ).tolist()
    results["f1"] = f1_score(
        all_labels, all_preds, average=None, zero_division=0
    ).tolist()
    results["precision_macro"] = float(
        precision_score(all_labels, all_preds, average="macro", zero_division=0)
    )
    results["recall_macro"] = float(
        recall_score(all_labels, all_preds, average="macro", zero_division=0)
    )
    results["f1_macro"] = float(
        f1_score(all_labels, all_preds, average="macro", zero_division=0)
    )

    # ROC-AUC (one-vs-rest)
    if all_probs is not None:
        roc_aucs = []
        n_classes = all_probs.shape[1]
        for c in range(n_classes):
            y_true_bin = (all_labels == c).astype(int)
            if len(np.unique(y_true_bin)) < 2:
                roc_aucs.append(float("nan"))   # undefined
            else:
                fpr, tpr, _ = roc_curve(y_true_bin, all_probs[:, c])
                roc_aucs.append(float(auc(fpr, tpr)))
        results["roc_auc"] = roc_aucs
    else:
        results["roc_auc"] = None

    return results


# ============================================================================
# 3.  Training Curves
# ============================================================================
def plot_training_curves(
    history: dict,
    save_path: Path = PLOTS_DIR / "training_curves.png",
) -> None:
    """
    Plot & save loss and accuracy curves from training history.

    Parameters
    ----------
    history : dict with keys "train_loss", "val_loss", "train_acc", "val_acc"
    save_path: where to save the figure
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Loss ---
    ax1.plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Accuracy ---
    ax2.plot(epochs, history["train_acc"], "b-", label="Train Acc", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "r-", label="Val Acc", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Training curves saved → {save_path}")


# ============================================================================
# 4.  Confusion Matrix
# ============================================================================
def plot_confusion_matrix(
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: List[str] = CLASSES,
    save_path: Path = PLOTS_DIR / "confusion_matrix.png",
) -> None:
    """
    Generate and save a normalised confusion matrix as a seaborn heatmap.
    """
    cm = confusion_matrix(labels, preds, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        vmin=0, vmax=1, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (row-normalised)")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confusion matrix saved → {save_path}")


# ============================================================================
# 5.  ROC Curves
# ============================================================================
def plot_roc_curves(
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: List[str] = CLASSES,
    save_path: Path = PLOTS_DIR / "roc_curves.png",
) -> None:
    """
    Plot one-vs-rest ROC curves for every class.
    """
    n_classes = probs.shape[1]
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for c in range(n_classes):
        y_true_bin = (labels == c).astype(int)
        if len(np.unique(y_true_bin)) < 2:
            print(f"  [WARN] Only one class present for {class_names[c]}; skipping ROC.")
            continue
        fpr, tpr, _ = roc_curve(y_true_bin, probs[:, c])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[c % len(colors)], lw=2,
                label=f"{class_names[c]} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] ROC curves saved → {save_path}")
