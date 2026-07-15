"""
src/train.py — Training Loop
=============================
Implements a full training pipeline:
  - Class-weighted CrossEntropyLoss for imbalance
  - Adam / SGD optimiser (configurable)
  - ReduceLROnPlateau / StepLR scheduler
  - Early stopping on validation loss
  - Best-model checkpointing
  - Per-epoch metric logging and final training-curve plots
"""

import copy
import time
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    DEVICE, NUM_CLASSES, LEARNING_RATE, WEIGHT_DECAY,
    NUM_EPOCHS, EARLY_STOP_PATIENCE, BEST_MODEL_PATH,
    OPTIMIZER, LR_SCHEDULER, LR_SCHEDULE_STEP, LR_SCHEDULE_GAMMA,
    LR_PLATEAU_PATIENCE, LR_PLATEAU_FACTOR, PLOTS_DIR, CLASSES,
)
from src.utils import (
    set_seed, compute_epoch_metrics, plot_training_curves,
)


def compute_class_weights(train_loader: DataLoader, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """
    Inverse-frequency class weights so the loss gives more importance to
    underrepresented classes (typically COVID-19 in this dataset).

    weight_c = total_samples / (num_classes * count_c)

    Returns a tensor on DEVICE.
    """
    # Count labels in the training set
    counts = np.zeros(num_classes, dtype=np.float64)
    for _, labels in train_loader:
        for lbl in labels.numpy():
            counts[lbl] += 1

    total = counts.sum()
    weights = total / (num_classes * counts + 1e-8)  # +ε to avoid div by zero
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

    print(f"[INFO] Class distribution (train): {dict(zip(CLASSES, counts.astype(int)))}")
    print(f"[INFO] Class weights: {weights_tensor.cpu().numpy().round(4)}")
    return weights_tensor


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
) -> Tuple[float, float]:
    """Run a single training epoch.  Returns (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct, total = 0, 0

    for images, labels in tqdm(loader, desc="  Training", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate the model.  Returns:
        avg_loss, accuracy, all_labels, all_preds, all_probs
    """
    model.eval()
    running_loss = 0.0
    correct, total = 0, 0

    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in tqdm(loader, desc="  Validating", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)

    return running_loss / total, correct / total, all_labels, all_preds, all_probs


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> Dict[str, list]:
    """
    Full training loop with early stopping, LR scheduling, and checkpointing.

    Returns
    -------
    history : dict
        Keys: train_loss, val_loss, train_acc, val_acc
    """
    set_seed()  # ensure reproducibility

    # -- Class-weighted loss --
    class_weights = compute_class_weights(train_loader, NUM_CLASSES)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # -- Optimiser --
    if OPTIMIZER.lower() == "adam":
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        )
    else:
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY,
        )

    # -- LR Scheduler --
    if LR_SCHEDULER == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=LR_PLATEAU_FACTOR,
            patience=LR_PLATEAU_PATIENCE, verbose=True,
        )
    else:
        scheduler = StepLR(
            optimizer, step_size=LR_SCHEDULE_STEP, gamma=LR_SCHEDULE_GAMMA,
        )

    # -- Bookkeeping --
    history: Dict[str, list] = {
        "train_loss": [], "val_loss": [],
        "train_acc": [],  "val_acc": [],
    }
    best_val_loss = float("inf")
    best_model_state = None
    epochs_no_improve = 0

    print(f"\n{'='*60}")
    print(f"  TRAINING on {DEVICE}")
    print(f"{'='*60}")
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{NUM_EPOCHS} ---")

        # --- Train ---
        train_loss, train_acc = _train_one_epoch(model, train_loader, criterion, optimizer)

        # --- Validate ---
        val_loss, val_acc, val_labels, val_preds, val_probs = _validate(
            model, val_loader, criterion
        )

        # --- Scheduler step ---
        if LR_SCHEDULER == "plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        # --- Logging ---
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f} | LR: {current_lr:.2e}")

        # --- Early stopping check ---
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state, BEST_MODEL_PATH)
            print(f"  ✓ Best model saved (val_loss={best_val_loss:.4f}) → {BEST_MODEL_PATH}")
        else:
            epochs_no_improve += 1
            print(f"  No improvement for {epochs_no_improve} epoch(s)")

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"\n[INFO] Early stopping triggered after {epoch} epochs.")
            break

    elapsed = time.time() - start_time
    print(f"\n[INFO] Training finished in {elapsed//60:.0f}m {elapsed%60:.0f}s")
    print(f"[INFO] Best val loss: {best_val_loss:.4f}")

    # --- Restore best model ---
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("[INFO] Restored best model weights.")

    # --- Plot curves ---
    plot_training_curves(history)

    return history
