"""
src/evaluate.py — Evaluation & Interpretability
================================================
Computes final test-set metrics, confusion matrix, ROC curves,
and Grad-CAM visualisations for model interpretability.

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the
image regions that the model used to make its prediction.  In medical AI
this is *critical* — it lets clinicians verify that the model is looking
at lung fields, not spurious correlations (e.g. text annotations, laterality
markers, or ribs).
"""

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import cv2

from src.config import (
    DEVICE, CLASSES, PLOTS_DIR, BEST_MODEL_PATH,
    IMG_SIZE, MEAN, STD, NUM_CLASSES,
)
from src.utils import (
    compute_epoch_metrics, plot_confusion_matrix, plot_roc_curves,
)


# ============================================================================
#  1.  Full Test-Set Evaluation
# ============================================================================
@torch.no_grad()
def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
) -> dict:
    """
    Run inference on the entire test set and return a dict of metrics.

    Parameters
    ----------
    model : nn.Module
        Trained model (should already be in eval mode).
    test_loader : DataLoader

    Returns
    -------
    metrics : dict  (see compute_epoch_metrics for keys)
    """
    model.eval()
    model.to(DEVICE)

    all_labels = []
    all_preds = []
    all_probs = []

    print("\n[INFO] Running test-set evaluation...")
    for images, labels in tqdm(test_loader, desc="  Evaluating"):
        images = images.to(DEVICE)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)

    metrics = compute_epoch_metrics(all_preds, all_labels, all_probs)

    # --- Prints ---
    print("\n" + "=" * 60)
    print("  TEST SET RESULTS")
    print("=" * 60)
    print(f"  Accuracy:          {metrics['accuracy']:.4f}")
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall    (macro): {metrics['recall_macro']:.4f}")
    print(f"  F1-score  (macro): {metrics['f1_macro']:.4f}")
    print("\n  Per-class metrics:")
    for i, cls in enumerate(CLASSES):
        print(f"    {cls:20s}  P={metrics['precision'][i]:.4f}  "
              f"R={metrics['recall'][i]:.4f}  F1={metrics['f1'][i]:.4f}  "
              f"AUC={metrics['roc_auc'][i]:.4f}" if metrics['roc_auc'] is not None else "")

    # --- Plots ---
    plot_confusion_matrix(all_labels, all_preds)
    plot_roc_curves(all_labels, all_probs)

    return metrics


# ============================================================================
#  2.  Grad-CAM
# ============================================================================
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017).

    Hooks into the last convolutional layer of a ResNet (layer4[-1].conv2
    by default) to extract feature maps and their gradients w.r.t. a
    target class score.

    Usage:
        gradcam = GradCAM(model, target_layer)
        heatmap = gradcam(image_tensor, class_idx=None)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        # Register hooks
        self._forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self._backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute a Grad-CAM heatmap for the given image.

        Parameters
        ----------
        input_tensor : shape (1, C, H, W)
        class_idx : int or None
            Target class.  If None, uses the model's own top prediction.

        Returns
        -------
        heatmap : np.ndarray  shape (H, W), values in [0, 1]
        """
        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backprop the score of the target class
        score = output[0, class_idx]
        score.backward()

        # Global-average-pool the gradients
        grads = self.gradients[0]                          # shape (C, H', W')
        pooled_grads = grads.mean(dim=(1, 2))              # shape (C,)

        # Weight the activations by pooled grads
        acts = self.activations[0]                          # shape (C, H', W')
        for c in range(acts.shape[0]):
            acts[c] *= pooled_grads[c]

        # Channel-mean → 2D heatmap
        heatmap = acts.mean(dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)                    # ReLU
        # Normalise to [0, 1]
        h_min, h_max = heatmap.min(), heatmap.max()
        if h_max > h_min:
            heatmap = (heatmap - h_min) / (h_max - h_min)
        else:
            heatmap = np.zeros_like(heatmap)

        return heatmap

    def remove_hooks(self):
        self._forward_handle.remove()
        self._backward_handle.remove()


def _find_target_layer(model: nn.Module) -> nn.Module:
    """
    Locate the last conv layer of a ResNet (layer4[1].conv2 for ResNet-18/34,
    layer4[2].conv3 for ResNet-50/101).  Falls back to searching by name.
    """
    # Try known patterns first
    if hasattr(model, "layer4"):
        layer4 = model.layer4
        # ResNet-18/34: BasicBlock → layer4[-1].conv2
        # ResNet-50+:  Bottleneck → layer4[-1].conv3
        last_block = layer4[-1]
        for attr in ("conv3", "conv2"):
            if hasattr(last_block, attr):
                return getattr(last_block, attr)
        # Fallback: any Conv2d in the last block
        for m in last_block.modules():
            if isinstance(m, nn.Conv2d):
                return m

    # Generic search (last Conv2d)
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found in model.")
    return last_conv


def denormalise(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalisation so the image is viewable with matplotlib.
    tensor: shape (C, H, W) — values in normalised range.
    Returns: np.ndarray (H, W, C) in uint8 [0, 255].
    """
    img = tensor.cpu().clone()
    for t, m, s in zip(img, MEAN, STD):
        t.mul_(s).add_(m)
    img = img.permute(1, 2, 0).numpy()
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def overlay_heatmap(image_np: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Overlay a colour heatmap on an RGB image.

    Parameters
    ----------
    image_np : (H, W, 3) uint8
    heatmap :  (H', W') float in [0, 1]
    alpha : transparency

    Returns
    -------
    overlay : (H, W, 3) uint8
    """
    # Resize heatmap to match image
    heatmap_resized = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))
    # Colour-map
    heatmap_colour = plt.cm.jet(heatmap_resized)[:, :, :3]   # (H, W, 3) float
    heatmap_colour = (heatmap_colour * 255).astype(np.uint8)
    overlay = cv2.addWeighted(image_np, 1 - alpha, heatmap_colour, alpha, 0)
    return overlay


def generate_gradcam_examples(
    model: nn.Module,
    dataset: Dataset,
    output_dir: Path = PLOTS_DIR,
    num_per_class: int = 4,
) -> None:
    """
    Generate and save Grad-CAM visualisations for *num_per_class* random
    images from each class in the provided dataset (typically the test set).

    Parameters
    ----------
    model : nn.Module  (trained, on DEVICE)
    dataset : Dataset   (ChestXRayDataset on test split)
    output_dir : Path
    num_per_class : int
    """
    model.eval()
    model.to(DEVICE)
    grad_cam_dir = output_dir / "gradcam"
    grad_cam_dir.mkdir(exist_ok=True)

    # Find the target conv layer
    try:
        target_layer = _find_target_layer(model)
        print(f"[Grad-CAM] Using target layer: {target_layer.__class__.__name__}")
    except RuntimeError as e:
        print(f"[Grad-CAM] Could not find target layer: {e}")
        return

    gradcam = GradCAM(model, target_layer)

    # Group dataset indices by class
    class_indices: dict = {c: [] for c in range(NUM_CLASSES)}
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        class_indices[label].append(idx)

    fig, axes = plt.subplots(
        NUM_CLASSES, num_per_class * 2,
        figsize=(num_per_class * 4, NUM_CLASSES * 4),
    )
    if NUM_CLASSES == 1:
        axes = np.expand_dims(axes, axis=0)
    if num_per_class == 1:
        axes = np.expand_dims(axes, axis=-1)

    for class_idx in range(NUM_CLASSES):
        indices = class_indices[class_idx]
        # Pick random indices (or all if fewer than num_per_class)
        selected = random.sample(indices, min(num_per_class, len(indices)))

        for col, sample_idx in enumerate(selected):
            image_tensor, true_label = dataset[sample_idx]
            # Add batch dimension
            input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            # Get prediction
            with torch.no_grad():
                output = model(input_tensor)
                pred_class = output.argmax(dim=1).item()

            # Compute Grad-CAM for the predicted class
            heatmap = gradcam(input_tensor, class_idx=pred_class)

            # Denormalise image for display
            img_np = denormalise(image_tensor)

            # Overlay
            overlay = overlay_heatmap(img_np, heatmap, alpha=0.4)

            # Plot original
            ax_orig = axes[class_idx, col * 2]
            ax_orig.imshow(img_np)
            ax_orig.set_title(f"True: {CLASSES[true_label]}\nPred: {CLASSES[pred_class]}",
                              fontsize=8)
            ax_orig.axis("off")

            # Plot Grad-CAM
            ax_gc = axes[class_idx, col * 2 + 1]
            ax_gc.imshow(overlay)
            ax_gc.set_title(f"Grad-CAM: {CLASSES[pred_class]}", fontsize=8, color="red")
            ax_gc.axis("off")

    # Hide unused subplots
    for class_idx in range(NUM_CLASSES):
        for col in range(len(selected), num_per_class):
            axes[class_idx, col * 2].axis("off")
            axes[class_idx, col * 2 + 1].axis("off")

    plt.suptitle("Grad-CAM Visualisations — Test Set Samples", fontsize=14, y=1.01)
    plt.tight_layout()
    save_path = grad_cam_dir / "gradcam_grid.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Grad-CAM grid saved → {save_path}")

    gradcam.remove_hooks()


# ============================================================================
#  3.  Main Evaluate Entry Point
# ============================================================================
def run_evaluation(
    model: nn.Module,
    test_loader: DataLoader,
    test_dataset: Optional[Dataset] = None,
) -> dict:
    """
    Run the full evaluation pipeline:
        metrics → confusion matrix → ROC → Grad-CAM.

    Returns the metrics dict.
    """
    print("\n" + "=" * 60)
    print("  EVALUATION")
    print("=" * 60)

    # Load best checkpoint if available
    if BEST_MODEL_PATH.exists():
        print(f"[INFO] Loading best checkpoint: {BEST_MODEL_PATH}")
        state = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)

    # -- Metrics --
    metrics = evaluate_test_set(model, test_loader)

    # -- Grad-CAM --
    if test_dataset is not None:
        generate_gradcam_examples(model, test_dataset)

    return metrics
