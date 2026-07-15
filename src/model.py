"""
src/model.py — ResNet-based Classifier
======================================
Builds a ResNet-18 (or any torchvision backbone) pretrained on ImageNet,
replaces the final FC layer for our 3-class problem, and supports two
training strategies:

  (a) Feature extraction — freeze the backbone, train only the new head.
  (b) Fine-tuning — unfreeze the last K residual blocks so X-ray domain
      features can be learned.

Usage:
    model = build_model(name="resnet18", num_classes=3, mode="finetune")
    model = model.to(DEVICE)
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional, Literal

from src.config import DEVICE


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
def build_model(
    name: str = "resnet18",
    num_classes: int = 3,
    mode: Literal["feature_extraction", "finetune"] = "finetune",
    unfreeze_blocks: int = 2,
    pretrained: bool = True,
) -> nn.Module:
    """
    Factory that returns a configured model ready for training.

    Parameters
    ----------
    name : str
        Torchvision model name: "resnet18", "resnet50", "densenet121", etc.
    num_classes : int
        Number of output classes (3 for our case).
    mode : str
        "feature_extraction" → freeze backbone; "finetune" → partial unfreeze.
    unfreeze_blocks : int
        How many of the last ResNet blocks (layer4, layer3, ...) to unfreeze
        when mode == "finetune".  Only meaningful for ResNet-style models.
    pretrained : bool
        Whether to load ImageNet weights.

    Returns
    -------
    nn.Module
    """
    # -- 1. Grab the requested architecture with optional ImageNet weights --
    weights = "IMAGENET1K_V1" if pretrained else None
    if name == "resnet18":
        model = models.resnet18(weights=weights)
    elif name == "resnet34":
        model = models.resnet34(weights=weights)
    elif name == "resnet50":
        model = models.resnet50(weights=weights)
    elif name == "resnet101":
        model = models.resnet101(weights=weights)
    elif name == "densenet121":
        model = models.densenet121(weights=weights)
        # DenseNet uses a different classifier attr name; handle below
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
    else:
        raise ValueError(f"Unsupported model name: {name}")

    # -- 2. Replace the classification head --
    _replace_head(model, name, num_classes)

    # -- 3. Freeze / unfreeze according to mode --
    if mode == "feature_extraction":
        _freeze_all_but_head(model, name)
    elif mode == "finetune":
        _partial_unfreeze(model, name, unfreeze_blocks)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # -- 4. Count trainable parameters (useful sanity check) --
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] {name} | mode={mode} | "
          f"trainable params: {trainable:,} / {total:,} "
          f"({100*trainable/total:.1f}%)")

    return model


# ============================================================================
# Internal helpers
# ============================================================================
def _replace_head(model: nn.Module, name: str, num_classes: int) -> None:
    """
    Replace the final fully-connected / classifier layer so the output
    matches `num_classes`.
    """
    if name.startswith("resnet") or name.startswith("resnext"):
        # ResNet family: in_features = model.fc.in_features
        in_feat = model.fc.in_features
        model.fc = nn.Linear(in_feat, num_classes)
    elif name.startswith("densenet"):
        in_feat = model.classifier.in_features
        model.classifier = nn.Linear(in_feat, num_classes)
    elif name.startswith("efficientnet"):
        in_feat = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_feat, num_classes),
        )
    else:
        raise ValueError(f"Don't know how to replace head for '{name}'.")


def _freeze_all_but_head(model: nn.Module, name: str) -> None:
    """
    Freeze every parameter *except* the final classification layer.
    This is classic feature-extraction transfer learning.
    """
    # First freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Then unfreeze the head
    head = _get_head_module(model, name)
    for param in head.parameters():
        param.requires_grad = True


def _partial_unfreeze(model: nn.Module, name: str, unfreeze_blocks: int) -> None:
    """
    Start with everything frozen, then progressively unfreeze the last
    `unfreeze_blocks` residual blocks (for ResNet) plus the FC head.
    For non-ResNet architectures we unfreeze the whole backbone as a
    reasonable default.
    """
    # Freeze all first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the head always
    head = _get_head_module(model, name)
    for param in head.parameters():
        param.requires_grad = True

    if name.startswith("resnet"):
        # ResNet children: conv1, bn1, relu, maxpool, layer1-4, avgpool, fc
        # We unfreeze from layer4 backwards.
        layer_names = ["layer4", "layer3", "layer2", "layer1"]
        for i in range(min(unfreeze_blocks, len(layer_names))):
            layer = getattr(model, layer_names[i], None)
            if layer is not None:
                for param in layer.parameters():
                    param.requires_grad = True
    else:
        # For other architectures, unfreeze the whole backbone.
        # This is a safe fallback.
        print("[MODEL] Non-ResNet architecture — unfreezing entire backbone.")
        for name_p, param in model.named_parameters():
            if not name_p.startswith("fc") and not name_p.startswith("classifier"):
                param.requires_grad = True


def _get_head_module(model: nn.Module, name: str) -> nn.Module:
    """Return the classification-head module for a given architecture."""
    if name.startswith("resnet") or name.startswith("resnext"):
        return model.fc
    elif name.startswith("densenet"):
        return model.classifier
    elif name.startswith("efficientnet"):
        return model.classifier
    else:
        # Fallback: try common attribute names
        for attr in ("fc", "classifier", "head"):
            if hasattr(model, attr):
                return getattr(model, attr)
        raise ValueError(f"Cannot locate classification head for '{name}'.")
