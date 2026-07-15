"""
src/dataset.py — Custom Dataset & DataLoader Factory
=====================================================
A `torch.utils.data.Dataset` subclass for chest X-ray images
organised in the standard `ImageFolder` layout *after* splitting.
Also provides a convenience function to build train / val / test loaders
with the correct transforms.
"""

from pathlib import Path
from typing import Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from PIL import Image

from src.config import (
    IMG_SIZE, MEAN, STD, BATCH_SIZE, AUGMENTATION, DEVICE, PROCESSED_DIR,
)


class ChestXRayDataset(Dataset):
    """
    Thin wrapper around torchvision's `ImageFolder` that adds optional
    per-image metadata.  We use `ImageFolder` internally because it
    auto-infers class labels from sub-directory names.
    """

    def __init__(self, root: Path, transform: Optional[transforms.Compose] = None):
        """
        Parameters
        ----------
        root : Path
            Directory with one sub-folder per class (e.g. .../train/Normal/)
        transform : Compose or None
            Torchvision transform pipeline.
        """
        self._dataset = datasets.ImageFolder(str(root), transform=transform)
        self.classes = self._dataset.classes
        self.class_to_idx = self._dataset.class_to_idx

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self._dataset[idx]

    # Quick accessors so external code can convert index ↔ name
    @property
    def num_classes(self) -> int:
        return len(self.classes)


# ============================================================================
#  Transform Pipelines
# ============================================================================
def get_train_transform() -> transforms.Compose:
    """
    Training transform: resize → augment → tensor → normalise.

    Augmentations are deliberately mild because:
      - Medical images have limited pose variation (chest X-rays are already
        frontal / PA view).
      - Aggressive augmentation can destroy clinically relevant subtle
        opacities.
    """
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(degrees=AUGMENTATION["rotation_degrees"]),
        transforms.RandomHorizontalFlip(p=AUGMENTATION["horizontal_flip_prob"]),
        transforms.ColorJitter(
            brightness=AUGMENTATION["brightness_jitter"],
            contrast=AUGMENTATION["contrast_jitter"],
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def get_val_test_transform() -> transforms.Compose:
    """
    Validation / test transform: only resize, tensorise, normalise.
    No augmentation — we want clean, reproducible evaluation.
    """
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


# ============================================================================
#  DataLoader Factory
# ============================================================================
def build_dataloaders(
    processed_root: Path = PROCESSED_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader, list]:
    """
    Build train / val / test DataLoaders from the pre-split folders.

    Returns
    -------
    train_loader, val_loader, test_loader, class_names
    """
    train_dir = processed_root / "train"
    val_dir   = processed_root / "val"
    test_dir  = processed_root / "test"

    for d in [train_dir, val_dir, test_dir]:
        if not d.is_dir():
            raise FileNotFoundError(
                f"Missing {d}.  Run data_preprocessing.py first to split the data."
            )

    train_ds = ChestXRayDataset(train_dir, transform=get_train_transform())
    val_ds   = ChestXRayDataset(val_dir,   transform=get_val_test_transform())
    test_ds  = ChestXRayDataset(test_dir,  transform=get_val_test_transform())

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(DEVICE == "cuda"),
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(DEVICE == "cuda"),
    )

    print(f"[INFO] Dataset loaded — Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    return train_loader, val_loader, test_loader, train_ds.classes
