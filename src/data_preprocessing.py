"""
src/data_preprocessing.py — Dataset Download, Organisation & Splitting
======================================================================
Covers two major steps:

  1.  Download the COVID-19 Radiography Database from Kaggle (via API)
      and verify its structure.
  2.  Split the raw images into train / val / test folders using
      stratified sampling, preserving the original class distribution
      in each split.

Expected raw folder layout (after Kaggle download + unzip):

    data/COVID-19_Radiography_Dataset/
        COVID/
        Normal/
        Viral Pneumonia/
        Lung_Opacity/            ← we exclude this class
        COVID.metadata.xlsx
        Lung_Opacity.metadata.xlsx
        Normal.metadata.xlsx
        Viral Pneumonia.metadata.xlsx
        README.md.txt
"""

import shutil
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import (
    RAW_DIR, PROCESSED_DIR, CLASSES,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED,
)


# ============================================================================
#  Step 1 — Kaggle Download Instructions
# ============================================================================
KAGGLE_DOWNLOAD_INSTRUCTIONS = """
==========================================================
  📥  HOW TO DOWNLOAD THE DATASET
==========================================================

The project uses the *COVID-19 Radiography Database* by
Tawsifur Rahman et al., hosted on Kaggle:

    https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

1.  Install the Kaggle CLI:
        pip install kaggle

2.  Get your API key from:
        https://www.kaggle.com/settings/account
    Place the downloaded `kaggle.json` at:
        ~/.kaggle/kaggle.json
    (Linux / Mac) or %USERPROFILE%\\.kaggle\\kaggle.json (Windows).

3.  Run the download command:
        kaggle datasets download -d tawsifurrahman/covid19-radiography-database \\
            -p data/ --unzip

    This produces:
        data/COVID-19_Radiography_Dataset/
            COVID/            ← COVID-19 positive X-rays
            Normal/           ← healthy lungs
            Viral Pneumonia/  ← non-COVID viral pneumonia
            Lung_Opacity/     ← non-COVID lung opacities (EXCLUDED)

4.  After unzipping, run this script:
        python src/data_preprocessing.py

    It will read from `data/COVID-19_Radiography_Dataset/` and create
    `data/processed/train/`, `data/processed/val/`, `data/processed/test/`.

==========================================================
"""


# ============================================================================
#  Step 2 — Verify Raw Data
# ============================================================================
def verify_raw_structure() -> bool:
    """
    Check that the required class sub-folders exist under RAW_DIR.
    Prints helpful messages if something is missing.

    Returns
    -------
    bool — True if all 3 required class folders are present.
    """
    if not RAW_DIR.is_dir():
        print(KAGGLE_DOWNLOAD_INSTRUCTIONS)
        return False

    missing = []
    for cls in CLASSES:
        cls_dir = RAW_DIR / cls
        if not cls_dir.is_dir():
            missing.append(cls)
        else:
            n = len(list(cls_dir.glob("*.png")))
            print(f"  ✓  {cls}:  {n} images")

    if missing:
        print(f"\n[ERROR] Missing class folders: {missing}")
        print(KAGGLE_DOWNLOAD_INSTRUCTIONS)
        return False

    # Warn about Lung_Opacity (we deliberately skip it)
    lo_dir = RAW_DIR / "Lung_Opacity"
    if lo_dir.is_dir():
        n_lo = len(list(lo_dir.glob("*.png")))
        print(f"  ✕  Lung_Opacity: {n_lo} images — will be EXCLUDED "
              f"(non-specific finding, not needed for 3-class task)")

    print("[INFO] Raw dataset structure verified ✓")
    return True


# ============================================================================
#  Step 3 — Stratified Split
# ============================================================================
def _collect_files() -> Tuple[List[Path], List[int]]:
    """
    Walk through RAW_DIR for the 3 chosen classes and return
    (file_paths, labels) where labels are 0, 1, 2.
    """
    all_files: List[Path] = []
    all_labels: List[int] = []
    for label_idx, cls in enumerate(CLASSES):
        cls_dir = RAW_DIR / cls
        if not cls_dir.is_dir():
            continue
        pngs = sorted(cls_dir.glob("*.png"))  # sort for deterministic order
        all_files.extend(pngs)
        all_labels.extend([label_idx] * len(pngs))
    return all_files, all_labels


def split_and_copy() -> None:
    """
    Perform a stratified 70/15/15 split and copy images to
    PROCESSED_DIR/{train,val,test}/{class_name}/.
    """
    files, labels = _collect_files()
    print(f"\n[INFO] Total images across 3 classes: {len(files)}")

    # ---------- First split: train+val  vs  test ----------
    # We use train_test_split twice to get three sets.
    train_val_files, test_files, train_val_labels, test_labels = train_test_split(
        files, labels,
        test_size=TEST_RATIO,
        stratify=labels,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    # ---------- Second split: train  vs  val ----------
    # Adjust val_ratio relative to the train_val portion
    relative_val_ratio = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_files, val_files, train_labels, val_labels = train_test_split(
        train_val_files, train_val_labels,
        test_size=relative_val_ratio,
        stratify=train_val_labels,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    print(f"  Train: {len(train_files)}  |  Val: {len(val_files)}  |  Test: {len(test_files)}")

    # ---------- Copy files to processed/ ----------
    # Clean out previous split
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    splits = [
        ("train", train_files, train_labels),
        ("val",   val_files,   val_labels),
        ("test",  test_files,  test_labels),
    ]

    for split_name, split_files, split_labels in splits:
        for file_path, label_idx in tqdm(
            zip(split_files, split_labels),
            total=len(split_files),
            desc=f"  Copying → {split_name}",
        ):
            class_name = CLASSES[label_idx]
            dest_dir = PROCESSED_DIR / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, dest_dir / file_path.name)

    print("[INFO] Stratified split complete ✓")
    print(f"  Processed data at: {PROCESSED_DIR}")


# ============================================================================
#  Step 4 — Main Entry Point
# ============================================================================
def run_preprocessing() -> None:
    """
    Verify raw data exists, then split into train/val/test.
    Call this from main.py or standalone.
    """
    print("=" * 60)
    print("  DATA PREPROCESSING")
    print("=" * 60)
    if not verify_raw_structure():
        return
    split_and_copy()


# Allow standalone execution
if __name__ == "__main__":
    run_preprocessing()
