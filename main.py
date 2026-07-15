"""
main.py — Single Entry Point
=============================
Run the full pipeline:

    python main.py                     # full pipeline (needs dataset)
    python main.py --mode preprocess   # only split data
    python main.py --mode train        # only train
    python main.py --mode evaluate     # only evaluate (needs checkpoint)

SYNTHETIC DEMO MODE (no dataset needed!):
    python main.py --synthetic_demo --epochs 5 --batch_size 16

    Uses randomly generated images so you can verify the full pipeline
    (train + eval + plots) works before downloading the ~4 GB dataset.
"""

import argparse
import sys
from pathlib import Path

# Allow running from the project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import DEVICE, BEST_MODEL_PATH, TRAINING_MODE, MODEL_NAME, NUM_CLASSES, FINETUNE_UNFREEZE_BLOCKS
from src.utils import set_seed
from src.data_preprocessing import run_preprocessing
from src.dataset import build_dataloaders
from src.model import build_model
from src.train import train
from src.evaluate import run_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="COVID-19 Detection from Chest X-Rays (ResNet-18)",
    )
    parser.add_argument(
        "--mode", type=str, default="all",
        choices=["preprocess", "train", "evaluate", "all"],
        help="Which stage(s) to run (default: all).",
    )
    parser.add_argument(
        "--synthetic_demo", action="store_true",
        help="Run full pipeline on random synthetic images (NO dataset download needed!)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override NUM_EPOCHS from config (useful for quick tests).",
    )
    parser.add_argument(
        "--batch_size", type=int, default=None,
        help="Override BATCH_SIZE from config.",
    )
    return parser.parse_args()


# ============================================================================
#  Synthetic demo helper
# ============================================================================
def _run_synthetic_demo(epochs_override: int = None, batch_override: int = None) -> None:
    """
    Full pipeline with synthetic random data — no dataset download needed.
    Great for smoke-testing the code on any machine in ~2 minutes.
    """
    import torch
    import numpy as np
    from torch.utils.data import TensorDataset, DataLoader
    from src.config import NUM_CLASSES, IMG_SIZE, MEAN, STD, CLASSES

    # Override config values via CLI
    from src import config as cfg
    if epochs_override is not None:
        cfg.NUM_EPOCHS = epochs_override
    if batch_override is not None:
        cfg.BATCH_SIZE = batch_override

    print("=" * 60)
    print("  🧪 SYNTHETIC DEMO MODE")
    print("  Using random images — no real dataset needed.")
    print(f"  Epochs: {cfg.NUM_EPOCHS} | Batch: {cfg.BATCH_SIZE} | Device: {DEVICE}")
    print("=" * 60)

    num_samples = {"train": 300, "val": 60, "test": 60}

    def make_loader(split: str):
        n = num_samples[split]
        # Random images: normalised so mean≈0, std≈1 (plausible for pre-norm input)
        images = torch.randn(n, 3, IMG_SIZE, IMG_SIZE)
        labels = torch.randint(0, NUM_CLASSES, (n,))
        ds = TensorDataset(images, labels)
        shuffle = (split == "train")
        return DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader("train")
    val_loader   = make_loader("val")
    test_loader  = make_loader("test")

    # Build model
    model = build_model(
        name=MODEL_NAME, num_classes=NUM_CLASSES,
        mode=TRAINING_MODE, unfreeze_blocks=FINETUNE_UNFREEZE_BLOCKS, pretrained=True,
    )
    model = model.to(DEVICE)

    # Train
    history = train(model, train_loader, val_loader)

    # Evaluate (Grad-CAM with random data is meaningless, so skip it)
    print("\n[INFO] Running evaluation on synthetic test set...")
    metrics = run_evaluation(model, test_loader, test_dataset=None)

    print("\n" + "=" * 60)
    print("  ✅ SYNTHETIC DEMO COMPLETE")
    print("  Check plots/ folder for outputs.")
    print("=" * 60)


# ============================================================================
#  Main
# ============================================================================
def main() -> None:
    args = parse_args()

    # -- Reproducibility --
    set_seed()

    # --------------- SYNTHETIC DEMO PATH ---------------
    if args.synthetic_demo:
        _run_synthetic_demo(epochs_override=args.epochs, batch_override=args.batch_size)
        return

    # --------------- NORMAL PATH ---------------
    print(f"\n{'#'*60}")
    print(f"#  COVID-19 Chest X-Ray Detection")
    print(f"#  Device: {DEVICE}")
    print(f"#  Model: {MODEL_NAME} | Mode: {TRAINING_MODE}")
    print(f"{'#'*60}\n")

    # Apply CLI overrides
    if args.epochs is not None:
        import src.config as cfg
        cfg.NUM_EPOCHS = args.epochs
        print(f"[INFO] Overriding NUM_EPOCHS → {args.epochs}")
    if args.batch_size is not None:
        import src.config as cfg
        cfg.BATCH_SIZE = args.batch_size
        print(f"[INFO] Overriding BATCH_SIZE → {args.batch_size}")

    # ==================================================================
    #  STAGE 1 — Preprocessing
    # ==================================================================
    if args.mode in ("preprocess", "all"):
        run_preprocessing()

    # ==================================================================
    #  STAGE 2 — Training
    # ==================================================================
    if args.mode in ("train", "all"):
        train_loader, val_loader, test_loader, class_names = build_dataloaders()

        model = build_model(
            name=MODEL_NAME, num_classes=NUM_CLASSES,
            mode=TRAINING_MODE, unfreeze_blocks=FINETUNE_UNFREEZE_BLOCKS, pretrained=True,
        )
        model = model.to(DEVICE)

        history = train(model, train_loader, val_loader)

    # ==================================================================
    #  STAGE 3 — Evaluation
    # ==================================================================
    if args.mode in ("evaluate", "all"):
        if args.mode == "evaluate":
            train_loader, val_loader, test_loader, class_names = build_dataloaders()

            model = build_model(
                name=MODEL_NAME, num_classes=NUM_CLASSES,
                mode=TRAINING_MODE, unfreeze_blocks=FINETUNE_UNFREEZE_BLOCKS, pretrained=True,
            )
            model = model.to(DEVICE)

        from src.dataset import ChestXRayDataset, get_val_test_transform
        from src.config import PROCESSED_DIR
        test_ds = ChestXRayDataset(
            PROCESSED_DIR / "test",
            transform=get_val_test_transform(),
        )

        metrics = run_evaluation(model, test_loader, test_dataset=test_ds)

    print(f"\n{'#'*60}")
    print(f"#  Pipeline complete!")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
