"""
src/config.py — Centralised Configuration
=========================================
All hyperparameters, paths, and mode flags live here.
Change a value once and it propagates everywhere.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Root & Data Paths
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent          # covid-xray-project/
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "COVID-19_Radiography_Dataset"         # Kaggle download lands here
PROCESSED_DIR: Path = DATA_DIR / "processed"                      # train / val / test splits

# ---------------------------------------------------------------------------
# Dataset Classes
# ---------------------------------------------------------------------------
# We use 3 classes.  The 4th class "Lung_Opacity" is excluded because:
#   - It is a non-specific finding (can be caused by many conditions).
#   - Including it dilutes the clinical question: COVID vs pneumonia vs healthy.
#   - Keeping 3 classes makes the problem well-posed for triage-style screening.
CLASSES: list[str] = ["Normal", "Viral Pneumonia", "COVID"]

# ---------------------------------------------------------------------------
# Image Settings
# ---------------------------------------------------------------------------
IMG_SIZE: int = 224                     # ResNet input resolution
MEAN: list[float] = [0.485, 0.456, 0.406]   # ImageNet statistics
STD:  list[float] = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------------------
# Data Split Ratios (must sum to 1.0)
# ---------------------------------------------------------------------------
TRAIN_RATIO: float = 0.70
VAL_RATIO:   float = 0.15
TEST_RATIO:  float = 0.15

# ---------------------------------------------------------------------------
# Augmentation (training only)
# ---------------------------------------------------------------------------
AUGMENTATION: dict = {
    "rotation_degrees": 10,          # small random rotation (±10°)
    "horizontal_flip_prob": 0.5,     # X-rays are often symmetric; safe to flip
    "brightness_jitter": 0.1,        # slight brightness variation
    "contrast_jitter": 0.1,
}

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_NAME: str = "resnet18"          # change to "resnet50", "densenet121", etc.
PRETRAINED: bool = True               # always use ImageNet weights
NUM_CLASSES: int = len(CLASSES)

# Training mode: "feature_extraction"  or  "finetune"
#  - feature_extraction: freeze backbone, only train the new FC head.
#    Faster, less prone to overfitting on small data, but may underfit.
#  - finetune: unfreeze last block (or whole network) so the backbone
#    adapts to X-ray domain.  Higher accuracy potential but needs more
#    data / careful regularisation.
TRAINING_MODE: str = "finetune"

# For finetune mode: how many residual blocks from the *end* to unfreeze.
# ResNet-18 has 4 layers (layer1..layer4).  Setting this to 1 unfreezes
# only layer4; 4 unfreezes the entire backbone.
FINETUNE_UNFREEZE_BLOCKS: int = 2

# ---------------------------------------------------------------------------
# Training Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE: int = 32
NUM_EPOCHS: int = 50
LEARNING_RATE: float = 1e-4
WEIGHT_DECAY: float = 1e-4

# Optimizer & Scheduler
OPTIMIZER: str = "adam"                # "adam" or "sgd"
LR_SCHEDULER: str = "plateau"          # "plateau" or "step"
LR_SCHEDULE_STEP: int = 10             # used only for StepLR
LR_SCHEDULE_GAMMA: float = 0.1         # used only for StepLR
LR_PLATEAU_PATIENCE: int = 5
LR_PLATEAU_FACTOR: float = 0.5

# Early Stopping
EARLY_STOP_PATIENCE: int = 10          # epochs without val-loss improvement

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Output / Checkpoints
# ---------------------------------------------------------------------------
CHECKPOINT_DIR: Path = ROOT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)
BEST_MODEL_PATH: Path = CHECKPOINT_DIR / "best_model.pth"
PLOTS_DIR: Path = ROOT_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------
import torch
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
