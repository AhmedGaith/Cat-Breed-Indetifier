"""Central project configuration.

Keeping paths and experiment constants in one place makes the notebooks,
scripts, and Streamlit app use exactly the same settings.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATASET_DIR = DATASET_DIR / "raw_merged"
MANIFEST_DIR = DATASET_DIR / "manifests"

FEATURES_DIR = PROJECT_ROOT / "features"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
RESULTS_DIR = OUTPUTS_DIR / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Image and MobileNetV2 settings
# ---------------------------------------------------------------------------
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
IMG_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3)

MOBILENET_WEIGHTS = "imagenet"
MOBILENET_INCLUDE_TOP = False
MOBILENET_POOLING = "avg"
FEATURE_DIM = 1280

# Configurable through an environment variable, e.g. BATCH_SIZE=16.
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
# The feature extractor will step down through these values if the GPU runs
# out of memory.
OOM_FALLBACK_BATCH_SIZES = (32, 16, 8, 4)

# Images smaller than this are flagged during the audit. They are not
# automatically deleted unless the user chooses to do so.
MIN_IMAGE_SIDE = 64
PHASH_HAMMING_THRESHOLD = 6
# Guard against pathological LSH buckets (for example, many nearly blank
# images collapsing into the same perceptual-hash band). Larger buckets are
# reported and skipped instead of causing quadratic runtime.
PHASH_MAX_BUCKET_SIZE = 500

# ---------------------------------------------------------------------------
# Dataset split
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Confirmed dataset policy: keep all 67 folder labels, even the very small
# ones, and document their split/evaluation limitations.
MIN_IMAGES_PER_CLASS = 1
RARE_CLASS_POLICY = "keep"  # "keep", "exclude", or "merge_other"

# Duplicate groups whose images have different labels are ambiguous. The whole
# group is removed instead of guessing a label.
CROSS_LABEL_DUPLICATE_POLICY = "drop_group"  # "drop_group" or "keep_majority"

# Tiny classes cannot fill all three splits. Classes with fewer than this many
# unique images are placed in the training split only (no validation or test
# support) and reported explicitly.
MIN_SPLIT_IMAGES_PER_CLASS = 3
# When a class has at least this many images, force at least one validation and
# one test image so per-class evaluation is possible.
MIN_EVAL_IMAGES_PER_CLASS = 4

# Exact RBF SVC is quadratic in the number of samples. The primary comparison
# therefore uses one common, class-capped training pool for all classifiers:
# every class contributes at most this many unique training images. With the
# verified split this yields 17,600 images from the training split and 18,594
# from train+validation for the final refit. Validation and test are always the
# full untouched splits.
PRIMARY_TRAIN_CAP_PER_CLASS = 500

# ---------------------------------------------------------------------------
# Model names used throughout the project
# ---------------------------------------------------------------------------
CLASSIFIER_NAMES = (
    "svm_rbf",
    "random_forest",
    "knn",
    "logistic_regression",
)

BEST_MODEL_PATH = MODELS_DIR / "best_classifier.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
FEATURE_METADATA_PATH = FEATURES_DIR / "metadata.json"


def ensure_project_dirs() -> None:
    """Create the project directories if they do not already exist."""
    for directory in (
        DATASET_DIR,
        RAW_DATASET_DIR,
        MANIFEST_DIR,
        FEATURES_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        RESULTS_DIR,
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_global_seeds(seed: int = SEED) -> None:
    """Seed Python, NumPy, and TensorFlow where available.

    TensorFlow is imported lazily so lightweight dataset-audit scripts do not
    pay the cost of importing TensorFlow.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    import numpy as np

    np.random.seed(seed)

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        # The dataset audit can run before TensorFlow is installed.
        pass


def split_ratios_valid() -> bool:
    """Return True when the configured train/validation/test ratios sum to 1."""
    return abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9
