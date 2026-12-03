"""Frozen MobileNetV2 feature extraction and caching.

MobileNetV2 is used exactly as imported: ImageNet weights, no top layer, global
average pooling, and **no training**. Each 224x224 RGB image becomes a
1280-dimensional float32 vector.

Run:
    python -m src.features               # train, val, test
    python -m src.features --split val
    python -m src.features --limit 8     # smoke test into a temporary folder
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _decode_image(path: str) -> "object":
    """Decode one JPEG and resize it to the model input size."""
    import tensorflow as tf

    image = tf.io.read_file(path)
    # decode_image detects the real format, so a mislabelled PNG cannot crash
    # the extraction run.
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(
        image,
        config.IMG_SIZE,
        method=tf.image.ResizeMethod.BILINEAR,
        antialias=True,
    )
    image = tf.cast(image, tf.float32)
    image.set_shape((*config.IMG_SIZE, 3))
    return image


def build_feature_extractor() -> "object":
    """Create the frozen MobileNetV2 feature extractor."""
    import tensorflow as tf
    from tensorflow.keras import applications, layers

    base = applications.MobileNetV2(
        weights=config.MOBILENET_WEIGHTS,
        include_top=config.MOBILENET_INCLUDE_TOP,
        pooling=config.MOBILENET_POOLING,
        input_shape=config.IMG_SHAPE,
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=config.IMG_SHAPE, name="image")
    # preprocess_input expects pixel values in [0, 255] and scales to [-1, 1].
    x = applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    model = tf.keras.Model(inputs, x, name="frozen_mobilenetv2_features")
    return model


def _gpu_names() -> list[str]:
    try:
        import tensorflow as tf

        return [device.name for device in tf.config.list_physical_devices("GPU")]
    except Exception:  # pragma: no cover - TensorFlow missing
        return []


def extract_split(
    model: "object",
    manifest: pd.DataFrame,
    split: str,
    batch_size: int = config.BATCH_SIZE,
    limit: int | None = None,
) -> tuple[np.ndarray, float]:
    """Extract features for one split in manifest order."""
    import tensorflow as tf

    paths = manifest["image_path"].astype(str).tolist()
    if limit is not None:
        paths = paths[:limit]

    dataset = tf.data.Dataset.from_tensor_slices(paths)
    dataset = dataset.map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    features = np.empty((len(paths), config.FEATURE_DIM), dtype=np.float32)
    written = 0
    start = time.perf_counter()
    last_report = start

    for batch in dataset:
        output = model(batch, training=False).numpy().astype(np.float32, copy=False)
        features[written : written + len(output)] = output
        written += len(output)

        now = time.perf_counter()
        if now - last_report >= 10:
            rate = written / max(now - start, 1e-9)
            print(
                f"  {split}: {written:,}/{len(paths):,} images "
                f"({rate:,.1f} img/s)",
                flush=True,
            )
            last_report = now

    elapsed = time.perf_counter() - start
    if written != len(paths):  # pragma: no cover - defensive
        raise RuntimeError(f"Extracted {written} rows but expected {len(paths)}")
    return features, elapsed


def save_split(
    features: np.ndarray,
    manifest: pd.DataFrame,
    split: str,
    features_dir: Path,
    limit: int | None = None,
) -> None:
    features_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest.reset_index(drop=True)
    if limit is not None:
        manifest = manifest.iloc[:limit].reset_index(drop=True)

    np.save(features_dir / f"{split}_features.npy", features)
    manifest.to_csv(features_dir / f"{split}_meta.csv", index=False)
    print(
        f"Saved {split}: features {features.shape} "
        f"({features.nbytes / 1e6:,.0f} MB), meta {len(manifest):,} rows",
        flush=True,
    )


def run_extraction(
    manifest_dir: Path = config.MANIFEST_DIR,
    features_dir: Path = config.FEATURES_DIR,
    splits: tuple[str, ...] = ("train", "val", "test"),
    batch_size: int = config.BATCH_SIZE,
    limit: int | None = None,
) -> dict:
    import keras
    import tensorflow as tf

    config.set_global_seeds(config.SEED)
    features_dir.mkdir(parents=True, exist_ok=True)

    model = build_feature_extractor()
    model.trainable = False

    records = {}
    for split in splits:
        manifest_path = manifest_dir / "splits" / f"{split}.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} is missing. Run `python -m src.prepare` first."
            )
        manifest = pd.read_csv(
            manifest_path,
            dtype={"group_id": str, "duplicate_group": str},
            low_memory=False,
        )
        print(f"Extracting {split}: {len(manifest):,} images", flush=True)
        features, elapsed = extract_split(
            model,
            manifest,
            split,
            batch_size=batch_size,
            limit=limit,
        )
        save_split(features, manifest, split, features_dir, limit=limit)
        records[split] = {
            "images": int(len(features)),
            "seconds": round(elapsed, 2),
            "images_per_second": round(len(features) / max(elapsed, 1e-9), 2),
        }

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "gpus": _gpu_names(),
        "model": {
            "architecture": "MobileNetV2",
            "weights": config.MOBILENET_WEIGHTS,
            "include_top": config.MOBILENET_INCLUDE_TOP,
            "pooling": config.MOBILENET_POOLING,
            "input_shape": list(config.IMG_SHAPE),
            "feature_dim": config.FEATURE_DIM,
            "trainable": False,
            "preprocessing": "mobilenet_v2.preprocess_input ([0,255] -> [-1,1])",
        },
        "batch_size": batch_size,
        "limit": limit,
        "splits": records,
    }
    metadata_path = features_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {metadata_path}")
    return metadata


def load_split(
    split: str,
    features_dir: Path = config.FEATURES_DIR,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load cached features and the aligned metadata for one split."""
    features = np.load(features_dir / f"{split}_features.npy")
    meta = pd.read_csv(
        features_dir / f"{split}_meta.csv",
        dtype={"group_id": str, "duplicate_group": str},
        low_memory=False,
    )
    if len(features) != len(meta):
        raise RuntimeError(
            f"{split}: {len(features)} feature rows but {len(meta)} metadata rows."
        )
    return features, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="all",
    )
    parser.add_argument("--manifest-dir", type=Path, default=config.MANIFEST_DIR)
    parser.add_argument("--features-dir", type=Path, default=config.FEATURES_DIR)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N images per split (smoke test).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = ("train", "val", "test") if args.split == "all" else (args.split,)
    metadata = run_extraction(
        manifest_dir=args.manifest_dir,
        features_dir=args.features_dir,
        splits=splits,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
