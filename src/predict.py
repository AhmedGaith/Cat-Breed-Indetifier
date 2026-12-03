"""Predict a cat breed from an image path or uploaded image bytes.

Example:
    python -m src.predict path/to/cat.jpg --top-k 5
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import config


@lru_cache(maxsize=1)
def _load_artifacts() -> tuple[Any, Any, Any]:
    import joblib
    import tensorflow as tf

    from .features import build_feature_extractor

    model = joblib.load(config.BEST_MODEL_PATH)
    encoder = joblib.load(config.LABEL_ENCODER_PATH)
    extractor = build_feature_extractor()
    extractor.trainable = False
    return model, encoder, extractor


@lru_cache(maxsize=1)
def _model_classes() -> np.ndarray:
    model, _, _ = _load_artifacts()
    return np.asarray(model.classes_)


def _decode_image(path: Path) -> "object":
    import tensorflow as tf

    raw = tf.io.read_file(str(path))
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(
        image,
        config.IMG_SIZE,
        method=tf.image.ResizeMethod.BILINEAR,
        antialias=True,
    )
    image = tf.cast(image, tf.float32)
    image.set_shape((*config.IMG_SIZE, 3))
    return image


def _scores(model: Any, features: np.ndarray) -> np.ndarray:
    """Return a 1-D score vector aligned with the classifier's classes."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features))[0]

    scores = np.asarray(model.decision_function(features), dtype=np.float64)
    if scores.ndim == 1:  # binary fallback, not used by this project
        scores = np.stack([-scores, scores], axis=1)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return (exp / exp.sum(axis=1, keepdims=True))[0]


def predict_cat_breed(
    image_path: str | Path,
    top_k: int = 5,
) -> dict[str, Any]:
    """Return the predicted breed and the top-k scored alternatives.

    Scores are probabilities for probabilistic classifiers and a softmax of
    the SVM decision function for the SVM. Treat them as relative confidence,
    not calibrated probabilities.
    """
    model, encoder, extractor = _load_artifacts()
    classes = _model_classes()

    image = _decode_image(Path(image_path))
    batch = np.expand_dims(image.numpy(), axis=0)
    features = extractor(batch, training=False).numpy().astype(np.float32, copy=False)
    scores = _scores(model, features)

    # Map classifier column positions back to LabelEncoder class indices.
    encoded_classes = classes.astype(int)
    order = np.argsort(-scores)[: max(1, top_k)]
    top = [
        {
            "breed": str(encoder.inverse_transform([encoded_classes[index]])[0]),
            "score": float(scores[index]),
        }
        for index in order
    ]

    return {
        "image_path": str(image_path),
        "predicted_breed": top[0]["breed"],
        "confidence": top[0]["score"],
        "top_k": top,
    }


def predict_bytes(image_bytes: bytes, suffix: str = ".jpg", top_k: int = 5) -> dict[str, Any]:
    """Predict from raw bytes (used by the Streamlit app)."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as handle:
        handle.write(image_bytes)
        handle.flush()
        return predict_cat_breed(handle.name, top_k=top_k)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="+", help="Image path(s).")
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for image_path in args.image:
        print(json.dumps(predict_cat_breed(image_path, top_k=args.top_k), indent=2))


if __name__ == "__main__":
    main()
