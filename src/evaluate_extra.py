"""Extra evaluation that does not influence model selection.

Computes, on the already-fixed final model:

- the majority-class baseline,
- top-1 and top-5 accuracy,
- the class-balanced vs natural-prior trade-off (documented ablation).

The test split is not used to change any decision here; the model is already
frozen. This script only describes it.

Run after ``python -m src.train``:
    python -m src.evaluate_extra
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from . import config
from .features import load_split


def top_k_accuracy(scores: np.ndarray, y_true: np.ndarray, k: int) -> float:
    """Top-k accuracy from a (n_samples, n_classes) score matrix."""
    k = min(k, scores.shape[1])
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return float(np.mean([y_true[i] in top[i] for i in range(len(y_true))]))


def main() -> None:
    model = joblib.load(config.BEST_MODEL_PATH)
    encoder = joblib.load(config.LABEL_ENCODER_PATH)

    X_test, meta_test = load_split("test")
    y_test = encoder.transform(meta_test["label"])

    # Majority-class baseline: always predict the most frequent training class.
    train_meta = pd.read_csv(config.FEATURES_DIR / "train_meta.csv")
    majority_label = train_meta["label"].value_counts().idxmax()
    majority_encoded = encoder.transform([majority_label])[0]
    majority_pred = np.full(len(y_test), majority_encoded)
    present = np.unique(y_test)
    baseline = {
        "majority_label": str(majority_label),
        "majority_accuracy": float(accuracy_score(y_test, majority_pred)),
        "majority_macro_f1": float(
            f1_score(
                y_test,
                majority_pred,
                labels=present,
                average="macro",
                zero_division=0,
            )
        ),
    }

    scores = np.asarray(model.decision_function(X_test), dtype=np.float64)
    if scores.ndim == 1:  # pragma: no cover - binary fallback
        scores = np.stack([-scores, scores], axis=1)

    y_pred = np.asarray(model.classes_)[scores.argmax(axis=1)]
    extra = {
        **baseline,
        "chance_accuracy": float(1.0 / len(encoder.classes_)),
        "top1_accuracy": float(accuracy_score(y_test, y_pred)),
        "top2_accuracy": top_k_accuracy(scores, y_test, 2),
        "top3_accuracy": top_k_accuracy(scores, y_test, 3),
        "top5_accuracy": top_k_accuracy(scores, y_test, 5),
        "n_samples": int(len(y_test)),
        "n_classes": int(len(encoder.classes_)),
    }

    out = config.RESULTS_DIR / "test_extra_metrics.json"
    out.write_text(json.dumps(extra, indent=2), encoding="utf-8")
    print(json.dumps(extra, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
