"""Train, select, and evaluate the four scikit-learn classifiers.

Protocol
--------
1. Load the cached 1280-D MobileNetV2 features for train/val/test.
2. Build one common training pool: at most ``PRIMARY_TRAIN_CAP_PER_CLASS``
   images per class, sampled with the project seed.
3. For every classifier, fit a small predefined grid on that pool and score it
   on the validation split. Pick the best configuration by macro-F1.
4. Pick the overall best classifier by validation macro-F1.
5. Retrain that classifier on the same capped pool drawn from train+val and
   evaluate it exactly once on test.

The test split is never used for any decision before step 5.

Run:
    python -m src.train
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from . import config
from .features import load_split


# Small, deliberately bounded grids so a full run stays practical on a laptop.
CLASSIFIER_GRIDS: dict[str, list[dict[str, Any]]] = {
    "svm_rbf": [
        {"C": 1.0},
        {"C": 10.0},
    ],
    "random_forest": [
        {"n_estimators": 300, "max_depth": None},
        {"n_estimators": 300, "max_depth": 30},
    ],
    "knn": [
        {"n_neighbors": 5},
        {"n_neighbors": 15},
    ],
    "logistic_regression": [
        {"C": 1.0},
        {"C": 10.0},
    ],
}


def build_model(
    name: str,
    params: dict[str, Any],
    seed: int = config.SEED,
) -> Any:
    """Create one classifier, with scaling where it helps."""
    if name == "svm_rbf":
        classifier = SVC(
            kernel="rbf",
            C=params["C"],
            gamma="scale",
            cache_size=1024,
            random_state=seed,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", classifier)])

    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )

    if name == "knn":
        # Cosine distance works well on average-pooled deep features.
        return KNeighborsClassifier(
            n_neighbors=params["n_neighbors"],
            metric="cosine",
            weights="distance",
            n_jobs=-1,
        )

    if name == "logistic_regression":
        classifier = LogisticRegression(
            C=params["C"],
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", classifier)])

    raise ValueError(f"Unknown classifier: {name}")


def cap_per_class(
    labels: np.ndarray,
    cap: int,
    seed: int,
) -> np.ndarray:
    """Return positional indices of a class-capped, seeded subsample."""
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        if len(indices) > cap:
            indices = rng.choice(indices, size=cap, replace=False)
        selected.append(np.sort(indices))
    return np.concatenate(selected)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Metrics over the classes actually present in y_true."""
    present = np.unique(y_true)
    present_names = [class_names[int(index)] for index in present]
    return {
        "n_samples": int(len(y_true)),
        "n_classes_present": int(len(present)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(
                y_true, y_pred, labels=present, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
        ),
        "weighted_precision": float(
            precision_score(
                y_true, y_pred, labels=present, average="weighted", zero_division=0
            )
        ),
        "weighted_recall": float(
            recall_score(
                y_true, y_pred, labels=present, average="weighted", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)
        ),
        "classes_present": present_names,
    }


def confidence_scores(model: Any, features: np.ndarray) -> np.ndarray:
    """Best-effort top-1 confidence (probability or softmax of SVM scores)."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        return probabilities.max(axis=1)

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(features), dtype=np.float64)
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return (exp / exp.sum(axis=1, keepdims=True)).max(axis=1)

    return np.full(len(features), np.nan)


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    results_dir: Path,
    figures_dir: Path,
) -> np.ndarray:
    labels = np.arange(len(class_names))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    np.save(results_dir / "test_confusion_matrix.npy", matrix)

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(16, 14))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Test confusion matrix (row-normalized)")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figures_dir / "test_confusion_matrix.png", dpi=200)
    plt.close(fig)
    return matrix


def write_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    results_dir: Path,
) -> pd.DataFrame:
    present = np.unique(y_true)
    report = classification_report(
        y_true,
        y_pred,
        labels=present,
        target_names=[class_names[int(index)] for index in present],
        output_dict=True,
        zero_division=0,
    )
    frame = pd.DataFrame(report).T
    frame.to_csv(results_dir / "test_classification_report.csv")
    return frame


def plot_comparison(best_rows: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    ordered = best_rows.sort_values("macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(len(ordered))
    width = 0.38
    ax.barh(
        positions - width / 2,
        ordered["accuracy"],
        height=width,
        label="accuracy",
        color="#4C72B0",
    )
    ax.barh(
        positions + width / 2,
        ordered["macro_f1"],
        height=width,
        label="macro F1",
        color="#DD8452",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(ordered["classifier"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score on validation split")
    ax.set_title("Classifier comparison (best configuration per classifier)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "classifier_comparison.png", dpi=150)
    plt.close(fig)


def run_training(
    features_dir: Path = config.FEATURES_DIR,
    results_dir: Path = config.RESULTS_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    models_dir: Path = config.MODELS_DIR,
    cap: int = config.PRIMARY_TRAIN_CAP_PER_CLASS,
    classifier_names: tuple[str, ...] = config.CLASSIFIER_NAMES,
    seed: int = config.SEED,
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    x_train, train_meta = load_split("train", features_dir)
    x_val, val_meta = load_split("val", features_dir)
    x_test, test_meta = load_split("test", features_dir)

    encoder = LabelEncoder()
    encoder.fit(
        np.concatenate(
            [
                train_meta["label"].to_numpy(),
                val_meta["label"].to_numpy(),
                test_meta["label"].to_numpy(),
            ]
        )
    )
    class_names = encoder.classes_.tolist()

    y_train = encoder.transform(train_meta["label"].to_numpy())
    y_val = encoder.transform(val_meta["label"].to_numpy())
    y_test = encoder.transform(test_meta["label"].to_numpy())

    pool_indices = cap_per_class(y_train, cap=cap, seed=seed)
    x_pool = x_train[pool_indices]
    y_pool = y_train[pool_indices]
    print(
        f"Common training pool: {len(pool_indices):,} images, "
        f"{len(np.unique(y_pool))} classes, cap={cap}/class",
        flush=True,
    )

    all_rows: list[dict[str, Any]] = []
    best_per_classifier: dict[str, dict[str, Any]] = {}
    best_estimators: dict[str, Any] = {}

    for name in classifier_names:
        print(f"\n=== {name} ===", flush=True)
        best_row: dict[str, Any] | None = None
        best_estimator: Any = None

        for params in CLASSIFIER_GRIDS[name]:
            label = f"{name} {params}"
            print(f"Fitting {label}", flush=True)
            model = build_model(name, params, seed=seed)

            start = time.perf_counter()
            model.fit(x_pool, y_pool)
            train_seconds = time.perf_counter() - start

            start = time.perf_counter()
            predictions = model.predict(x_val)
            predict_seconds = time.perf_counter() - start

            metrics = compute_metrics(y_val, predictions, class_names)
            row = {
                "classifier": name,
                "params": json.dumps(params),
                "train_seconds": round(train_seconds, 2),
                "predict_seconds": round(predict_seconds, 2),
                **{key: value for key, value in metrics.items() if key != "classes_present"},
            }
            all_rows.append(row)
            print(
                f"  accuracy={row['accuracy']:.4f} macro_f1={row['macro_f1']:.4f} "
                f"weighted_f1={row['weighted_f1']:.4f} "
                f"train={row['train_seconds']}s predict={row['predict_seconds']}s",
                flush=True,
            )

            if best_row is None or row["macro_f1"] > best_row["macro_f1"]:
                best_row = row
                best_estimator = model

        best_per_classifier[name] = best_row
        best_estimators[name] = best_estimator
        print(f"Best {name}: {best_row['params']} (macro F1 {best_row['macro_f1']:.4f})")

    rows_frame = pd.DataFrame(all_rows)
    rows_frame.to_csv(results_dir / "validation_grid_results.csv", index=False)

    best_rows = pd.DataFrame(best_per_classifier.values())
    best_rows.to_csv(results_dir / "validation_results.csv", index=False)
    plot_comparison(best_rows, figures_dir)

    # Overall winner is selected on validation only.
    overall = max(best_per_classifier.values(), key=lambda row: row["macro_f1"])
    winner_name = overall["classifier"]
    winner_params = json.loads(overall["params"])
    winner_model = best_estimators[winner_name]
    print(
        f"\nSelected classifier: {winner_name} {winner_params} "
        f"(validation macro F1 {overall['macro_f1']:.4f})",
        flush=True,
    )

    # Retrain the winner on train + validation, using the same class cap.
    x_final = np.concatenate([x_train, x_val])
    y_final = np.concatenate([y_train, y_val])
    final_indices = cap_per_class(y_final, cap=cap, seed=seed)
    x_final = x_final[final_indices]
    y_final = y_final[final_indices]
    print(
        f"Final training pool (train+val): {len(final_indices):,} images",
        flush=True,
    )

    final_model = build_model(winner_name, winner_params, seed=seed)
    start = time.perf_counter()
    final_model.fit(x_final, y_final)
    final_train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = final_model.predict(x_test)
    final_predict_seconds = time.perf_counter() - start

    test_metrics = compute_metrics(y_test, y_pred, class_names)
    test_metrics["train_seconds"] = round(final_train_seconds, 2)
    test_metrics["predict_seconds"] = round(final_predict_seconds, 2)
    test_metrics["classifier"] = winner_name
    test_metrics["params"] = winner_params
    test_metrics["train_pool_size"] = int(len(final_indices))

    report = write_report(y_test, y_pred, class_names, results_dir)
    save_confusion_matrix(y_test, y_pred, class_names, results_dir, figures_dir)

    predictions_frame = test_meta[["image_path", "label"]].copy()
    predictions_frame["predicted_label"] = encoder.inverse_transform(y_pred)
    predictions_frame["confidence"] = confidence_scores(final_model, x_test)
    predictions_frame["correct"] = (
        predictions_frame["label"] == predictions_frame["predicted_label"]
    )
    predictions_frame.to_csv(results_dir / "test_predictions.csv", index=False)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "cap_per_class": cap,
        "common_pool_size": int(len(pool_indices)),
        "n_classes": len(class_names),
        "validation_results": best_per_classifier,
        "selected_classifier": winner_name,
        "selected_params": winner_params,
        "final_train_pool_size": int(len(final_indices)),
        "test_metrics": test_metrics,
        "test_classification_report_accuracy": float(report.loc["accuracy", "f1-score"]),
    }
    (results_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8"
    )

    joblib.dump(final_model, models_dir / "best_classifier.joblib")
    joblib.dump(encoder, models_dir / "label_encoder.joblib")
    (models_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "classifier": winner_name,
                "params": winner_params,
                "cap_per_class": cap,
                "validation_macro_f1": overall["macro_f1"],
                "test_metrics": test_metrics,
                "feature_dim": config.FEATURE_DIM,
                "class_names": class_names,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\nTest metrics (single evaluation):")
    for key in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "train_seconds",
        "predict_seconds",
    ):
        print(f"  {key}: {test_metrics[key]}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=config.FEATURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=config.FIGURES_DIR)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--cap", type=int, default=config.PRIMARY_TRAIN_CAP_PER_CLASS)
    parser.add_argument(
        "--classifiers",
        nargs="+",
        choices=config.CLASSIFIER_NAMES,
        default=list(config.CLASSIFIER_NAMES),
    )
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_training(
        features_dir=args.features_dir,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        models_dir=args.models_dir,
        cap=args.cap,
        classifier_names=tuple(args.classifiers),
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
