"""Before/after figures: 67-class failure vs the merged six-class model.

Reads the preserved 67-class results under ``archive/67class`` and the current
six-class results under ``outputs``, then writes presentation figures to
``outputs/figures`` and a small machine-readable summary to
``outputs/results``.

    python -m src.compare_experiments
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

OLD_RUN = config.PROJECT_ROOT / "archive" / "67class"
OLD_RESULTS = OLD_RUN / "outputs" / "results"
OLD_MANIFESTS = OLD_RUN / "manifests"

OLD = "#C0504D"  # muted red: 67-class model
NEW = "#2E8B7A"  # teal: six-class model
NEUTRAL = "#8A8F98"
GRID = "#E3E6EB"
INK = "#1F2933"

SHARED = {
    "American Shorthair": "american_shorthair",
    "Bengal": "bengal",
    "Maine Coon": "maine_coon",
    "Ragdoll": "ragdoll",
    "Scottish Fold": "scottish_fold",
    "Sphynx - Hairless Cat": "sphinx",
}
PRETTY = {
    "american_shorthair": "American Shorthair",
    "bengal": "Bengal",
    "maine_coon": "Maine Coon",
    "ragdoll": "Ragdoll",
    "scottish_fold": "Scottish Fold",
    "sphinx": "Sphynx",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11.5,
            "axes.titlesize": 13.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#B8BEC7",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.9,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "xtick.color": "#4A5563",
            "ytick.color": "#4A5563",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path} (+ .pdf)")


def _load_report(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0)
    averages = {"accuracy", "macro avg", "weighted avg"}
    return frame.loc[[name for name in frame.index if name not in averages]]


def _load_sizes(path: Path) -> pd.Series:
    summary = json.loads(path.read_text(encoding="utf-8"))
    counts = summary["per_class_counts"]
    return pd.Series({name: row["total"] for name, row in counts.items()}).sort_values(
        ascending=False
    )


def _dataset() -> dict:
    old_metrics = json.loads((OLD_RESULTS / "test_metrics.json").read_text())
    old_extra = json.loads((OLD_RESULTS / "test_extra_metrics.json").read_text())
    new_metrics = json.loads(
        (config.RESULTS_DIR / "test_metrics.json").read_text(encoding="utf-8")
    )
    new_extra = json.loads(
        (config.RESULTS_DIR / "test_extra_metrics.json").read_text(encoding="utf-8")
    )
    old_report = _load_report(OLD_RESULTS / "test_classification_report.csv")
    new_report = _load_report(config.RESULTS_DIR / "test_classification_report.csv")
    old_audit = json.loads((OLD_MANIFESTS / "audit_summary.json").read_text())
    old_sizes = _load_sizes(OLD_MANIFESTS / "split_summary.json")
    new_sizes = _load_sizes(config.MANIFEST_DIR / "split_summary.json")

    shared_rows = []
    for old_name, new_name in SHARED.items():
        shared_rows.append(
            {
                "breed": PRETTY[new_name],
                "old_f1": float(old_report.loc[old_name, "f1-score"]),
                "old_support": int(old_report.loc[old_name, "support"]),
                "new_f1": float(new_report.loc[new_name, "f1-score"]),
                "new_support": int(new_report.loc[new_name, "support"]),
            }
        )
    shared_rows.sort(key=lambda row: row["new_f1"])

    return {
        "old_metrics": old_metrics,
        "old_extra": old_extra,
        "new_metrics": new_metrics,
        "new_extra": new_extra,
        "old_report": old_report,
        "new_report": new_report,
        "old_audit": old_audit,
        "old_sizes": old_sizes,
        "new_sizes": new_sizes,
        "shared": shared_rows,
    }


def _metric_values(data: dict) -> list[tuple[str, float, float]]:
    old, new = data["old_metrics"], data["new_metrics"]
    return [
        ("Accuracy", old["accuracy"], new["accuracy"]),
        ("Macro precision", old["macro_precision"], new["macro_precision"]),
        ("Macro recall", old["macro_recall"], new["macro_recall"]),
        ("Macro F1", old["macro_f1"], new["macro_f1"]),
        ("Weighted F1", old["weighted_f1"], new["weighted_f1"]),
    ]


def plot_problem_diagnosis(data: dict, out_dir: Path) -> None:
    old_f1 = data["old_report"]["f1-score"].sort_values(ascending=False).to_numpy()
    old_support = data["old_report"]["support"].to_numpy()
    old_extra = data["old_extra"]
    n_zero = int((old_f1 == 0).sum())
    median_f1 = float(np.median(old_f1))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), constrained_layout=True)
    fig.suptitle(
        "Why the 67-class model failed",
        x=0.01,
        y=1.07,
        ha="left",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.01,
        1.005,
        f"Test split: {int(old_extra['n_samples']):,} images · "
        f"{int(old_extra['n_classes'])} classes · frozen MobileNetV2 + RBF SVM",
        fontsize=10.5,
        color=NEUTRAL,
    )

    # (a) per-class F1 collapse
    ax = axes[0]
    ranks = np.arange(1, len(old_f1) + 1)
    colors = [OLD if value == 0 else "#9AA6B2" for value in old_f1]
    ax.bar(ranks, old_f1, color=colors, width=0.85)
    ax.axhline(median_f1, color=INK, linestyle="--", linewidth=1.2)
    ax.text(
        len(old_f1) * 0.99,
        median_f1 + 0.035,
        f"median {median_f1:.2f}",
        ha="right",
        fontsize=10,
        color=INK,
    )
    ax.annotate(
        f"{n_zero} classes\nF1 = 0",
        xy=(len(old_f1) * 0.78, 0.012),
        xytext=(len(old_f1) * 0.62, 0.30),
        arrowprops={"arrowstyle": "->", "color": OLD, "lw": 1.3},
        fontsize=10.5,
        color=OLD,
        fontweight="bold",
    )
    ax.set_ylim(0, 1)
    ax.set_xlim(0, len(old_f1) + 1)
    ax.set_xlabel("Classes ranked by test F1")
    ax.set_ylabel("Per-class F1")
    ax.set_title("Most classes were never learned")

    # (b) accuracy propped up by the majority class
    ax = axes[1]
    groups = ["Accuracy", "Macro F1"]
    chance = [
        old_extra["chance_accuracy"],
        1.0 / int(old_extra["n_classes"]),
    ]
    majority = [old_extra["majority_accuracy"], old_extra["majority_macro_f1"]]
    model = [data["old_metrics"]["accuracy"], data["old_metrics"]["macro_f1"]]
    y = np.arange(len(groups))
    height = 0.24
    for offset, values, color, label in (
        (-height, chance, "#C9CED6", "Chance"),
        (0.0, majority, "#E8B04B", "Majority class"),
        (height, model, OLD, "67-class SVM"),
    ):
        bars = ax.barh(y + offset, values, height=height, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(
                value + 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{value * 100:.1f}%",
                va="center",
                fontsize=10,
                color=INK,
            )
    ax.set_yticks(y, groups)
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("Score")
    ax.set_title("Accuracy hides the failure")
    ax.legend(loc="lower right", fontsize=9.5)
    ax.annotate(
        "majority beats\nthe model",
        xy=(old_extra["majority_accuracy"], y[0]),
        xytext=(0.44, 0.55),
        arrowprops={"arrowstyle": "->", "color": "#B07A1E", "lw": 1.2},
        fontsize=10,
        color="#8A5F12",
    )

    # (c) class-size imbalance, both datasets
    ax = axes[2]
    for sizes, color, label, marker in (
        (data["old_sizes"], OLD, "67-class dataset", "o"),
        (data["new_sizes"], NEW, "6-class merged", "s"),
    ):
        x = np.linspace(0, 100, len(sizes))
        ax.plot(x, sizes.to_numpy(), color=color, marker=marker, markersize=3.5, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Share of classes (%)")
    ax.set_ylabel("Images per class (log)")
    ax.set_title("Extreme imbalance became manageable")
    ax.legend(loc="upper right", fontsize=9.5)
    old_ratio = data["old_sizes"].max() / data["old_sizes"].min()
    new_ratio = data["new_sizes"].max() / data["new_sizes"].min()
    ax.text(
        0.03,
        0.06,
        f"largest:smallest\n67-class  {old_ratio:,.0f}:1\nmerged     {new_ratio:.1f}:1",
        transform=ax.transAxes,
        fontsize=10,
        color=INK,
        family="monospace",
        bbox={"facecolor": "white", "edgecolor": GRID, "boxstyle": "round,pad=0.45"},
    )

    _save(fig, out_dir / "67class_problem_diagnosis.png")


def plot_before_after(data: dict, out_dir: Path) -> None:
    rows = _metric_values(data)
    labels = [row[0] for row in rows]
    old = np.array([row[1] for row in rows])
    new = np.array([row[2] for row in rows])

    fig, ax = plt.subplots(figsize=(11.5, 6.3), constrained_layout=True)
    y = np.arange(len(labels))
    height = 0.34
    bars_old = ax.barh(y - height / 2, old, height, color=OLD, label="67 classes")
    bars_new = ax.barh(y + height / 2, new, height, color=NEW, label="6 classes (merged)")
    for bars, values in ((bars_old, old), (bars_new, new)):
        for bar, value in zip(bars, values):
            ax.text(
                value + 0.008,
                bar.get_y() + bar.get_height() / 2,
                f"{value * 100:.1f}%",
                va="center",
                fontsize=10.5,
                color=INK,
            )
    for i, (before, after) in enumerate(zip(old, new)):
        ax.text(
            0.86,
            y[i],
            f"+{(after - before) * 100:.1f} pts",
            va="center",
            ha="left",
            fontsize=10.5,
            color=NEW,
            fontweight="bold",
        )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Test score")
    ax.set_title("Before / after: every headline metric improved", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=10)
    ax.text(
        0.0,
        -0.16,
        "Same 1,280-D frozen MobileNetV2 features and same classifier family; only the label set changed.",
        transform=ax.transAxes,
        fontsize=9.5,
        color=NEUTRAL,
    )
    _save(fig, out_dir / "before_after_metrics.png")


def plot_shared_breeds(data: dict, out_dir: Path) -> None:
    rows = data["shared"]
    fig, ax = plt.subplots(figsize=(11.5, 6.2), constrained_layout=True)
    y = np.arange(len(rows))
    for i, row in enumerate(rows):
        before, after = row["old_f1"], row["new_f1"]
        ax.plot([before, after], [i, i], color="#C9CED6", linewidth=3, zorder=1)
        ax.scatter(before, i, s=110, color=OLD, zorder=3, edgecolor="white", linewidth=1.2)
        ax.scatter(after, i, s=110, color=NEW, zorder=3, edgecolor="white", linewidth=1.2)
        ax.text(before - 0.015, i + 0.17, f"{before * 100:.1f}%", ha="right", fontsize=10, color=OLD)
        ax.text(after + 0.015, i + 0.17, f"{after * 100:.1f}%", ha="left", fontsize=10, color=NEW)
        ax.text(
            1.02,
            i,
            f"+{(after - before) * 100:.0f} pts",
            va="center",
            fontsize=10.5,
            color=NEW,
            fontweight="bold",
        )
    ax.set_yticks(y, [row["breed"] for row in rows])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Per-class test F1")
    ax.set_title("The same six breeds, with the right training set", loc="left")
    ax.scatter([], [], s=110, color=OLD, label="67-class model")
    ax.scatter([], [], s=110, color=NEW, label="6-class model")
    ax.legend(loc="upper left", fontsize=10)
    _save(fig, out_dir / "shared_breeds_f1.png")


def plot_dashboard(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    fig.suptitle(
        "67 classes → 6 classes: diagnosis and recovery",
        x=0.01,
        ha="left",
        fontsize=20,
        weight="bold",
    )

    # (a) per-class F1 distribution
    ax = axes[0, 0]
    series = [
        data["old_report"]["f1-score"].to_numpy(),
        data["new_report"]["f1-score"].to_numpy(),
    ]
    box = ax.boxplot(
        series,
        orientation="horizontal",
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 2},
    )
    for patch, color in zip(box["boxes"], (OLD, NEW)):
        patch.set_facecolor(color)
        patch.set_alpha(0.18)
        patch.set_edgecolor(color)
    rng = np.random.default_rng(42)
    for i, (values, color) in enumerate(zip(series, (OLD, NEW)), start=1):
        jitter = rng.uniform(-0.09, 0.09, len(values))
        ax.scatter(values, np.full(len(values), i) + jitter, s=18, color=color, alpha=0.75)
        ax.text(
            1.02,
            i,
            f"median\n{np.median(values) * 100:.0f}%",
            va="center",
            fontsize=9.5,
            color=color,
            fontweight="bold",
        )
    ax.set_yticks([1, 2], ["67 classes", "6 classes"])
    ax.set_xlim(0, 1.14)
    ax.set_xlabel("Per-class test F1")
    ax.set_title("(a) Per-class F1: the real change")

    # (b) overall metrics
    ax = axes[0, 1]
    rows = _metric_values(data)
    labels = [row[0] for row in rows]
    old = np.array([row[1] for row in rows])
    new = np.array([row[2] for row in rows])
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, old, width, color=OLD, label="67 classes")
    ax.bar(x + width / 2, new, width, color=NEW, label="6 classes")
    for i, (before, after) in enumerate(zip(old, new)):
        ax.text(i - width / 2, before + 0.015, f"{before * 100:.0f}", ha="center", fontsize=9, color=OLD)
        ax.text(i + width / 2, after + 0.015, f"{after * 100:.0f}", ha="center", fontsize=9, color=NEW)
    ax.set_xticks(x, [label.replace(" ", "\n", 1) for label in labels], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test score")
    ax.set_title("(b) Headline metrics")
    ax.legend(loc="upper left", fontsize=9.5)

    # (c) shared breeds dumbbell
    ax = axes[1, 0]
    rows = data["shared"]
    y = np.arange(len(rows))
    for i, row in enumerate(rows):
        ax.plot([row["old_f1"], row["new_f1"]], [i, i], color="#C9CED6", linewidth=3, zorder=1)
        ax.scatter(row["old_f1"], i, s=100, color=OLD, edgecolor="white", linewidth=1, zorder=3)
        ax.scatter(row["new_f1"], i, s=100, color=NEW, edgecolor="white", linewidth=1, zorder=3)
        ax.text(row["new_f1"] + 0.02, i, f"{row['new_f1'] * 100:.0f}%", va="center", fontsize=9.5, color=NEW)
    ax.set_yticks(y, [row["breed"] for row in rows], fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Per-class test F1")
    ax.set_title("(c) Same breeds, 67 → 6 classes")
    ax.scatter([], [], s=80, color=OLD, label="67-class")
    ax.scatter([], [], s=80, color=NEW, label="6-class")
    ax.legend(loc="lower right", fontsize=9)

    # (d) imbalance
    ax = axes[1, 1]
    for sizes, color, label, marker in (
        (data["old_sizes"], OLD, "67-class dataset", "o"),
        (data["new_sizes"], NEW, "6-class merged", "s"),
    ):
        x_axis = np.linspace(0, 100, len(sizes))
        ax.plot(x_axis, sizes.to_numpy(), color=color, marker=marker, markersize=3, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Share of classes (%)")
    ax.set_ylabel("Images per class (log)")
    ax.set_title("(d) Class imbalance")
    ax.legend(loc="upper right", fontsize=9)

    _save(fig, out_dir / "comparison_dashboard.png")


def main(out_dir: Path = config.FIGURES_DIR) -> None:
    _style()
    required = [
        OLD_RESULTS / "test_metrics.json",
        OLD_RESULTS / "test_extra_metrics.json",
        OLD_RESULTS / "test_classification_report.csv",
        OLD_MANIFESTS / "audit_summary.json",
        OLD_MANIFESTS / "split_summary.json",
        config.RESULTS_DIR / "test_metrics.json",
        config.RESULTS_DIR / "test_extra_metrics.json",
        config.RESULTS_DIR / "test_classification_report.csv",
        config.MANIFEST_DIR / "split_summary.json",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise SystemExit(
            "Missing result files (the 67-class archive is local-only):\n  "
            + "\n  ".join(str(path) for path in missing)
        )

    data = _dataset()
    plot_problem_diagnosis(data, out_dir)
    plot_before_after(data, out_dir)
    plot_shared_breeds(data, out_dir)
    plot_dashboard(data, out_dir)

    summary = {
        "old": {
            "classes": int(data["old_extra"]["n_classes"]),
            "test_images": int(data["old_extra"]["n_samples"]),
            **{key: data["old_metrics"][key] for key in (
                "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"
            )},
            "top5_accuracy": data["old_extra"]["top5_accuracy"],
            "majority_accuracy": data["old_extra"]["majority_accuracy"],
            "majority_macro_f1": data["old_extra"]["majority_macro_f1"],
            "chance_accuracy": data["old_extra"]["chance_accuracy"],
            "zero_f1_classes": int((data["old_report"]["f1-score"] == 0).sum()),
            "median_class_f1": float(data["old_report"]["f1-score"].median()),
            "imbalance_ratio": float(data["old_sizes"].max() / data["old_sizes"].min()),
            "cross_label_duplicate_groups": int(data["old_audit"]["cross_label_duplicate_groups"]),
        },
        "new": {
            "classes": int(data["new_extra"]["n_classes"]),
            "test_images": int(data["new_extra"]["n_samples"]),
            **{key: data["new_metrics"][key] for key in (
                "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"
            )},
            "top3_accuracy": data["new_extra"]["top3_accuracy"],
            "majority_accuracy": data["new_extra"]["majority_accuracy"],
            "majority_macro_f1": data["new_extra"]["majority_macro_f1"],
            "chance_accuracy": data["new_extra"]["chance_accuracy"],
            "zero_f1_classes": int((data["new_report"]["f1-score"] == 0).sum()),
            "median_class_f1": float(data["new_report"]["f1-score"].median()),
            "imbalance_ratio": float(data["new_sizes"].max() / data["new_sizes"].min()),
        },
        "shared_breeds": data["shared"],
    }
    summary_path = config.RESULTS_DIR / "comparison_67_vs_6.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
