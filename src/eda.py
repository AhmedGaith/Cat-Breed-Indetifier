"""Exploratory data analysis for the cleaned cat dataset.

Produces figures under ``outputs/figures`` and summary statistics under
``outputs/results``. Run after ``python -m src.prepare``.

    python -m src.eda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from . import config


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_class_distribution(clean: pd.DataFrame, figures_dir: Path) -> None:
    counts = (
        clean.pivot_table(
            index="label",
            columns="split",
            values="image_path",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(columns=["train", "val", "test"], fill_value=0)
        .assign(total=lambda frame: frame.sum(axis=1))
        .sort_values("total")
    )

    fig, ax = plt.subplots(figsize=(9, 16))
    left = np.zeros(len(counts))
    colors = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
    for split in ("train", "val", "test"):
        ax.barh(
            counts.index,
            counts[split],
            left=left,
            color=colors[split],
            label=split,
            height=0.8,
        )
        left += counts[split].to_numpy()

    ax.set_xscale("log")
    ax.set_xlabel("Number of unique images (log scale)")
    ax.set_title("Class distribution after deduplication and cleaning")
    ax.legend(title="Split", loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, figures_dir / "class_distribution_log.png")

    top = counts.tail(20)
    fig, ax = plt.subplots(figsize=(10, 6))
    left = np.zeros(len(top))
    for split in ("train", "val", "test"):
        ax.barh(top.index, top[split], left=left, color=colors[split], label=split)
        left += top[split].to_numpy()
    ax.set_xlabel("Number of unique images")
    ax.set_title("20 largest classes")
    ax.legend(title="Split", loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, figures_dir / "class_distribution_top20.png")


def plot_split_sizes(clean: pd.DataFrame, figures_dir: Path) -> None:
    sizes = clean["split"].value_counts().reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(sizes.index, sizes.to_numpy(), color=["#4C72B0", "#DD8452", "#55A868"])
    ax.bar_label(bars, fmt="%d", padding=3)
    ax.set_ylabel("Images")
    ax.set_title("Split sizes (70 / 15 / 15, grouped by pet ID)")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, figures_dir / "split_sizes.png")


def plot_image_sizes(clean: pd.DataFrame, figures_dir: Path) -> None:
    widths = clean["width"].astype(float)
    heights = clean["height"].astype(float)
    min_side = np.minimum(widths, heights)
    aspect = widths / heights

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].hexbin(widths, heights, gridsize=50, mincnt=1, bins="log", cmap="viridis")
    axes[0].plot([224, 224], [0, heights.max()], color="red", lw=0.8, ls="--")
    axes[0].plot([0, widths.max()], [224, 224], color="red", lw=0.8, ls="--")
    axes[0].set_xlim(0, min(widths.quantile(0.995), 1200))
    axes[0].set_ylim(0, min(heights.quantile(0.995), 1200))
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Height (px)")
    axes[0].set_title("Image dimensions (log density)")

    axes[1].hist(min_side, bins=60, color="#4C72B0")
    axes[1].axvline(64, color="red", ls="--", lw=1, label="audit minimum (64 px)")
    axes[1].axvline(224, color="black", ls=":", lw=1, label="model input (224 px)")
    axes[1].set_xlim(0, 400)
    axes[1].set_xlabel("Shortest side (px)")
    axes[1].set_ylabel("Images")
    axes[1].set_title("Shortest-side distribution")
    axes[1].legend(fontsize=8)

    axes[2].hist(aspect.clip(0.3, 3.0), bins=80, color="#55A868")
    axes[2].axvline(1.0, color="black", ls=":", lw=1)
    axes[2].set_xlabel("Width / height")
    axes[2].set_ylabel("Images")
    axes[2].set_title("Aspect ratio")

    fig.tight_layout()
    _save(fig, figures_dir / "image_size_analysis.png")


def plot_sample_grid(clean: pd.DataFrame, figures_dir: Path, per_class: int = 1) -> None:
    samples = (
        clean.sort_values(["label", "image_path"])
        .groupby("label", sort=True)
        .head(per_class)
        .reset_index(drop=True)
    )
    n = len(samples)
    columns = 8
    rows = int(np.ceil(n / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.9, rows * 2.15))
    axes = np.atleast_1d(axes).ravel()

    for ax, (_, row) in zip(axes, samples.iterrows()):
        try:
            with Image.open(row["image_path"]) as image:
                image = image.convert("RGB")
                image.thumbnail((160, 160), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (160, 160), "white")
                canvas.paste(
                    image,
                    ((160 - image.width) // 2, (160 - image.height) // 2),
                )
                ax.imshow(canvas)
        except Exception as exc:  # pragma: no cover - audit already validated files
            ax.text(0.5, 0.5, f"error:\n{exc}", ha="center", va="center", fontsize=6)
        ax.set_title(f"{row['label']}\n({row['split']})", fontsize=6)
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("One representative image per class (67 classes)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    _save(fig, figures_dir / "sample_grid.png")


def build_summary(clean: pd.DataFrame) -> dict:
    widths = clean["width"].astype(float)
    heights = clean["height"].astype(float)
    counts = clean.groupby("label").size()
    per_split = clean["split"].value_counts().to_dict()
    return {
        "total_images": int(len(clean)),
        "total_pet_groups": int(clean["group_id"].nunique()),
        "classes": int(clean["label"].nunique()),
        "splits": {name: int(per_split.get(name, 0)) for name in ("train", "val", "test")},
        "class_size": {
            "min": int(counts.min()),
            "median": float(counts.median()),
            "mean": float(counts.mean()),
            "max": int(counts.max()),
            "imbalance_ratio": float(counts.max() / counts.min()),
        },
        "image_width": {
            "min": int(widths.min()),
            "median": float(widths.median()),
            "max": int(widths.max()),
        },
        "image_height": {
            "min": int(heights.min()),
            "median": float(heights.median()),
            "max": int(heights.max()),
        },
        "shortest_side": {
            "min": int(np.minimum(widths, heights).min()),
            "median": float(np.minimum(widths, heights).median()),
            "max": int(np.minimum(widths, heights).max()),
            "below_224": int((np.minimum(widths, heights) < 224).sum()),
        },
        "aspect_ratio_median": float((widths / heights).median()),
    }


def run_eda(
    manifest_dir: Path = config.MANIFEST_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    results_dir: Path = config.RESULTS_DIR,
) -> dict:
    clean = pd.read_csv(
        manifest_dir / "clean_manifest.csv",
        dtype={"group_id": str, "duplicate_group": str},
        low_memory=False,
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    plot_class_distribution(clean, figures_dir)
    plot_split_sizes(clean, figures_dir)
    plot_image_sizes(clean, figures_dir)
    plot_sample_grid(clean, figures_dir)

    summary = build_summary(clean)
    summary_path = results_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=config.MANIFEST_DIR)
    parser.add_argument("--figures-dir", type=Path, default=config.FIGURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(run_eda(args.manifest_dir, args.figures_dir, args.results_dir), indent=2))


if __name__ == "__main__":
    main()
