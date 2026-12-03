"""Build the cleaned manifest and the stratified, leakage-safe split.

Pipeline position:
    image_audit.csv (from src.dataset) -> clean_manifest.csv -> train/val/test

Rules (confirmed with the project owner):
    * keep only valid images that are duplicate-group representatives;
    * drop every duplicate group whose images have conflicting labels;
    * keep all 67 folder labels;
    * split by PetFinder pet ID so all photos of one animal stay together;
    * stratified per class at roughly 70/15/15, with an explicit fallback for
      tiny classes that cannot fill all three splits.

Run:
    python -m src.prepare
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config


def allocate_counts(n_units: int) -> tuple[int, int, int]:
    """Return (train, val, test) unit counts for one class.

    Uses largest-remainder rounding toward the configured ratios, while
    guaranteeing that:
      * classes with 1 unit are train-only;
      * classes with 2 units get one train and one test unit;
      * classes with 3 units get two train and one test unit;
      * classes with at least 4 units get at least one train, one validation,
        and one test unit.
    """
    if n_units <= 0:
        return 0, 0, 0
    if n_units == 1:
        return 1, 0, 0
    if n_units == 2:
        return 1, 0, 1
    if n_units == 3:
        return 2, 0, 1

    target = np.array(
        [config.TRAIN_RATIO, config.VAL_RATIO, config.TEST_RATIO],
        dtype=np.float64,
    ) * n_units
    counts = np.maximum(np.floor(target).astype(int), 1)

    # Floors plus minimums can never exceed n for n >= 4, but guard anyway.
    while counts.sum() > n_units:
        order = np.argsort(-counts)
        reduced = False
        for index in order:
            if counts[index] > 1:
                counts[index] -= 1
                reduced = True
                break
        if not reduced:  # pragma: no cover - defensive
            break

    remainder = n_units - int(counts.sum())
    fractions = target - counts
    order = np.argsort(-fractions)
    for offset in range(remainder):
        counts[order[offset % 3]] += 1

    return int(counts[0]), int(counts[1]), int(counts[2])


def load_clean_audit(
    manifest_dir: Path = config.MANIFEST_DIR,
    conflict_policy: str = config.CROSS_LABEL_DUPLICATE_POLICY,
) -> pd.DataFrame:
    """Load the audit and apply the confirmed cleaning policy."""
    audit_path = manifest_dir / "image_audit.csv"
    if not audit_path.exists():
        raise FileNotFoundError(
            f"{audit_path} is missing. Run `python -m src.dataset --root dataset/raw` first."
        )

    audit = pd.read_csv(
        audit_path,
        dtype={"md5": str, "group_id": str, "duplicate_group": str},
        low_memory=False,
    )

    clean = audit[audit["valid"] & audit["is_duplicate_representative"]].copy()

    if conflict_policy == "drop_group":
        clean = clean[~clean["duplicate_label_conflict"]].copy()
    elif conflict_policy == "keep_majority":
        # Assign the majority label of each conflicting duplicate group.
        conflicts = audit[audit["duplicate_label_conflict"]]
        majority = (
            conflicts.groupby(["duplicate_group", "label"])
            .size()
            .reset_index(name="n")
            .sort_values(["duplicate_group", "n", "label"], ascending=[True, False, True])
            .drop_duplicates("duplicate_group")
            .set_index("duplicate_group")["label"]
        )
        in_conflict = clean["duplicate_label_conflict"]
        clean.loc[in_conflict, "label"] = clean.loc[in_conflict, "duplicate_group"].map(
            majority
        )
    else:  # pragma: no cover - configuration error
        raise ValueError(f"Unknown conflict policy: {conflict_policy}")

    clean = clean.reset_index(drop=True)
    if clean.empty:
        raise RuntimeError("The cleaning policy removed every image.")

    if config.RARE_CLASS_POLICY == "exclude":
        counts = clean.groupby("label").size()
        keep = counts[counts >= config.MIN_IMAGES_PER_CLASS].index
        clean = clean[clean["label"].isin(keep)].reset_index(drop=True)

    return clean


def assign_splits(clean: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Assign a split to every image, keeping pet groups atomic."""
    clean = clean.copy()
    rng = np.random.default_rng(seed)

    # A pet group must never span labels; verified on the real audit.
    label_counts = clean.groupby("group_id")["label"].nunique()
    if (label_counts > 1).any():
        bad = label_counts[label_counts > 1].index[:5].tolist()
        raise RuntimeError(f"Pet groups span multiple labels: {bad}")

    split_by_group: dict[str, str] = {}
    for label, group in clean.groupby("label", sort=True):
        unit_ids = sorted(group["group_id"].unique())
        rng.shuffle(unit_ids)

        n_train, n_val, n_test = allocate_counts(len(unit_ids))
        train_ids = unit_ids[:n_train]
        val_ids = unit_ids[n_train : n_train + n_val]
        test_ids = unit_ids[n_train + n_val :]

        for group_id in train_ids:
            split_by_group[group_id] = "train"
        for group_id in val_ids:
            split_by_group[group_id] = "val"
        for group_id in test_ids:
            split_by_group[group_id] = "test"

    clean["split"] = clean["group_id"].map(split_by_group)
    if clean["split"].isna().any():
        raise RuntimeError("Some images were not assigned to a split.")

    # Leakage guards: no pet group and no duplicate group may cross splits.
    for column in ("group_id", "duplicate_group"):
        crossing = clean.groupby(column)["split"].nunique()
        if (crossing > 1).any():
            raise RuntimeError(f"{column} crosses train/val/test boundaries.")

    return clean


def summarize_split(clean: pd.DataFrame) -> dict[str, Any]:
    """Build the machine-readable split summary."""
    totals = clean["split"].value_counts().to_dict()
    per_class = (
        clean.pivot_table(
            index="label",
            columns="split",
            values="image_path",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(columns=["train", "val", "test"], fill_value=0)
        .sort_index()
    )
    per_class["total"] = per_class.sum(axis=1)

    missing_val = per_class.index[per_class["val"] == 0].tolist()
    missing_test = per_class.index[per_class["test"] == 0].tolist()

    split_sizes = {name: int(totals.get(name, 0)) for name in ("train", "val", "test")}
    total = int(len(clean))
    return {
        "seed": config.SEED,
        "cross_label_duplicate_policy": config.CROSS_LABEL_DUPLICATE_POLICY,
        "rare_class_policy": config.RARE_CLASS_POLICY,
        "total_images": total,
        "total_pet_groups": int(clean["group_id"].nunique()),
        "splits": split_sizes,
        "achieved_ratios": {
            name: round(size / total, 4) for name, size in split_sizes.items()
        },
        "classes": int(clean["label"].nunique()),
        "classes_without_validation": missing_val,
        "classes_without_test": missing_test,
        "per_class_counts": per_class.astype(int).to_dict(orient="index"),
    }


def prepare(
    manifest_dir: Path = config.MANIFEST_DIR,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Build clean_manifest.csv, split files, and split_summary.json."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    split_dir = manifest_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    clean = load_clean_audit(manifest_dir)
    clean = assign_splits(clean, seed=seed)

    columns = [
        "image_path",
        "relative_path",
        "label",
        "group_id",
        "duplicate_group",
        "width",
        "height",
        "split",
    ]
    clean = clean[columns].reset_index(drop=True)

    clean_path = manifest_dir / "clean_manifest.csv"
    clean.to_csv(clean_path, index=False)

    for split_name in ("train", "val", "test"):
        subset = clean[clean["split"] == split_name].reset_index(drop=True)
        subset.to_csv(split_dir / f"{split_name}.csv", index=False)

    summary = summarize_split(clean)
    summary_path = manifest_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    per_class = pd.DataFrame.from_dict(
        summary["per_class_counts"], orient="index"
    ).sort_values("total", ascending=False)
    per_class.to_csv(manifest_dir / "class_distribution_clean.csv")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=config.MANIFEST_DIR,
        help="Directory containing image_audit.csv.",
    )
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare(args.manifest_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
