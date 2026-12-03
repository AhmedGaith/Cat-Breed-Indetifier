"""Dataset discovery, validation, and duplicate auditing.

The Kaggle Cat Breeds dataset has existed in more than one directory layout.
This module therefore does not assume ``images/<breed>/<file>``. It looks for
a CSV manifest first and falls back to folder names when no usable CSV exists.

Run the audit from the project root with:

    python -m src.dataset --root dataset/raw

The command writes the audit tables to ``dataset/manifests/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fftpack import dct

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is in requirements.txt
    def tqdm(iterable, **kwargs):  # type: ignore
        return iterable

import src.config as config


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

PATH_COLUMN_NAMES = (
    "image_path",
    "image",
    "img",
    "img_path",
    "path",
    "file",
    "filename",
    "file_name",
    "filepath",
)

LABEL_COLUMN_NAMES = (
    "breed",
    "breed_name",
    "label",
    "class",
    "class_name",
    "category",
    "target",
)

GENERIC_FOLDER_NAMES = {"images", "image", "data", "raw", "dataset"}


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------
def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _pet_group_id(path: Path) -> str:
    """Extract the PetFinder pet ID from ``<pet_id>_<photo_index>.jpg``.

    All photos of the same pet must stay in the same split, otherwise the
    same animal can appear in both training and test data. If a filename does
    not follow the PetFinder convention, the file's label folder and stem are
    combined, so identical file names in different classes are not merged into
    one artificial "pet".
    """
    match = re.match(r"^(\d+)_\d+$", path.stem)
    if match:
        return match.group(1)
    return f"{path.parent.name}/{path.stem}"


def _iter_images(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and _is_image(path):
            yield path


def _normalise_name(value: str) -> str:
    return (
        value.strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def _looks_like_image_path(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    value = value.strip().lower()
    return any(value.endswith(ext) for ext in IMAGE_EXTENSIONS)


def _detect_csv_columns(frame: pd.DataFrame) -> tuple[str | None, str | None]:
    """Detect the image-path column and the breed-label column."""
    normalised = {column: _normalise_name(str(column)) for column in frame.columns}

    path_column = next(
        (
            original
            for original, normalised_name in normalised.items()
            if normalised_name in PATH_COLUMN_NAMES
        ),
        None,
    )
    label_column = next(
        (
            original
            for original, normalised_name in normalised.items()
            if normalised_name in LABEL_COLUMN_NAMES
        ),
        None,
    )

    if path_column is None:
        sample = frame.head(min(200, len(frame)))
        scores: dict[str, float] = {}
        for column in frame.columns:
            scores[column] = float(sample[column].map(_looks_like_image_path).mean())
        if scores:
            best_column, best_score = max(scores.items(), key=lambda item: item[1])
            if best_score >= 0.5:
                path_column = best_column

    if label_column is None:
        candidates: list[tuple[float, str]] = []
        for column in frame.columns:
            if column == path_column:
                continue
            series = frame[column].dropna()
            if series.empty:
                continue
            unique_count = series.nunique()
            if unique_count < 2:
                continue
            name = normalised[column]
            bonus = 0.0
            if any(token in name for token in ("breed", "label", "class", "category")):
                bonus = 2.0
            # Prefer columns with a moderate number of repeated categories.
            ratio = unique_count / max(len(series), 1)
            score = bonus + (1.0 - min(ratio, 1.0))
            candidates.append((score, column))
        if candidates:
            label_column = max(candidates, key=lambda item: item[0])[1]

    return path_column, label_column


def _read_csv_flexible(csv_path: Path) -> pd.DataFrame | None:
    try:
        frame = pd.read_csv(csv_path, low_memory=False)
    except Exception:
        return None

    if frame.shape[1] == 1:
        try:
            alternative = pd.read_csv(csv_path, sep=None, engine="python", low_memory=False)
            if alternative.shape[1] > 1:
                frame = alternative
        except Exception:
            pass

    return frame


def _build_image_index(root: Path) -> dict[str, Path]:
    """Index images by lower-case relative path and by file name."""
    index: dict[str, Path] = {}
    for path in _iter_images(root):
        relative = path.relative_to(root).as_posix().lower()
        index[relative] = path
        index.setdefault(path.name.lower(), path)
    return index


def _candidate_paths(
    raw_value: str,
    root: Path,
    csv_dir: Path,
    image_index: dict[str, Path],
) -> Iterable[Path]:
    raw_value = str(raw_value).strip().replace("\\", "/")
    raw_path = Path(raw_value)
    candidates: list[Path] = []

    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.extend(
            [
                root / raw_path,
                csv_dir / raw_path,
                csv_dir.parent / raw_path,
                root / "images" / raw_path,
                csv_dir / raw_path.name,
                root / raw_path.name,
            ]
        )

    for candidate in candidates:
        if candidate.is_file() and _is_image(candidate):
            yield candidate

    # Fallback: locate by relative path or by basename.
    key = raw_value.lstrip("./").lower()
    match = image_index.get(key) or image_index.get(raw_path.name.lower())
    if match is not None:
        yield match


def _manifest_from_csv(
    csv_path: Path,
    root: Path,
    image_index: dict[str, Path],
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    frame = _read_csv_flexible(csv_path)
    info: dict[str, Any] = {"csv": str(csv_path), "rows": 0, "missing": 0}
    if frame is None or frame.empty:
        return None, info

    path_column, label_column = _detect_csv_columns(frame)
    info["path_column"] = path_column
    info["label_column"] = label_column
    info["rows"] = len(frame)

    if path_column is None or label_column is None:
        return None, info

    records: list[dict[str, Any]] = []
    missing = 0
    for _, row in frame.iterrows():
        resolved = next(
            _candidate_paths(
                row[path_column],
                root=root,
                csv_dir=csv_path.parent,
                image_index=image_index,
            ),
            None,
        )
        if resolved is None:
            missing += 1
            continue
        label = row[label_column]
        if pd.isna(label):
            label = "unknown"
        records.append(
            {
                "image_path": str(resolved.resolve()),
                "label": str(label).strip(),
                "group_id": _pet_group_id(resolved),
                "relative_path": resolved.relative_to(root).as_posix(),
                "label_source": "csv",
                "source_file": str(csv_path.relative_to(root)),
            }
        )

    info["missing"] = missing
    if not records:
        return None, info

    manifest = pd.DataFrame.from_records(records)
    manifest = manifest.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    info["resolved"] = len(manifest)
    info["labels"] = int(manifest["label"].nunique())
    return manifest, info


def _manifest_from_folders(root: Path) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for path in _iter_images(root):
        parent = path.parent
        label = parent.name
        if parent == root or label.lower() in GENERIC_FOLDER_NAMES:
            label = "unknown"
        records.append(
            {
                "image_path": str(path.resolve()),
                "label": label,
                "group_id": _pet_group_id(path),
                "relative_path": path.relative_to(root).as_posix(),
                "label_source": "folder",
                "source_file": "",
            }
        )
    return pd.DataFrame.from_records(records)


def discover_manifest(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Discover images and labels without assuming a fixed layout."""
    root = root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    image_index = _build_image_index(root)
    csv_candidates = sorted(root.rglob("*.csv"))
    csv_results: list[tuple[pd.DataFrame, dict[str, Any]]] = []
    for csv_path in csv_candidates:
        manifest, info = _manifest_from_csv(csv_path, root, image_index)
        if manifest is not None and not manifest.empty:
            csv_results.append((manifest, info))

    if csv_results:
        # Prefer the CSV that resolves the most images and contains 2+ labels.
        manifest, csv_info = max(
            csv_results,
            key=lambda item: (
                item[0]["label"].nunique() >= 2,
                len(item[0]),
            ),
        )
        structure = "csv"
        extra_info: dict[str, Any] = {"selected_csv": csv_info}
    else:
        manifest = _manifest_from_folders(root)
        structure = "folders"
        extra_info = {}

    if manifest.empty:
        raise ValueError(
            f"No image files were found under {root}. "
            "Check that the Kaggle archive was extracted correctly."
        )

    manifest = manifest.sort_values("relative_path").reset_index(drop=True)
    discovery = {
        "dataset_root": str(root),
        "structure": structure,
        "csv_candidates": [str(path.relative_to(root)) for path in csv_candidates],
        "total_discovered_images": len(set(image_index.values())),
        "manifest_rows": len(manifest),
        "breeds": int(manifest["label"].nunique()),
        **extra_info,
    }
    return manifest, discovery


# ---------------------------------------------------------------------------
# Image validation and hashing
# ---------------------------------------------------------------------------
def _md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _phash(image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """Return a 64-bit perceptual hash using a DCT-based pHash."""
    size = hash_size * highfreq_factor
    grey = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(grey, dtype=np.float32)
    coefficients = dct(dct(pixels, axis=0, norm="ortho"), axis=1, norm="ortho")
    low_frequency = coefficients[:hash_size, :hash_size]
    median = np.median(low_frequency.flatten()[1:])
    bits = low_frequency > median

    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def audit_images(
    manifest: pd.DataFrame,
    min_side: int = config.MIN_IMAGE_SIDE,
    compute_hashes: bool = True,
) -> pd.DataFrame:
    """Validate every image and optionally compute MD5 and pHash values."""
    records: list[dict[str, Any]] = []

    for row in tqdm(
        manifest.itertuples(index=False),
        total=len(manifest),
        desc="Validating images",
        unit="image",
    ):
        path = Path(row.image_path)
        record = {
            "image_path": str(path),
            "label": row.label,
            "group_id": getattr(row, "group_id", _pet_group_id(path)),
            "relative_path": row.relative_path,
            "label_source": row.label_source,
            "source_file": row.source_file,
            "exists": path.is_file(),
            "readable": False,
            "width": np.nan,
            "height": np.nan,
            "mode": "",
            "file_size_bytes": np.nan,
            "md5": "",
            "phash": None,
            "error": "",
        }

        if not path.is_file():
            record["error"] = "missing_file"
            records.append(record)
            continue

        record["file_size_bytes"] = path.stat().st_size
        if compute_hashes:
            try:
                record["md5"] = _md5(path)
            except OSError as exc:
                record["error"] = f"md5_error: {exc}"

        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")
                image.load()
                record["width"], record["height"] = image.size
                record["mode"] = image.mode
                record["readable"] = True
                if compute_hashes:
                    record["phash"] = _phash(image)
        except Exception as exc:
            record["error"] = f"image_error: {type(exc).__name__}: {exc}"

        records.append(record)

    audit = pd.DataFrame.from_records(records)
    # Keep an exact hexadecimal representation too: a 64-bit pHash can exceed
    # the signed 64-bit range and CSV readers may otherwise store it as a lossy
    # floating-point value.
    audit["phash_hex"] = audit["phash"].map(
        lambda value: f"{int(value):016x}" if pd.notna(value) else ""
    )
    audit["phash"] = audit["phash"].astype(object)
    audit["too_small"] = (
        audit[["width", "height"]].notna().all(axis=1)
        & (
            (audit["width"] < min_side)
            | (audit["height"] < min_side)
        )
    )
    audit["valid"] = audit["readable"] & ~audit["too_small"]
    return audit


# ---------------------------------------------------------------------------
# Duplicate grouping
# ---------------------------------------------------------------------------
class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def add(self, item: int) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: int) -> int:
        self.add(item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _hamming(left: int, right: int) -> int:
    return int(left ^ right).bit_count()


def find_duplicate_groups(
    audit: pd.DataFrame,
    threshold: int = config.PHASH_HAMMING_THRESHOLD,
    max_bucket_size: int = config.PHASH_MAX_BUCKET_SIZE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Group exact and near-duplicate images.

    Exact duplicates share an MD5 or an identical pHash. Near duplicates are
    compared only inside four 16-bit pHash bands, which keeps the comparison
    tractable for a six-figure image count. Pathologically large buckets are
    skipped and reported instead of causing quadratic runtime.
    """
    result = audit.copy()
    valid = result[result["valid"]].copy()

    uf = _UnionFind()
    for index in valid.index:
        uf.add(int(index))

    # Exact duplicates by file bytes.
    exact_groups = valid[valid["md5"] != ""].groupby("md5").groups
    for indices in exact_groups.values():
        indices = list(indices)
        for other in indices[1:]:
            uf.union(int(indices[0]), int(other))

    # Exact duplicates by perceptual hash: cheap and useful for flat images.
    phash_rows = valid[valid["phash"].notna()]
    exact_phash_groups = phash_rows.groupby("phash").groups
    for indices in exact_phash_groups.values():
        indices = list(indices)
        for other in indices[1:]:
            uf.union(int(indices[0]), int(other))

    # Near duplicates: 4 bands of 16 bits.
    comparisons = 0
    skipped_buckets = 0
    skipped_images = 0
    for band in range(4):
        shift = band * 16
        buckets: dict[int, list[int]] = defaultdict(list)
        for index, value in phash_rows["phash"].items():
            buckets[(int(value) >> shift) & 0xFFFF].append(int(index))

        for indices in buckets.values():
            if len(indices) < 2:
                continue
            if len(indices) > max_bucket_size:
                skipped_buckets += 1
                skipped_images += len(indices)
                continue
            for position, left in enumerate(indices):
                left_hash = int(result.at[left, "phash"])
                for right in indices[position + 1 :]:
                    comparisons += 1
                    right_hash = int(result.at[right, "phash"])
                    if _hamming(left_hash, right_hash) <= threshold:
                        uf.union(left, right)
        print(
            f"pHash band {band + 1}/4: {len(buckets)} buckets, "
            f"{comparisons:,} pair comparisons so far",
            flush=True,
        )

    roots: dict[int, int] = {}
    for index in valid.index:
        roots[int(index)] = uf.find(int(index))

    # O(n) group sizing and naming. Sorting by descending group size keeps the
    # largest duplicate clusters at the front of the manifest.
    root_sizes = Counter(roots.values())
    ordered_roots = sorted(root_sizes, key=lambda root: (-root_sizes[root], root))
    group_ids = {
        root: f"dup_{position:06d}"
        for position, root in enumerate(ordered_roots, start=1)
    }

    result["duplicate_group"] = ""
    result["group_size"] = 1
    result["is_duplicate_representative"] = True

    valid_indices = pd.Index(list(roots))
    result.loc[valid_indices, "duplicate_group"] = [
        group_ids[roots[index]] for index in roots
    ]
    result.loc[valid_indices, "group_size"] = [
        root_sizes[roots[index]] for index in roots
    ]

    group_sizes = pd.Series(root_sizes, dtype="int64")

    # Keep the largest image from each duplicate group as representative.
    grouped_indices = result[result["duplicate_group"] != ""].index
    area = (result.loc[grouped_indices, "width"] * result.loc[grouped_indices, "height"]).fillna(0)
    order = pd.DataFrame(
        {
            "index": grouped_indices,
            "area": area.to_numpy(),
            "path": result.loc[grouped_indices, "image_path"].to_numpy(),
        }
    ).sort_values(["area", "path"], ascending=[False, True])
    representatives = order.groupby(
        result.loc[order["index"], "duplicate_group"].to_numpy()
    ).head(1)["index"]

    result.loc[grouped_indices, "is_duplicate_representative"] = False
    result.loc[representatives, "is_duplicate_representative"] = True

    label_conflicts = (
        result[result["duplicate_group"] != ""]
        .groupby("duplicate_group")["label"]
        .nunique()
    )
    conflict_groups = set(label_conflicts[label_conflicts > 1].index)
    result["duplicate_label_conflict"] = result["duplicate_group"].isin(conflict_groups)

    duplicate_groups = int((group_sizes > 1).sum())
    duplicate_images = int(group_sizes[group_sizes > 1].sum() - duplicate_groups)
    summary = {
        "duplicate_groups": duplicate_groups,
        "duplicate_images_removable": duplicate_images,
        "cross_label_duplicate_groups": len(conflict_groups),
        "phash_hamming_threshold": threshold,
        "phash_pair_comparisons": comparisons,
        "phash_skipped_large_buckets": skipped_buckets,
        "phash_skipped_bucket_images": skipped_images,
        "phash_max_bucket_size": max_bucket_size,
    }
    return result, summary


# ---------------------------------------------------------------------------
# Distribution and full audit
# ---------------------------------------------------------------------------
def build_class_distribution(audit: pd.DataFrame) -> pd.DataFrame:
    valid = audit[audit["valid"]]
    counts = valid["label"].value_counts(dropna=False).rename_axis("breed").reset_index(name="count")
    counts["percentage"] = 100.0 * counts["count"] / counts["count"].sum()
    counts["cumulative_percentage"] = counts["percentage"].cumsum()
    return counts


def _save_audit(
    audit: pd.DataFrame,
    distribution: pd.DataFrame,
    discovery: dict[str, Any],
    duplicate_summary: dict[str, Any],
    output_dir: Path,
    min_side: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    valid = audit[audit["valid"]].copy()
    if "group_size" in audit.columns:
        duplicates = audit[audit["group_size"] > 1].copy()
    else:
        duplicates = audit.iloc[0:0].copy()

    audit.to_csv(output_dir / "image_audit.csv", index=False)
    valid.to_csv(output_dir / "valid_manifest.csv", index=False)
    duplicates.to_csv(output_dir / "duplicates.csv", index=False)
    distribution.to_csv(output_dir / "class_distribution.csv", index=False)

    counts = distribution["count"]
    summary = {
        **discovery,
        **duplicate_summary,
        "min_image_side": min_side,
        "valid_images": int(len(valid)),
        "unreadable_images": int((~audit["readable"]).sum()),
        "missing_files": int((~audit["exists"]).sum()),
        "too_small_images": int(audit["too_small"].sum()),
        "breeds_with_valid_images": int(valid["label"].nunique()),
        "pet_groups": int(valid["group_id"].nunique()),
        "pet_groups_with_multiple_images": int(
            (valid.groupby("group_id").size() > 1).sum()
        ),
        "smallest_class": int(counts.min()) if len(counts) else 0,
        "largest_class": int(counts.max()) if len(counts) else 0,
        "median_class_size": float(counts.median()) if len(counts) else 0.0,
        "imbalance_ratio": (
            float(counts.max() / counts.min()) if len(counts) and counts.min() > 0 else None
        ),
        "classes_lt_3": int((counts < 3).sum()),
        "classes_lt_5": int((counts < 5).sum()),
        "classes_lt_10": int((counts < 10).sum()),
    }

    with (output_dir / "audit_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return summary


def _load_raw_audit(path: Path) -> pd.DataFrame:
    audit = pd.read_csv(
        path,
        dtype={"md5": str, "phash_hex": str, "group_id": str},
        low_memory=False,
    )
    if "phash_hex" in audit.columns:
        audit["phash"] = audit["phash_hex"].map(
            lambda value: int(value, 16) if isinstance(value, str) and value else None
        )
        audit["phash"] = audit["phash"].astype(object)
    if "group_id" not in audit.columns:
        audit["group_id"] = audit["image_path"].map(
            lambda value: _pet_group_id(Path(value))
        )
    return audit


def audit_dataset(
    root: Path,
    output_dir: Path = config.MANIFEST_DIR,
    min_side: int = config.MIN_IMAGE_SIDE,
    phash_threshold: int = config.PHASH_HAMMING_THRESHOLD,
    compute_hashes: bool = True,
    reuse_raw_audit: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_audit_path = output_dir / "image_audit_raw.csv"

    if reuse_raw_audit and raw_audit_path.exists():
        print(f"Reusing image audit: {raw_audit_path}", flush=True)
        audit = _load_raw_audit(raw_audit_path)
        manifest, discovery = discover_manifest(root)
    else:
        manifest, discovery = discover_manifest(root)
        audit = audit_images(
            manifest,
            min_side=min_side,
            compute_hashes=compute_hashes,
        )
        # Save the expensive validation/hash pass immediately so a later
        # failure in duplicate grouping does not force a full re-scan.
        audit.to_csv(raw_audit_path, index=False)
        print(f"Raw image audit saved: {raw_audit_path}", flush=True)

    if compute_hashes:
        audit, duplicate_summary = find_duplicate_groups(
            audit,
            threshold=phash_threshold,
        )
    else:
        duplicate_summary = {
            "duplicate_groups": 0,
            "duplicate_images_removable": 0,
            "cross_label_duplicate_groups": 0,
            "phash_hamming_threshold": None,
            "phash_pair_comparisons": 0,
            "phash_skipped_large_buckets": 0,
            "phash_skipped_bucket_images": 0,
            "phash_max_bucket_size": config.PHASH_MAX_BUCKET_SIZE,
        }

    distribution = build_class_distribution(audit)
    return _save_audit(
        audit=audit,
        distribution=distribution,
        discovery=discovery,
        duplicate_summary=duplicate_summary,
        output_dir=output_dir,
        min_side=min_side,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=config.RAW_DATASET_DIR,
        help="Extracted Kaggle dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.MANIFEST_DIR,
        help="Directory for audit CSV/JSON files.",
    )
    parser.add_argument(
        "--min-side",
        type=int,
        default=config.MIN_IMAGE_SIDE,
        help="Images below this width or height are flagged.",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=config.PHASH_HAMMING_THRESHOLD,
        help="Maximum Hamming distance for near-duplicate grouping.",
    )
    parser.add_argument(
        "--no-hashes",
        action="store_true",
        help="Skip MD5/pHash computation (faster, no duplicate audit).",
    )
    parser.add_argument(
        "--force-rehash",
        action="store_true",
        help="Ignore an existing image_audit_raw.csv and rescan all images.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    root = args.root.expanduser().resolve()
    if not root.exists():
        print(
            f"Dataset directory not found: {root}\n"
            "Download the Kaggle dataset and extract it under dataset/raw/.",
            file=sys.stderr,
        )
        return 1

    summary = audit_dataset(
        root=root,
        output_dir=args.output_dir,
        min_side=args.min_side,
        phash_threshold=args.phash_threshold,
        compute_hashes=not args.no_hashes,
        reuse_raw_audit=not args.force_rehash,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nAudit files written to: {args.output_dir.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
