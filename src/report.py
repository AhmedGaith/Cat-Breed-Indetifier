"""Generate a written report and presentation outline from real result files.

Run after training:
    python -m src.report
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import config

DOCS_DIR = config.PROJECT_ROOT / "docs"


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _seconds(value: float) -> str:
    if value < 1:
        return f"{value * 1000:.0f} ms"
    if value < 60:
        return f"{value:.1f} s"
    return f"{value / 60:.1f} min"


def _pretty_params(raw: str) -> str:
    try:
        params = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return str(raw)
    return ", ".join(f"{key}={value}" for key, value in params.items())


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_report(
    manifest_dir: Path = config.MANIFEST_DIR,
    results_dir: Path = config.RESULTS_DIR,
    models_dir: Path = config.MODELS_DIR,
    docs_dir: Path = DOCS_DIR,
) -> str:
    audit = _load_json(manifest_dir / "audit_summary.json", {})
    split = _load_json(manifest_dir / "split_summary.json", {})
    eda = _load_json(results_dir / "eda_summary.json", {})
    training = _load_json(results_dir / "training_summary.json", {})
    metadata = _load_json(models_dir / "model_metadata.json", {})
    test_metrics = training.get("test_metrics", {})
    extra = _load_json(results_dir / "test_extra_metrics.json", {})
    ablation = _load_json(results_dir / "prior_ablation.json", {})

    validation = pd.read_csv(results_dir / "validation_results.csv")
    validation_rows = []
    for _, row in validation.sort_values("macro_f1", ascending=False).iterrows():
        validation_rows.append(
            [
                row["classifier"],
                _pretty_params(row["params"]),
                _pct(row["accuracy"]),
                _pct(row["macro_precision"]),
                _pct(row["macro_recall"]),
                _pct(row["macro_f1"]),
                _pct(row["weighted_f1"]),
                f"{row['train_seconds']:.1f} s",
                f"{row['predict_seconds']:.1f} s",
            ]
        )

    report_table = pd.read_csv(
        results_dir / "test_classification_report.csv", index_col=0
    )
    per_class = report_table.drop(
        index=[name for name in ("accuracy", "macro avg", "weighted avg") if name in report_table.index],
        errors="ignore",
    )
    per_class = per_class[per_class["support"] > 0]
    per_class = per_class.sort_values("f1-score")
    worst = per_class.head(5)
    best = per_class.tail(5).iloc[::-1]

    def class_rows(frame: pd.DataFrame) -> list[list[str]]:
        return [
            [
                str(name),
                _pct(row["precision"]),
                _pct(row["recall"]),
                _pct(row["f1-score"]),
                str(int(row["support"])),
            ]
            for name, row in frame.iterrows()
        ]

    class_rows_text = _table(
        ["Class", "Precision", "Recall", "F1", "Support"], class_rows(per_class)
    )

    test_support = int(test_metrics.get("n_samples", 0))
    test_classes = int(test_metrics.get("n_classes_present", 0))
    majority_f1 = float(extra.get("majority_macro_f1", 0) or 0)
    if majority_f1 > 0:
        f1_gain_text = (
            f"{test_metrics.get('macro_f1', 0) / majority_f1:.0f}× the majority "
            "baseline"
        )
    else:
        f1_gain_text = "far above the majority baseline"

    n_classes = int(split.get("classes", 0) or len(per_class))
    counts = split.get("per_class_counts", {})
    if counts:
        largest_label = max(counts, key=lambda key: counts[key].get("total", 0))
        smallest_label = min(counts, key=lambda key: counts[key].get("total", 0))
        largest_count = int(counts[largest_label].get("total", 0))
        smallest_count = int(counts[smallest_label].get("total", 0))
    else:  # pragma: no cover - defensive
        largest_label = smallest_label = "n/a"
        largest_count = smallest_count = 0
    total_clean = int(split.get("total_images", 0)) or 1
    largest_share = largest_count / total_clean
    imbalance_ratio = largest_count / max(smallest_count, 1)
    chance = 1.0 / max(n_classes, 1)
    n_pairs = n_classes * (n_classes - 1) // 2
    has_missing = bool(
        split.get("classes_without_validation") or split.get("classes_without_test")
    )
    absent_val = split.get("classes_without_validation", [])
    absent_test = split.get("classes_without_test", [])
    top_k = 3 if n_classes <= 10 else 5
    top_k_value = extra.get(f"top{top_k}_accuracy", 0)

    def _ablation_row(name: str) -> dict:
        return next(
            (row for row in ablation.get("rows", []) if row.get("regime") == name),
            {},
        )

    natural_row = _ablation_row("Natural prior, all training images")
    capped_row = _ablation_row("Class-capped pool, unweighted")

    report = f"""# Cat Breed Classification with Frozen MobileNetV2 Features and Traditional Classifiers

## Abstract

This project classifies cat images into **six breed labels**. It merges two
Kaggle sources — a large 67-class breed dataset and a small 6-class breed
dataset — and keeps only the six classes they share. A **frozen,
ImageNet-pretrained MobileNetV2** network converts every image into a
1280-dimensional feature vector. Four scikit-learn classifiers — RBF support
vector machine, random forest, k-nearest neighbours, and logistic regression —
are trained on the same class-capped pool. The best model is selected on a
validation split, retrained on train+validation, and evaluated exactly once on
a held-out test split. No convolutional layer is trained or fine-tuned at any
point.

## 1. Dataset

- Sources:
  <https://www.kaggle.com/datasets/ma7555/cat-breeds-dataset> (67 classes) and
  <https://www.kaggle.com/datasets/solothok/cat-breed> (6 classes).
- Shared classes kept: **{n_classes}** (`{", ".join(sorted(counts))}`).
- Raw files after merging: **{audit.get('total_discovered_images', 0):,}**
  images in **{audit.get('breeds', 0)}** label folders.
- Valid after audit: **{audit.get('valid_images', 0):,}**.
- Unreadable: **{audit.get('unreadable_images', 0)}**; too small (<64 px):
  **{audit.get('too_small_images', 0)}**; missing: **{audit.get('missing_files', 0)}**.
- Duplicate groups: **{audit.get('duplicate_groups', 0):,}**, with
  **{audit.get('duplicate_images_removable', 0):,}** redundant copies removed.
- Duplicate groups with conflicting labels:
  **{audit.get('cross_label_duplicate_groups', 0):,}**. These are removed
  completely, because the correct label is ambiguous.

After cleaning: **{split.get('total_images', 0):,}** unique images and
**{split.get('classes', 0)}** classes.

Duplicate and near-duplicate groups are never split across train/validation/
test. The dataset's own TRAIN/TEST folders are merged and re-split by the
project protocol, so an image reused across the two source splits cannot leak.

### Class imbalance

The merged dataset is still imbalanced. The largest class is
**{largest_label}** ({largest_count:,} unique images, {_pct(largest_share)} of
the data). The smallest class is **{smallest_label}** with {smallest_count:,}
images. Median class size is {eda.get('class_size', {}).get('median', 0):.0f}
images, and the largest:smallest ratio is {imbalance_ratio:.1f}:1.

Image resolution is also modest: the median image is
{eda.get('image_width', {}).get('median', 0):.0f} ×
{eda.get('image_height', {}).get('median', 0):.0f} px, and
{eda.get('shortest_side', {}).get('below_224', 0):,} images have a shortest
side below 224 px, so MobileNetV2 upsamples them.

### Label-quality caveat

Merging increases diversity but also inherits the older source's label noise.
The 67-class source was assembled from PetFinder listings and its folder names
are not always clean; the 6-class source is small and stock-photo based. The
project keeps the six shared breed labels and documents this limitation instead
of relabeling images by hand. Some errors in the final confusion matrix are
label errors rather than model failures.

## 2. Methodology

### 2.1 Frozen feature extractor

- `tensorflow.keras.applications.MobileNetV2`
- `weights="imagenet"`, `include_top=False`, `pooling="avg"`
- input `224 × 224 × 3`, output **1280** features
- preprocessing: `mobilenet_v2.preprocess_input` ([0,255] → [-1,1])
- `trainable = False`; the network is used in inference mode only

Features are cached as float32 `.npy` arrays together with aligned metadata
CSVs, so classifier experiments do not re-run the network.

### 2.2 Split protocol

- 70 / 15 / 15 train / validation / test, seed {split.get('seed', config.SEED)}
- stratified per class and grouped by image identity and duplicate group
- achieved sizes: train **{split.get('splits', {}).get('train', 0):,}**,
  validation **{split.get('splits', {}).get('val', 0):,}**,
  test **{split.get('splits', {}).get('test', 0):,}**
- achieved ratios: {", ".join(f"{name} {_pct(value)}" for name, value in split.get('achieved_ratios', {}).items())}
- Tiny classes that cannot fill all splits are documented:
  no validation support: {", ".join(absent_val) or "none"}; no test support:
  {", ".join(absent_test) or "none"}

### 2.3 Common training pool

Exact RBF SVC is quadratic in the number of samples, so every classifier is
trained on the **same class-capped pool**: at most
{training.get('cap_per_class', config.PRIMARY_TRAIN_CAP_PER_CLASS)} images per
class, sampled with the project seed. The primary pool contains
**{training.get('common_pool_size', 0):,}** images. Validation and test always
use the full untouched splits. The final model is retrained on a
class-capped train+validation pool of
**{training.get('final_train_pool_size', 0):,}** images.

### 2.4 Classifiers

| Classifier | Configuration | Preprocessing |
|---|---|---|
| RBF SVM | `SVC(kernel="rbf", gamma="scale")`, C ∈ {{1, 10}} | standardisation |
| Random Forest | 300 trees, `max_features="sqrt"`, `class_weight="balanced_subsample"`, depth ∈ {{None, 30}} | none |
| KNN | cosine distance, distance weights, k ∈ {{5, 15}} | none |
| Logistic Regression | multinomial, `class_weight="balanced"`, C ∈ {{1, 10}} | standardisation |

### 2.5 Selection and evaluation

1. Fit both configurations of every classifier on the common training pool.
2. Score every configuration on the validation split.
3. Keep the best configuration per classifier by **macro F1**.
4. Select the overall classifier by validation macro F1.
5. Retrain it on the capped train+validation pool.
6. Evaluate **once** on the untouched test split.

Macro F1 is the primary metric because accuracy is dominated by the largest
class ({largest_label}, {_pct(largest_share)} of the data). Weighted metrics are
reported for completeness. Precision, recall, and F1 use zero division = 0.
Macro averages are computed over classes present in the evaluated split;
classes with no support are listed explicitly.

## 3. Results

### 3.1 Validation comparison

{_table(
    ["Classifier", "Best parameters", "Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1", "Train", "Predict"],
    validation_rows,
)}

![Classifier comparison](../outputs/figures/classifier_comparison.png)

### 3.2 Selected classifier

**{training.get('selected_classifier', 'n/a')}** with parameters
`{json.dumps(training.get('selected_params', {}))}`, chosen on validation with
macro F1 = **{_pct(training.get('validation_results', {}).get(training.get('selected_classifier', ''), {}).get('macro_f1', 0))}**.

### 3.3 Final test evaluation (one frozen model, no test-time tuning)

{_table(
    ["Metric", "Value"],
    [
        ["Accuracy", _pct(test_metrics.get('accuracy', 0))],
        ["Macro precision", _pct(test_metrics.get('macro_precision', 0))],
        ["Macro recall", _pct(test_metrics.get('macro_recall', 0))],
        ["Macro F1", _pct(test_metrics.get('macro_f1', 0))],
        ["Weighted precision", _pct(test_metrics.get('weighted_precision', 0))],
        ["Weighted recall", _pct(test_metrics.get('weighted_recall', 0))],
        ["Weighted F1", _pct(test_metrics.get('weighted_f1', 0))],
        ["Test images", f"{test_support:,}"],
        ["Classes present in test", str(test_classes)],
        [f"Top-{top_k} accuracy", _pct(top_k_value) if extra else "—"],
        [f"Chance accuracy (1 / {n_classes})", _pct(extra.get('chance_accuracy', chance))],
        ["Majority-class accuracy", _pct(extra.get('majority_accuracy', 0)) if extra else "—"],
        ["Majority-class macro F1", _pct(extra.get('majority_macro_f1', 0)) if extra else "—"],
        ["Training time", _seconds(test_metrics.get('train_seconds', 0))],
        ["Prediction time", _seconds(test_metrics.get('predict_seconds', 0))],
    ],
)}

![Test confusion matrix](../outputs/figures/test_confusion_matrix.png)

### 3.4 What the baselines say

The test split is imbalanced: the majority class,
**{extra.get('majority_label', largest_label)}**, is
{int(round(extra.get('majority_accuracy', 0) * test_support)):,} of
{test_support:,} images. Always predicting it therefore reaches
**{_pct(extra.get('majority_accuracy', 0))} accuracy**, but its macro F1 is
only **{_pct(extra.get('majority_macro_f1', 0))}**, because it scores zero on
the other {test_classes - 1} classes present in the test split.

The selected model reaches macro F1 =
**{_pct(test_metrics.get('macro_f1', 0))}**, {f1_gain_text}, and its
**top-{top_k} accuracy is {_pct(top_k_value)}**. This is the correct way to
read the result: the model is a useful {n_classes}-way ranker, not a
replacement for the frequent-class prior on raw accuracy.

### 3.5 Accuracy/macro-F1 trade-off under class imbalance

A controlled validation-only ablation with logistic regression separates the
effect of the training prior from the effect of the classifier:

{_table(
    ["Training / decision regime", "Accuracy", "Macro F1"],
    [[row['regime'], _pct(row['accuracy']), _pct(row['macro_f1'])] for row in ablation.get('rows', [])],
)}

On this six-class merge the imbalance is much milder
({imbalance_ratio:.1f}:1), so the training prior matters less than in the
67-class version. Natural-prior logistic regression reaches
{_pct(natural_row.get('accuracy', 0))} accuracy and
{_pct(natural_row.get('macro_f1', 0))} macro F1. Class-capping costs about
{(natural_row.get('accuracy', 0) - capped_row.get('accuracy', 0)) * 100:.1f}
points of accuracy and
{(natural_row.get('macro_f1', 0) - capped_row.get('macro_f1', 0)) * 100:.1f}
points of macro F1 for logistic regression
({_pct(capped_row.get('accuracy', 0))} /
{_pct(capped_row.get('macro_f1', 0))}); target-prior weights or prior
correction recover part of that gap. The selected SVM still reaches the best
macro F1 in the study at {_pct(test_metrics.get('macro_f1', 0))}.

The cap is kept because it gives all four classifiers the same pool and keeps
the exact RBF SVC tractable. Its cost is documented here instead of hidden.

### 3.6 Per-class results

Best five classes by F1:

{_table(["Class", "Precision", "Recall", "F1", "Support"], class_rows(best))}

Hardest five classes by F1:

{_table(["Class", "Precision", "Recall", "F1", "Support"], class_rows(worst))}

Full per-class table: `outputs/results/test_classification_report.csv`.
Per-image predictions: `outputs/results/test_predictions.csv`.

<details>
<summary>All per-class metrics</summary>

{class_rows_text}

</details>

## 4. Discussion

- **Accuracy vs macro F1.** The test set is dominated by
  {extra.get('majority_label', largest_label)}
  ({_pct(extra.get('majority_accuracy', 0))} of images). A majority-class
  predictor therefore has higher raw accuracy but macro F1 =
  {_pct(extra.get('majority_macro_f1', 0))}, versus
  {_pct(test_metrics.get('macro_f1', 0))} for the selected model. Macro F1 is
  the headline metric; top-{top_k} accuracy
  ({_pct(top_k_value)}) shows that the correct label is usually in the
  shortlist even when top-1 fails.
- **Class cap.** The cap makes the four-way comparison computationally
  feasible and reduces the {imbalance_ratio:.1f}:1 imbalance to at most
  {training.get('cap_per_class', config.PRIMARY_TRAIN_CAP_PER_CLASS)}:1 in
  training. It also means the final model does not see every available training
  image, and it creates a training/test prior shift that lowers top-1 accuracy
  (see the ablation in §3.5). This is a deliberate, documented trade-off, not
  an accidental subsample.
- **Duplicate leakage.** Exact and near-duplicate groups are kept inside one
  split. Because the two source datasets were merged before splitting, an image
  reused across the original TRAIN/TEST folders also cannot leak.
- **Label noise.** The older 67-class source was assembled from PetFinder
  listings, and some of its images are mislabeled or show a cat that also fits
  another class. American Shorthair in particular is a broad category. Some
  test errors are label errors rather than model failures.
- **Smallest class.** {smallest_label} has {smallest_count:,} unique images
  ({split.get('per_class_counts', {}).get(smallest_label, {}).get('test', 0):,}
  in test), enough for a per-class estimate but the noisiest estimate in the
  report.
- **Near-duplicate recall.** The perceptual-hash audit
  {"skipped " + str(audit.get('phash_skipped_large_buckets', 0)) + " pathological buckets (" + str(audit.get('phash_skipped_bucket_images', 0)) + " images)" if audit.get('phash_skipped_large_buckets') else "found no pathological bucket large enough to require skipping"}. MD5 duplicates are complete; near-duplicate detection is a best-effort lower bound.
- **Confidence.** SVM scores are softmax-transformed decision values and are
  not calibrated probabilities. The Streamlit app labels them as relative
  confidence.

## 5. Reproduction

```bash
python -m src.dataset --root dataset/raw_merged
python -m src.prepare
python -m src.eda
python -m src.features
python -m src.train
python -m src.evaluate_extra
python -m src.report
python -m src.predict path/to/cat.jpg --top-k 3
streamlit run app.py
```

## 6. Professor Q&A

**Why MobileNetV2 and not a larger network?**
It is small, fast, pretrained on ImageNet, and produces general-purpose
features that separate these six breeds well (see the top-{top_k} result), while
the project studies classifiers on frozen features, not network architecture.
A compact extractor keeps extraction and memory practical on a 4 GB laptop GPU.

**Why not fine-tune the CNN?**
The brief requires a frozen extractor. Fine-tuning would also require more
compute and would make the comparison about end-to-end training rather than
about traditional classifiers on fixed features.

**Why cache features?**
The {split.get('total_images', 0):,}-image extraction pass is the expensive
step. Caching makes hyperparameter experiments, reruns, and the Streamlit demo
fast and deterministic.

**Why a class cap?**
RBF SVC training is roughly quadratic in sample count and now has
{n_classes} classes ({n_pairs:,} one-vs-one problems). The cap gives all four
classifiers the same fair pool and keeps the experiment reproducible on the
available hardware.

**Why macro F1 rather than accuracy?**
The largest class is {_pct(largest_share)} of the data. Accuracy hides poor
performance on the other {n_classes - 1} classes; macro F1 weights every class
equally.

**How is leakage prevented?**
Splits are grouped by duplicate group and by source identity. Both source
datasets are merged before the split, so an image reused in the old TRAIN/TEST
folders cannot appear on both sides.

**Why are some classes missing from validation or test?**
{"In this six-class merge, every class has validation and test support." if not has_missing else "Some classes are too small for a 70/15/15 split; the split summary lists them explicitly."}

**Are the confidence scores probabilities?**
Only for random forest, KNN, and logistic regression. The SVM path uses a
softmax over decision values, which is a relative score, not a calibrated
probability.

**What are the main sources of error?**
Label noise inherited from the older 67-class source, American Shorthair being
a broad category, and images where the cat is small, occluded, or in unusual
lighting.

**What would improve the result?**
Manual label verification, collecting more images for the smaller classes,
trying stronger frozen backbones (EfficientNet), and calibrating probabilities.
Fine-tuning is the obvious next step but is out of scope here.
"""
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def update_readme(results_dir: Path = config.RESULTS_DIR) -> None:
    """Insert or replace a Results section in README.md with real numbers."""
    readme_path = config.PROJECT_ROOT / "README.md"
    if not readme_path.exists():
        return

    training = _load_json(results_dir / "training_summary.json", {})
    metrics = training.get("test_metrics", {})
    extra = _load_json(results_dir / "test_extra_metrics.json", {})
    if not metrics:
        return
    split = _load_json(config.MANIFEST_DIR / "split_summary.json", {})
    n_classes = int(split.get("classes", 0) or 0)
    top_k = 3 if n_classes <= 10 else 5
    top_k_value = extra.get(f"top{top_k}_accuracy", 0)

    validation_path = results_dir / "validation_results.csv"
    rows = []
    if validation_path.exists():
        validation = pd.read_csv(validation_path).sort_values(
            "macro_f1", ascending=False
        )
        for _, row in validation.iterrows():
            rows.append(
                f"| {row['classifier']} | {_pct(row['accuracy'])} | "
                f"{_pct(row['macro_f1'])} | {_pct(row['weighted_f1'])} |"
            )

    section = f"""## Results

Selected classifier: **{training.get('selected_classifier', 'n/a')}**
(`{json.dumps(training.get('selected_params', {}))}`), chosen on validation by
macro F1. The test split was used once, after selection.

| Test metric | Value |
|---|---|
| Accuracy | {_pct(metrics.get('accuracy', 0))} |
| Macro precision | {_pct(metrics.get('macro_precision', 0))} |
| Macro recall | {_pct(metrics.get('macro_recall', 0))} |
| Macro F1 | {_pct(metrics.get('macro_f1', 0))} |
| Weighted F1 | {_pct(metrics.get('weighted_f1', 0))} |
| Top-{top_k} accuracy | {_pct(top_k_value)} |
| Majority-class accuracy | {_pct(extra.get('majority_accuracy', 0))} |
| Majority-class macro F1 | {_pct(extra.get('majority_macro_f1', 0))} |
| Test images | {int(metrics.get('n_samples', 0)):,} |
| Final training pool | {training.get('final_train_pool_size', 0):,} images |
| Training time | {_seconds(metrics.get('train_seconds', 0))} |
| Prediction time | {_seconds(metrics.get('predict_seconds', 0))} |

Validation comparison (best configuration per classifier):

| Classifier | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
{chr(10).join(rows)}

Reading the numbers: the test set is dominated by one class, so always
predicting it gives {_pct(extra.get('majority_accuracy', 0))} accuracy but only
{_pct(extra.get('majority_macro_f1', 0))} macro F1. The selected model reaches
{_pct(metrics.get('macro_f1', 0))} macro F1 and {_pct(top_k_value)}
top-{top_k} accuracy. Macro F1 and top-{top_k} are the informative metrics here;
see [`docs/report.md`](docs/report.md) for the full accuracy/F1 trade-off
analysis.

Full write-up: [`docs/report.md`](docs/report.md). Presentation outline:
[`docs/presentation_outline.md`](docs/presentation_outline.md).

"""

    text = readme_path.read_text(encoding="utf-8")
    if "## Results" in text:
        start = text.index("## Results")
        next_heading = text.find("\n## ", start + 1)
        if next_heading == -1:
            text = text[:start] + section
        else:
            text = text[:start] + section + text[next_heading + 1 :]
    else:
        marker = "## Structure"
        if marker in text:
            text = text.replace(marker, section + marker, 1)
        else:
            text = text.rstrip() + "\n\n" + section
    readme_path.write_text(text, encoding="utf-8")


def build_presentation_outline(
    training: dict[str, Any],
    docs_dir: Path = DOCS_DIR,
    extra: dict[str, Any] | None = None,
) -> str:
    selected = training.get("selected_classifier", "the selected classifier")
    metrics = training.get("test_metrics", {})
    extra = extra or {}
    split = _load_json(config.MANIFEST_DIR / "split_summary.json", {})
    audit = _load_json(config.MANIFEST_DIR / "audit_summary.json", {})
    n_classes = int(split.get("classes", 0) or 0)
    top_k = 3 if n_classes <= 10 else 5
    top_k_value = extra.get(f"top{top_k}_accuracy", 0)
    outline = f"""# Presentation outline (10–12 slides)

1. **Title** — Cat breed classification with frozen MobileNetV2 features.
2. **Problem** — {n_classes} breeds; merging two sources; class imbalance.
3. **Dataset audit** — {audit.get('total_discovered_images', 0):,} raw images;
   corruption, size, duplicates; cleaned to {split.get('total_images', 0):,}.
4. **Leakage-safe split** — merged before splitting, grouped by duplicate
   group; 70/15/15.
5. **Method** — frozen MobileNetV2 → 1280-D vector → four scikit-learn
   classifiers; no CNN training.
6. **Experimental protocol** — common
   {training.get('cap_per_class', 500)}/class pool, validation-based selection,
   single final test evaluation.
7. **Validation comparison** — accuracy vs macro F1 for SVM, RF, KNN, LR.
8. **Selected model** — {selected}.
9. **Test results** — accuracy {_pct(metrics.get('accuracy', 0))}, macro F1
   {_pct(metrics.get('macro_f1', 0))}, weighted F1
   {_pct(metrics.get('weighted_f1', 0))}, top-{top_k}
   {_pct(top_k_value)}.
10. **Baselines and imbalance** — majority-class accuracy
    {_pct(extra.get('majority_accuracy', 0))} but macro F1
    {_pct(extra.get('majority_macro_f1', 0))}; why macro F1 and top-{top_k} are
    the honest metrics.
11. **Confusion matrix and per-class errors** — label noise and the smallest
    class; live demo of `predict_cat_breed()` and the Streamlit app.
12. **Limitations and future work** — label quality, class cap, calibration,
    fine-tuning, stronger backbones.
"""
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "presentation_outline.md").write_text(outline, encoding="utf-8")
    return outline


def main() -> None:
    report = build_report()
    training = _load_json(config.RESULTS_DIR / "training_summary.json", {})
    extra = _load_json(config.RESULTS_DIR / "test_extra_metrics.json", {})
    build_presentation_outline(training, extra=extra)
    update_readme()
    print(f"Wrote {DOCS_DIR / 'report.md'} ({len(report):,} characters)")
    print(f"Wrote {DOCS_DIR / 'presentation_outline.md'}")
    print("Updated README.md Results section")


if __name__ == "__main__":
    main()
