# Cat Breed Classification Using Transfer Learning and Traditional Machine Learning

University Machine Learning project.

The pipeline uses a **frozen MobileNetV2** network from TensorFlow/Keras as an
image feature extractor and four **scikit-learn** classifiers for the final
breed prediction:

1. Support Vector Machine with an RBF kernel
2. Random Forest
3. K-Nearest Neighbors
4. Logistic Regression

The pretrained network is never trained or fine-tuned. It only converts each
image into a 1280-dimensional feature vector.

## Dataset

Two Kaggle sources are merged, keeping only the **six classes they share**:

- <https://www.kaggle.com/datasets/ma7555/cat-breeds-dataset> (67 classes)
- <https://www.kaggle.com/datasets/solothok/cat-breed> (6 classes, TRAIN/TEST)

The merged dataset is built at:

```text
dataset/raw_merged/<label>/*.jpg
```

The merge script copies the six matching folders from both sources with
`old_` / `new_` filename prefixes, so the two sources never collide. The
original 67-class raw data and artifacts are kept under `archive/67class/`.

### Merged classes

| Label | Old source | New source | Raw total |
|---|---:|---:|---:|
| american_shorthair | 5,295 | 250 | 5,545 |
| bengal | 2,477 | 250 | 2,727 |
| maine_coon | 1,418 | 250 | 1,668 |
| ragdoll | 2,669 | 250 | 2,919 |
| scottish_fold | 380 | 250 | 630 |
| sphinx | 209 | 249 | 458 |
| **Total** | **12,448** | **1,499** | **13,947** |

The new dataset's own TRAIN/TEST folders are **merged and re-split** by the
project protocol. This is deliberate: an image reused across the original
TRAIN and TEST folders would otherwise leak into evaluation.

> **Not committed to Git:** the raw images, the merged image tree
> (`dataset/raw_merged/`, ~316 MB), and the cached feature arrays
> (`features/*.npy`, ~68 MB). They are large and fully rebuildable with the
> commands below. The trained classifier (`models/best_classifier.joblib`) is
> included, so the Streamlit demo works from a fresh clone.

### Verified audit results

The full audit scanned all **13,947** merged images:

- **13,943** valid images; 0 unreadable and 4 images smaller than 64 px
- **562** duplicate groups with **614** redundant images removed
- 1 duplicate group contains images filed under different labels; the whole
  group is dropped because the label is ambiguous
- **13,328** unique images after cleaning, still in 6 classes

The audit also computes a 64-bit perceptual hash (pHash) for near-duplicate
detection. Exact MD5 duplicates are complete; near-duplicate detection is a
best-effort lower bound.

### Cleaning and split policy

- **Deduplicate first**: keep one representative image per duplicate group,
  choosing the largest image.
- **Drop ambiguous duplicates**: if a duplicate group spans labels, remove the
  whole group.
- **Split 70 / 15 / 15** with seed 42, stratified per class.
- **Group before splitting**: a duplicate group never crosses train/val/test,
  and each merged image keeps a unique identity.
- All 6 classes have validation and test support.

After cleaning:

| Label | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| american_shorthair | 3,587 | 769 | 769 | 5,125 |
| bengal | 1,884 | 404 | 404 | 2,692 |
| maine_coon | 1,109 | 238 | 237 | 1,584 |
| ragdoll | 1,996 | 428 | 428 | 2,852 |
| scottish_fold | 439 | 94 | 94 | 627 |
| sphinx | 314 | 67 | 67 | 448 |
| **Total** | **9,329** | **2,000** | **1,999** | **13,328** |

Achieved ratios: **70.00% / 15.01% / 15.00%**.

### Class imbalance

The largest class is american_shorthair (38.45% of the data); the smallest is
sphinx (448 images). The largest:smallest ratio is **11.4:1**, far milder than
the 67-class version.

### Label-quality caveat

Merging increases diversity but also inherits the older source's label noise.
The 67-class source was assembled from PetFinder listings and its folder names
are not always clean; the 6-class source is small and stock-photo based. The
project keeps the six shared breed labels and documents this limitation instead
of relabeling images by hand.

## Results

Selected classifier: **svm_rbf**
(`{"C": 1.0}`), chosen on validation by
macro F1. The test split was used once, after selection.

| Test metric | Value |
|---|---|
| Accuracy | 73.64% |
| Macro precision | 72.77% |
| Macro recall | 77.49% |
| Macro F1 | 74.41% |
| Weighted F1 | 73.84% |
| Top-3 accuracy | 96.90% |
| Majority-class accuracy | 38.47% |
| Majority-class macro F1 | 9.26% |
| Test images | 1,999 |
| Final training pool | 2,881 images |
| Training time | 10.1 s |
| Prediction time | 7.2 s |

Validation comparison (best configuration per classifier):

| Classifier | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| svm_rbf | 74.60% | 74.93% | 74.69% |
| random_forest | 70.35% | 71.00% | 69.93% |
| knn | 70.80% | 70.92% | 70.28% |
| logistic_regression | 67.25% | 66.54% | 67.65% |

Reading the numbers: the test set is dominated by one class, so always
predicting it gives 38.47% accuracy but only
9.26% macro F1. The selected model reaches
74.41% macro F1 and 96.90%
top-3 accuracy. Macro F1 and top-3 are the informative metrics here;
see [`docs/report.md`](docs/report.md) for the full accuracy/F1 trade-off
analysis.

Full write-up: [`docs/report.md`](docs/report.md). Presentation outline:
[`docs/presentation_outline.md`](docs/presentation_outline.md).

## Comparing the 67-class and 6-class runs

The first attempt used all 67 Kaggle labels and reached only **21.2% accuracy /
14.8% macro F1**, with 21 of 66 classes at F1 = 0. The merged six-class run
reaches **73.6% accuracy / 74.4% macro F1**. The figures and a ready-to-speak
script are in
[`docs/comparison_talking_points.md`](docs/comparison_talking_points.md):

| Figure | What it shows |
|---|---|
| [`67class_problem_diagnosis.png`](outputs/figures/67class_problem_diagnosis.png) | Per-class F1 collapse, misleading accuracy, 51,010:1 imbalance |
| [`before_after_metrics.png`](outputs/figures/before_after_metrics.png) | Headline metric gains (+52 to +60 points) |
| [`shared_breeds_f1.png`](outputs/figures/shared_breeds_f1.png) | Same six breeds: 7–58% → 61–89% F1 |
| [`comparison_dashboard.png`](outputs/figures/comparison_dashboard.png) | One-slide 2×2 summary |

The comparison deliberately notes that fewer classes make the task easier
(chance accuracy rises from 1.5% to 16.7%); the apples-to-apples evidence is
the per-class F1 of the shared breeds, not headline accuracy alone.

## Structure

```text
Cat-Breed-Classification/
├── archive/67class/          # preserved 67-class data and artifacts
├── dataset/
│   ├── raw/                  # the 6-class Kaggle archive
│   ├── raw_merged/           # merged six-class training pool
│   └── manifests/            # audit, clean manifest, splits
├── features/                 # cached 1280-D MobileNetV2 features
├── models/                   # saved classifier + label encoder
├── notebooks/
├── outputs/
│   ├── figures/              # EDA and evaluation figures
│   └── results/              # metrics, reports, predictions
├── src/
│   ├── config.py             # paths, seed, split and model settings
│   ├── dataset.py            # discovery, validation, duplicate audit
│   ├── prepare.py            # cleaning + stratified grouped split
│   ├── eda.py                # exploratory figures and statistics
│   ├── features.py           # frozen MobileNetV2 extraction + cache
│   ├── train.py              # tuning, selection, final evaluation
│   ├── evaluate_extra.py     # baselines, top-k, imbalance analysis
│   ├── report.py             # report + README generation from results
│   └── predict.py            # predict_cat_breed()
├── tests/                    # deterministic split/cap unit tests
├── app.py                    # Streamlit demo
├── requirements.txt
└── README.md
```

## Environment

Verified in this project:

- Python 3.12.15 (project-local `.venv`)
- TensorFlow 2.22.0, Keras 3.15.1
- scikit-learn 1.9.1, NumPy 2.2.6, pandas 3.1.2
- NVIDIA GeForce RTX 3050 Ti Laptop GPU detected by TensorFlow

TensorFlow GPU support is installed through the `tensorflow[and-cuda]` extra on
Linux. The project does not use PyTorch.

The GPU is used for **feature extraction only**. The classifiers are
scikit-learn CPU implementations; GPU does not speed them up.

Check that TensorFlow can see the GPU:

```bash
.venv/bin/python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
```

## End-to-end pipeline

Run the commands from the project root with the project venv active.

```bash
# 1. Audit the merged dataset (cached validation/hash pass)
python -m src.dataset --root dataset/raw_merged

# 2. Clean duplicates and build the grouped 70/15/15 split
python -m src.prepare

# 3. Exploratory figures and statistics
python -m src.eda

# 4. Frozen MobileNetV2 features for train/val/test
python -m src.features

# 5. Train the four classifiers, select on validation, test once
python -m src.train

# 6. Baselines, top-k accuracy, imbalance analysis
python -m src.evaluate_extra

# 7. Generate docs/report.md and the presentation outline
python -m src.report

# 8. Before/after figures vs the preserved 67-class run
#    (requires the local archive/67class results)
python -m src.compare_experiments

# 9. Predict a single image
python -m src.predict path/to/cat.jpg --top-k 3

# 10. Optional Streamlit demo
streamlit run app.py
```

Artifacts:

- `dataset/manifests/clean_manifest.csv`
- `dataset/manifests/splits/{train,val,test}.csv`
- `dataset/manifests/split_summary.json`
- `features/{split}_features.npy` and `features/{split}_meta.csv`
- `models/best_classifier.joblib` and `models/label_encoder.joblib`
- `outputs/results/validation_results.csv`
- `outputs/results/test_metrics.json`
- `outputs/results/test_predictions.csv`
- `outputs/results/comparison_67_vs_6.json`
- `outputs/figures/*.png`

## Stages

All stages are implemented and have been run on the merged six-class dataset:

- Stage 1: project skeleton and dataset download
- Stage 2: TensorFlow GPU environment verification
- Stage 3: exploratory analysis
- Stage 4: cleaning and grouped split
- Stage 5–6: feature extraction and caching
- Stage 7–8: classifier training and final evaluation
- Stage 9–10: prediction function and Streamlit app
- Stage 11: written report and presentation outline (`docs/`)

## Tests

```bash
python -m unittest discover -s tests
```

The tests cover the tiny-class allocation rules, deterministic class capping,
split ratios, label count, and leakage guards.
