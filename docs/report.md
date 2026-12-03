# Cat Breed Classification with Frozen MobileNetV2 Features and Traditional Classifiers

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
- Shared classes kept: **6** (`american_shorthair, bengal, maine_coon, ragdoll, scottish_fold, sphinx`).
- Raw files after merging: **13,947**
  images in **6** label folders.
- Valid after audit: **13,943**.
- Unreadable: **0**; too small (<64 px):
  **4**; missing: **0**.
- Duplicate groups: **562**, with
  **614** redundant copies removed.
- Duplicate groups with conflicting labels:
  **1**. These are removed
  completely, because the correct label is ambiguous.

After cleaning: **13,328** unique images and
**6** classes.

Duplicate and near-duplicate groups are never split across train/validation/
test. The dataset's own TRAIN/TEST folders are merged and re-split by the
project protocol, so an image reused across the two source splits cannot leak.

### Class imbalance

The merged dataset is still imbalanced. The largest class is
**american_shorthair** (5,125 unique images, 38.45% of
the data). The smallest class is **sphinx** with 448
images. Median class size is 2138
images, and the largest:smallest ratio is 11.4:1.

Image resolution is also modest: the median image is
300 ×
291 px, and
2,413 images have a shortest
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

- 70 / 15 / 15 train / validation / test, seed 42
- stratified per class and grouped by image identity and duplicate group
- achieved sizes: train **9,329**,
  validation **2,000**,
  test **1,999**
- achieved ratios: train 70.00%, val 15.01%, test 15.00%
- Tiny classes that cannot fill all splits are documented:
  no validation support: none; no test support:
  none

### 2.3 Common training pool

Exact RBF SVC is quadratic in the number of samples, so every classifier is
trained on the **same class-capped pool**: at most
500 images per
class, sampled with the project seed. The primary pool contains
**2,753** images. Validation and test always
use the full untouched splits. The final model is retrained on a
class-capped train+validation pool of
**2,881** images.

### 2.4 Classifiers

| Classifier | Configuration | Preprocessing |
|---|---|---|
| RBF SVM | `SVC(kernel="rbf", gamma="scale")`, C ∈ {1, 10} | standardisation |
| Random Forest | 300 trees, `max_features="sqrt"`, `class_weight="balanced_subsample"`, depth ∈ {None, 30} | none |
| KNN | cosine distance, distance weights, k ∈ {5, 15} | none |
| Logistic Regression | multinomial, `class_weight="balanced"`, C ∈ {1, 10} | standardisation |

### 2.5 Selection and evaluation

1. Fit both configurations of every classifier on the common training pool.
2. Score every configuration on the validation split.
3. Keep the best configuration per classifier by **macro F1**.
4. Select the overall classifier by validation macro F1.
5. Retrain it on the capped train+validation pool.
6. Evaluate **once** on the untouched test split.

Macro F1 is the primary metric because accuracy is dominated by the largest
class (american_shorthair, 38.45% of the data). Weighted metrics are
reported for completeness. Precision, recall, and F1 use zero division = 0.
Macro averages are computed over classes present in the evaluated split;
classes with no support are listed explicitly.

## 3. Results

### 3.1 Validation comparison

| Classifier | Best parameters | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Train | Predict |
|---|---|---|---|---|---|---|---|---|
| svm_rbf | C=1.0 | 74.60% | 72.54% | 78.77% | 74.93% | 74.69% | 9.2 s | 7.3 s |
| random_forest | n_estimators=300, max_depth=None | 70.35% | 68.57% | 75.44% | 71.00% | 69.93% | 9.1 s | 0.1 s |
| knn | n_neighbors=15 | 70.80% | 69.38% | 75.11% | 70.92% | 70.28% | 0.0 s | 0.2 s |
| logistic_regression | C=1.0 | 67.25% | 64.14% | 72.46% | 66.54% | 67.65% | 1.5 s | 0.0 s |

![Classifier comparison](../outputs/figures/classifier_comparison.png)

### 3.2 Selected classifier

**svm_rbf** with parameters
`{"C": 1.0}`, chosen on validation with
macro F1 = **74.93%**.

### 3.3 Final test evaluation (one frozen model, no test-time tuning)

| Metric | Value |
|---|---|
| Accuracy | 73.64% |
| Macro precision | 72.77% |
| Macro recall | 77.49% |
| Macro F1 | 74.41% |
| Weighted precision | 75.59% |
| Weighted recall | 73.64% |
| Weighted F1 | 73.84% |
| Test images | 1,999 |
| Classes present in test | 6 |
| Top-3 accuracy | 96.90% |
| Chance accuracy (1 / 6) | 16.67% |
| Majority-class accuracy | 38.47% |
| Majority-class macro F1 | 9.26% |
| Training time | 10.1 s |
| Prediction time | 7.2 s |

![Test confusion matrix](../outputs/figures/test_confusion_matrix.png)

### 3.4 What the baselines say

The test split is imbalanced: the majority class,
**american_shorthair**, is
769 of
1,999 images. Always predicting it therefore reaches
**38.47% accuracy**, but its macro F1 is
only **9.26%**, because it scores zero on
the other 5 classes present in the test split.

The selected model reaches macro F1 =
**74.41%**, 8× the majority baseline, and its
**top-3 accuracy is 96.90%**. This is the correct way to
read the result: the model is a useful 6-way ranker, not a
replacement for the frequent-class prior on raw accuracy.

### 3.5 Accuracy/macro-F1 trade-off under class imbalance

A controlled validation-only ablation with logistic regression separates the
effect of the training prior from the effect of the classifier:

| Training / decision regime | Accuracy | Macro F1 |
|---|---|---|
| Natural prior, all training images | 72.85% | 71.86% |
| Class-capped pool, unweighted | 67.60% | 67.53% |
| Class-capped pool, class_weight='balanced' | 67.55% | 67.37% |
| Class-capped + target-prior weights | 68.85% | 68.69% |
| Class-capped + prior correction at prediction | 69.80% | 69.92% |

On this six-class merge the imbalance is much milder
(11.4:1), so the training prior matters less than in the
67-class version. Natural-prior logistic regression reaches
72.85% accuracy and
71.86% macro F1. Class-capping costs about
5.2
points of accuracy and
4.3
points of macro F1 for logistic regression
(67.60% /
67.53%); target-prior weights or prior
correction recover part of that gap. The selected SVM still reaches the best
macro F1 in the study at 74.41%.

The cap is kept because it gives all four classifiers the same pool and keeps
the exact RBF SVC tractable. Its cost is documented here instead of hidden.

### 3.6 Per-class results

Best five classes by F1:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| sphinx | 87.14% | 91.04% | 89.05% | 67 |
| ragdoll | 89.27% | 79.67% | 84.20% | 428 |
| bengal | 66.86% | 85.40% | 75.00% | 404 |
| american_shorthair | 79.97% | 63.85% | 71.01% | 769 |
| scottish_fold | 58.06% | 76.60% | 66.06% | 94 |

Hardest five classes by F1:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| maine_coon | 55.29% | 68.35% | 61.13% | 237 |
| scottish_fold | 58.06% | 76.60% | 66.06% | 94 |
| american_shorthair | 79.97% | 63.85% | 71.01% | 769 |
| bengal | 66.86% | 85.40% | 75.00% | 404 |
| ragdoll | 89.27% | 79.67% | 84.20% | 428 |

Full per-class table: `outputs/results/test_classification_report.csv`.
Per-image predictions: `outputs/results/test_predictions.csv`.

<details>
<summary>All per-class metrics</summary>

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| maine_coon | 55.29% | 68.35% | 61.13% | 237 |
| scottish_fold | 58.06% | 76.60% | 66.06% | 94 |
| american_shorthair | 79.97% | 63.85% | 71.01% | 769 |
| bengal | 66.86% | 85.40% | 75.00% | 404 |
| ragdoll | 89.27% | 79.67% | 84.20% | 428 |
| sphinx | 87.14% | 91.04% | 89.05% | 67 |

</details>

## 4. Discussion

- **Accuracy vs macro F1.** The test set is dominated by
  american_shorthair
  (38.47% of images). A majority-class
  predictor therefore has higher raw accuracy but macro F1 =
  9.26%, versus
  74.41% for the selected model. Macro F1 is
  the headline metric; top-3 accuracy
  (96.90%) shows that the correct label is usually in the
  shortlist even when top-1 fails.
- **Class cap.** The cap makes the four-way comparison computationally
  feasible and reduces the 11.4:1 imbalance to at most
  500:1 in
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
- **Smallest class.** sphinx has 448 unique images
  (67
  in test), enough for a per-class estimate but the noisiest estimate in the
  report.
- **Near-duplicate recall.** The perceptual-hash audit
  found no pathological bucket large enough to require skipping. MD5 duplicates are complete; near-duplicate detection is a best-effort lower bound.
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
features that separate these six breeds well (see the top-3 result), while
the project studies classifiers on frozen features, not network architecture.
A compact extractor keeps extraction and memory practical on a 4 GB laptop GPU.

**Why not fine-tune the CNN?**
The brief requires a frozen extractor. Fine-tuning would also require more
compute and would make the comparison about end-to-end training rather than
about traditional classifiers on fixed features.

**Why cache features?**
The 13,328-image extraction pass is the expensive
step. Caching makes hyperparameter experiments, reruns, and the Streamlit demo
fast and deterministic.

**Why a class cap?**
RBF SVC training is roughly quadratic in sample count and now has
6 classes (15 one-vs-one problems). The cap gives all four
classifiers the same fair pool and keeps the experiment reproducible on the
available hardware.

**Why macro F1 rather than accuracy?**
The largest class is 38.45% of the data. Accuracy hides poor
performance on the other 5 classes; macro F1 weights every class
equally.

**How is leakage prevented?**
Splits are grouped by duplicate group and by source identity. Both source
datasets are merged before the split, so an image reused in the old TRAIN/TEST
folders cannot appear on both sides.

**Why are some classes missing from validation or test?**
In this six-class merge, every class has validation and test support.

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
