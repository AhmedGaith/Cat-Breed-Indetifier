# Talking points: 67 classes → 6 classes

**One-sentence story.** The first model's problem was the label set, not the
classifier: with the *same* frozen MobileNetV2 features and the *same*
classifier family, cleaning the labels took macro F1 from **14.8%** to
**74.4%**, and the six shared breeds improved by **31–64 F1 points**.

## Figure 1 — `67class_problem_diagnosis.png`

*Why the first model failed.*

- **Left:** classes ranked by test F1. **21 of 66** evaluated classes had
  **F1 = 0**, and the median class F1 was only **0.10**. Most classes were
  never learned.
- **Middle:** the majority class (Domestic Short Hair) was **42.0%** of the
  test set. Always predicting it beat the model on accuracy (**42.0%** vs
  **21.2%**), while its macro F1 was **0.9%**. Accuracy was hiding the failure;
  the model's macro F1 was **14.8%**.
- **Right:** class sizes spanned **51,010:1** (largest class vs a 1-image class).
  After merging and cleaning the shared six, the ratio is **11.4:1**.
- **Label noise:** **580** duplicate groups contained images filed under
  *different* labels. Those groups were dropped because the correct label is
  ambiguous — direct evidence that the ground truth itself was noisy.

## Figure 2 — `before_after_metrics.png`

*The headline improvement.*

| Metric | 67 classes | 6 classes | Change |
|---|---:|---:|---:|
| Accuracy | 21.2% | 73.6% | +52.4 pts |
| Macro precision | 14.4% | 72.8% | +58.4 pts |
| Macro recall | 20.5% | 77.5% | +57.0 pts |
| Macro F1 | 14.8% | 74.4% | +59.6 pts |
| Weighted F1 | 18.6% | 73.8% | +55.2 pts |

**Caveat to say out loud:** fewer classes mechanically raise chance accuracy
(1.5% → 16.7%), so the headline gain is partly a change in task difficulty.
The rigorous evidence is Figure 1 (why it failed) and Figure 3 (same breeds,
same model).

## Figure 3 — `shared_breeds_f1.png`

*The apples-to-apples comparison.* These six labels exist in both datasets:

| Breed | 67-class F1 | 6-class F1 | Gain |
|---|---:|---:|---:|
| American Shorthair | 7.2% | 71.0% | +64 pts |
| Maine Coon | 18.2% | 61.1% | +43 pts |
| Scottish Fold | 21.7% | 66.1% | +44 pts |
| Ragdoll | 33.0% | 84.2% | +51 pts |
| Bengal | 40.0% | 75.0% | +35 pts |
| Sphynx | 57.8% | 89.1% | +31 pts |

Even the *best* class in the 67-class run (Sphynx, 57.8%) improves by 31 points.
This isolates the effect of the training set: same classes, same features,
same SVM family.

## Figure 4 — `comparison_dashboard.png`

One-slide summary for questions: per-class F1 distribution, headline metrics,
shared-breed dumbbell, and class imbalance in a single 2×2 panel.

## What changed and what did not

**Changed:** merged two Kaggle sources, kept the six shared breeds, removed
duplicates and conflicting-label groups, re-split 70/15/15 leakage-safely,
and reduced imbalance from 51,010:1 to 11.4:1.

**Did not change:** frozen ImageNet MobileNetV2, 1,280-D features, the four
scikit-learn classifiers, and the validation-based selection protocol.

So the improvement is attributable to **label and task quality**, not to a
stronger network or fine-tuning.

## If someone asks: "Isn't six classes just an easier problem?"

Yes, partly — and that is why the slide does not rely on accuracy alone:

1. Chance accuracy rises from 1.5% to 16.7%, so some gain is expected.
2. The per-class F1 of the *same six breeds* rose from 7–58% to 61–89%.
3. The 67-class model had 21 classes at F1 = 0 and a 42% majority class that
   beat it on accuracy — the old task was also ill-posed.

## Numbers cheat sheet

| | 67 classes | 6 classes |
|---|---:|---:|
| Test images | 18,200 | 1,999 |
| Chance accuracy | 1.49% | 16.67% |
| Majority-class accuracy | 42.04% | 38.47% |
| Majority-class macro F1 | 0.90% | 9.26% |
| Accuracy | 21.19% | 73.64% |
| Macro F1 | 14.81% | 74.41% |
| Top-k accuracy | 58.15% (top-5) | 96.90% (top-3) |
| Zero-F1 classes | 21 / 66 | 0 / 6 |
| Median class F1 | 9.85% | 73.0% |
| Imbalance (largest:smallest) | 51,010:1 | 11.4:1 |
| Training time | 724.5 s (18,594 pool) | 10.1 s (2,881 pool) |
| Prediction time | 620.3 s | 7.2 s |
