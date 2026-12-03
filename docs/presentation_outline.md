# Presentation outline (10–12 slides)

1. **Title** — Cat breed classification with frozen MobileNetV2 features.
2. **Problem** — 6 breeds; merging two sources; class imbalance.
3. **Dataset audit** — 13,947 raw images;
   corruption, size, duplicates; cleaned to 13,328.
4. **Leakage-safe split** — merged before splitting, grouped by duplicate
   group; 70/15/15.
5. **Method** — frozen MobileNetV2 → 1280-D vector → four scikit-learn
   classifiers; no CNN training.
6. **Experimental protocol** — common
   500/class pool, validation-based selection,
   single final test evaluation.
7. **Validation comparison** — accuracy vs macro F1 for SVM, RF, KNN, LR.
8. **Selected model** — svm_rbf.
9. **Test results** — accuracy 73.64%, macro F1
   74.41%, weighted F1
   73.84%, top-3
   96.90%.
10. **Baselines and imbalance** — majority-class accuracy
    38.47% but macro F1
    9.26%; why macro F1 and top-3 are
    the honest metrics.
11. **Confusion matrix and per-class errors** — label noise and the smallest
    class; live demo of `predict_cat_breed()` and the Streamlit app.
12. **Limitations and future work** — label quality, class cap, calibration,
    fine-tuning, stronger backbones.
