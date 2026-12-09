---
phase: 04-evaluation-feature-importance
plan: 01
status: complete
---

# Phase 4 Summary: Evaluation and Feature Importance

- Extended `src/plots.py` with `plot_confusion_matrices`, `plot_roc_curves`, and `plot_feature_importances`.
- Implemented `src/evaluate.py` with `evaluate_model`, `select_best_model` (by training CV F1), `build_comparison_table` (including `DummyClassifier(most_frequent)`), `compute_feature_importances` (DT/RF Gini + test-set permutation F1 with `n_repeats=10`), and `run_evaluation`.
- Generated `reports/model_comparison.csv`, `reports/feature_importance.csv`, `reports/metrics.json`, and evaluation figures (`confusion_matrices.png`, `roc_curves.png`, `tree_feature_importance.png`, `permutation_importance.png`).
- Selected best model on training CV F1: `random_forest` (`cv_f1 = 0.5540`, `test_accuracy = 0.6540`, `test_roc_auc = 0.6630`).
