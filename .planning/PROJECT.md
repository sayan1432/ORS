# Water Quality Prediction and Analysis

## What This Is

A complete, reproducible binary classification machine learning project in `C:\ORS` predicting water potability (`0` = not potable, `1` = potable) from nine physicochemical water measurements (`data/water_potability.csv`). Strictly an educational screening exercise, NOT a substitute for official laboratory water testing or standards (WHO, EPA, BIS).

## Core Value

Zero data leakage, full reproducibility (`RANDOM_STATE = 42`), honest reporting of modest (~60–70%) real-world accuracy, and automated verification at every phase via `scripts/verify_all.py`.

## Requirements

### Validated

- ✓ Dataset `data/water_potability.csv` present locally (3,276 rows, 10 expected columns) — existing

### Active

- [ ] **P0-01**: Scaffold folder structure, `.venv`, `requirements.txt` (`>=` mins), Jupyter kernel `water-potability`, `.gitignore`, `.coderabbit.yaml`, `RALPH_LOG.md`, `REVIEW_LOG.md`, and `scripts/verify_all.py` (Phases 0–7 checks)
- [ ] **P1-01**: Implement `src/config.py`, `src/data_utils.py` (leakage-free loading, inspection, cleaning without imputation, stratified 80/20 split), and `data/README.md`
- [ ] **P2-01**: Implement `src/plots.py` generating 6 EDA 150-dpi PNG figures in `reports/figures/`
- [ ] **P3-01**: Implement `src/pipelines.py` with leakage-safe `SimpleImputer` -> `[StandardScaler]` -> Classifier pipelines, baseline CV, and 5-fold stratified F1 `GridSearchCV`
- [ ] **P4-01**: Implement `src/evaluate.py` producing `reports/model_comparison.csv` (including `DummyClassifier` baseline), `reports/metrics.json`, `reports/feature_importance.csv`, confusion matrices, ROC curves, and permutation importance
- [ ] **P5-01**: Implement `src/train.py` and `src/predict.py` (CLI + `--demo` + missing feature handling + educational disclaimer) saving `models/*.joblib` and `models/model_metadata.json`
- [ ] **P6-01**: Implement `src/build_notebook.py` generating and executing `notebooks/water_potability_analysis.ipynb` with all 15 required sections, dynamic metrics, limitations, and references
- [ ] **P7-01**: Implement `tests/test_pipeline.py` (synthetic unit/integration tests) and `README.md` (with programmatic metrics), and pass the Final Acceptance Gate

### Out of Scope

- XGBoost, SHAP, imbalanced-learn, or external model libraries beyond the approved stack — restricted by project rules
- Imputing or scaling before `train_test_split` — strictly forbidden (data leakage)
- Hardcoding or inventing metric numbers in docs/notebooks — all numbers derived programmatically from `metrics.json` or runtime code
- Clinical/regulatory water safety certification — educational screening exercise only

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Leakage-safe `Pipeline` (`SimpleImputer` inside CV/fit) | Prevent test/fold median leakage into training folds | — Pending |
| Model selection by 5-fold stratified CV F1 (class 1) | Handles ~61/39 class imbalance fairly without touching test set | — Pending |
| `RANDOM_STATE = 42` everywhere | Deterministic splits, CV folds, and tree ensembles | — Pending |
| Honest reporting + `DummyClassifier` baseline | Dataset has weak feature-label correlations; realistic ~60–70% accuracy | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition**:
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions

---
*Last updated: 2026-12-09 after initialization*
