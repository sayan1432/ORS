# Roadmap: Water Quality Prediction and Analysis

## Overview

End-to-end, leakage-safe binary classification pipeline for Kaggle's Water Potability dataset (`data/water_potability.csv`) built across 9 verified phases (Phases 0–8), gated by `scripts/verify_all.py`, Ralph loops, CodeRabbit reviews, and atomic per-phase git commits.

## Phases

- [x] **Phase 0: Scaffold, Environment, Tooling** - Project layout, `.venv`, requirements, ipykernel, `.gitignore`, `.coderabbit.yaml`, `verify_all.py`
- [x] **Phase 1: Data Loading, Inspection, Cleaning** - `src/config.py`, `src/data_utils.py` (no imputation), `data/README.md`
- [x] **Phase 2: Visualization** - `src/plots.py` producing 6 EDA figures in `reports/figures/`
- [x] **Phase 3: Pipelines, CV, Tuning** - `src/pipelines.py` with LR/DT/RF leakage-safe pipelines and 5-fold stratified F1 `GridSearchCV`
- [x] **Phase 4: Evaluation and Feature Importance** - `src/evaluate.py` producing metrics, comparison table with dummy baseline, plots, and importances
- [x] **Phase 5: Train Script, Sample Prediction, Saved Models** - `src/train.py`, `src/predict.py`, saved `models/*.joblib` and `models/model_metadata.json`
- [x] **Phase 6: Notebook** - `src/build_notebook.py` building and executing `notebooks/water_potability_analysis.ipynb`
- [x] **Phase 7: Tests, README, Final Gate** - `tests/test_pipeline.py`, `README.md`, fresh-run test, and Final Acceptance Gate
- [x] **Phase 8: FastAPI Backend** - `api/` prediction service (`schemas.py`, `main.py`) and `tests/test_api.py`

## Phase Details

### Phase 0: Scaffold, Environment, Tooling
**Goal**: Initialize repository skeleton, Python `.venv`, Jupyter kernel, review/verification harness (`scripts/verify_all.py`), and logs.
**Depends on**: Nothing (first phase)
**Requirements**: [REQ-00]
**Success Criteria**:
  1. All required folders and placeholder files exist
  2. `.venv` has all dependencies installed and `water-potability` kernel registered
  3. `python scripts/verify_all.py --phase 0` exits 0
**Plans**: 1 plan

Plans:
- [x] 00-01: Scaffold project structure, environment, `.coderabbit.yaml`, and `scripts/verify_all.py`

### Phase 1: Data Loading, Inspection, Cleaning
**Goal**: Implement central config and leakage-free data loading, inspection, cleaning (no imputation), and stratified splitting.
**Depends on**: Phase 0
**Requirements**: [REQ-01]
**Success Criteria**:
  1. `data_utils.py` loads, inspects, cleans (without imputing), and splits with stratification and zero row overlap
  2. `python scripts/verify_all.py --phase 1` exits 0
**Plans**: 1 plan

Plans:
- [x] 01-01: Implement `src/config.py`, `src/data_utils.py`, and `data/README.md`

### Phase 2: Visualization
**Goal**: Generate 6 clear 150-dpi exploratory data analysis PNGs in `reports/figures/`.
**Depends on**: Phase 1
**Requirements**: [REQ-02]
**Success Criteria**:
  1. All 6 EDA figures generated in `reports/figures/` and > 5 KB each
  2. `python scripts/verify_all.py --phase 2` exits 0
**Plans**: 1 plan

Plans:
- [x] 02-01: Implement `src/plots.py` and generate EDA visualizations

### Phase 3: Pipelines, CV, Tuning
**Goal**: Build leakage-safe sklearn pipelines for Logistic Regression, Decision Tree, and Random Forest with baseline CV and 5-fold stratified F1 GridSearchCV.
**Depends on**: Phase 1
**Requirements**: [REQ-03]
**Success Criteria**:
  1. All 3 pipelines fit on training slices containing NaNs
  2. Parameter grids and `tune_model` use `StratifiedKFold(5, shuffle=True, random_state=42)` and `scoring="f1"`
  3. `python scripts/verify_all.py --phase 3` exits 0
**Plans**: 1 plan

Plans:
- [x] 03-01: Implement `src/pipelines.py` with baselines and `GridSearchCV` tuning

### Phase 4: Evaluation and Feature Importance
**Goal**: Evaluate models on held-out test data, compare against DummyClassifier baseline, select best model by training CV F1, and compute feature/permutation importances.
**Depends on**: Phase 2, Phase 3
**Requirements**: [REQ-04]
**Success Criteria**:
  1. `reports/model_comparison.csv`, `reports/metrics.json`, `reports/feature_importance.csv`, confusion matrices, and ROC curves exist and are valid
  2. `python scripts/verify_all.py --phase 4` exits 0
**Plans**: 1 plan

Plans:
- [x] 04-01: Implement `src/evaluate.py` and evaluation plot helpers

### Phase 5: Train Script, Sample Prediction, Saved Models
**Goal**: Provide end-to-end `src/train.py` and `src/predict.py` CLI (`--demo` + missing-value handling + disclaimer) saving serialized pipelines and metadata.
**Depends on**: Phase 4
**Requirements**: [REQ-05]
**Success Criteria**:
  1. `python -m src.train` saves all 4 `.joblib` artifacts and `model_metadata.json`
  2. `python -m src.predict --demo` outputs predictions with the educational disclaimer and handles `ph=None`
  3. `python scripts/verify_all.py --phase 5` exits 0
**Plans**: 1 plan

Plans:
- [x] 05-01: Implement `src/train.py` and `src/predict.py`

### Phase 6: Notebook
**Goal**: Programmatically generate and execute `notebooks/water_potability_analysis.ipynb` with all 15 sections, zero error cells, dynamic metrics, limitations, and references.
**Depends on**: Phase 5
**Requirements**: [REQ-06]
**Success Criteria**:
  1. Notebook builds and executes cleanly via `nbconvert` with zero error cells and all code cells executed
  2. `python scripts/verify_all.py --phase 6` exits 0
**Plans**: 1 plan

Plans:
- [x] 06-01: Implement `src/build_notebook.py` and execute notebook

### Phase 7: Tests, README, Final Gate
**Goal**: Add synthetic `pytest` test suite, complete `README.md` with programmatic metrics, pass fresh-run test and Final Acceptance Gate.
**Depends on**: Phase 6
**Requirements**: [REQ-07]
**Success Criteria**:
  1. `pytest -q` passes with zero failures
  2. `README.md` contains all required sections and runtime-derived metrics
  3. Fresh-run test and `python scripts/verify_all.py --phase 7` exit 0 with clean git status
**Plans**: 1 plan

Plans:
- [x] 07-01: Implement `tests/test_pipeline.py`, `README.md`, and run Final Acceptance Gate

### Phase 8: FastAPI Backend
**Goal**: Serve the trained water potability pipeline via a validated FastAPI backend (`api/schemas.py`, `api/main.py`) with `TestClient` tests (`tests/test_api.py`) and `verify_all.py --phase 8` checks.
**Depends on**: Phase 7
**Requirements**: [REQ-08]
**Success Criteria**:
  1. `GET /health`, `GET /model-info`, `POST /predict`, and `POST /predict-batch` behave according to spec with 422 validation and 503 if model missing
  2. `tests/test_api.py` passes and `python scripts/verify_all.py --phase 8` exits 0
**Plans**: 1 plan

Plans:
- [x] 08-01: Implement `api/__init__.py`, `api/schemas.py`, `api/main.py`, `tests/test_api.py`, and extend `verify_all.py`

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 0. Scaffold, Environment, Tooling | 1/1 | Complete | 2026-12-09 |
| 1. Data Loading, Inspection, Cleaning | 1/1 | Complete | 2026-12-09 |
| 2. Visualization | 1/1 | Complete | 2026-12-09 |
| 3. Pipelines, CV, Tuning | 1/1 | Complete | 2026-12-09 |
| 4. Evaluation and Feature Importance | 1/1 | Complete | 2026-12-09 |
| 5. Train Script, Sample Prediction, Saved Models | 1/1 | Complete | 2026-12-09 |
| 6. Notebook | 1/1 | Complete | 2026-12-09 |
| 7. Tests, README, Final Gate | 1/1 | Complete | 2026-12-09 |
| 8. FastAPI Backend | 1/1 | Complete | 2026-12-09 |
