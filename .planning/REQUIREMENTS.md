# Requirements: Water Quality Prediction and Analysis

## v1 Requirements

### Phase 0 — Scaffold, Environment, Tooling
- [x] **REQ-00**: Project skeleton, `.venv`, `requirements.txt` (`>=` minimums), `water-potability` ipykernel, `.gitignore`, `.coderabbit.yaml`, `RALPH_LOG.md`, `REVIEW_LOG.md`, `scripts/verify_all.py`

### Phase 1 — Data Loading, Inspection, Cleaning
- [x] **REQ-01**: `src/config.py`, `src/data_utils.py` (no imputation), `data/README.md`, stratified 80/20 split (`RANDOM_STATE=42`)

### Phase 2 — Exploratory Visualization
- [x] **REQ-02**: `src/plots.py` generating 6 150-dpi EDA PNGs in `reports/figures/`

### Phase 3 — Pipelines, CV, Tuning
- [x] **REQ-03**: `src/pipelines.py` with LR/DT/RF leakage-safe pipelines, param grids, baseline CV, and `GridSearchCV` (`scoring="f1"`, 5-fold stratified CV)

### Phase 4 — Evaluation & Feature Importance
- [x] **REQ-04**: `src/evaluate.py` generating `reports/model_comparison.csv` (+ `DummyClassifier`), `reports/metrics.json`, `reports/feature_importance.csv`, confusion matrices, ROC curves, and permutation importance

### Phase 5 — Train Script, Sample Prediction, Saved Models
- [x] **REQ-05**: `src/train.py` and `src/predict.py` saving `models/*.joblib` and `models/model_metadata.json`, CLI `--demo` with disclaimer and missing-value handling

### Phase 6 — Notebook
- [x] **REQ-06**: `src/build_notebook.py` building and executing `notebooks/water_potability_analysis.ipynb` with 15+ markdown sections, zero errors, dynamic f-strings, limitations, references

### Phase 7 — Tests, README, Final Acceptance Gate
- [x] **REQ-07**: `tests/test_pipeline.py` (synthetic DataFrames), `README.md` with programmatic metrics, fresh-run reproducibility check, and clean git history

### Phase 8 — FastAPI Backend
- [x] **REQ-08**: `api/__init__.py`, `api/schemas.py`, `api/main.py`, `tests/test_api.py`, and `verify_all.py --phase 8` checks

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| REQ-00 | Phase 0 | Complete |
| REQ-01 | Phase 1 | Complete |
| REQ-02 | Phase 2 | Complete |
| REQ-03 | Phase 3 | Complete |
| REQ-04 | Phase 4 | Complete |
| REQ-05 | Phase 5 | Complete |
| REQ-06 | Phase 6 | Complete |
| REQ-07 | Phase 7 | Complete |
| REQ-08 | Phase 8 | Complete |
