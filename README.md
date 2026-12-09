# Water Quality Prediction and Analysis

> **Disclaimer:** This is an educational model and NOT a substitute for official laboratory water testing or regulatory drinking-water standards (WHO, EPA, BIS).

## Overview

A reproducible, leakage-free binary classification project predicting water potability (`0` = Non-potable, `1` = Potable) from nine physicochemical water measurements. Every preprocessing step (`SimpleImputer`, `StandardScaler`) is encapsulated inside `sklearn.pipeline.Pipeline` objects fitted strictly on training folds, with `RANDOM_STATE = 42` throughout.

## Live link -> https://ors-water-probability.onrender.com

## Dataset

- **Source:** Kaggle *Water Potability* (`data/water_potability.csv`, 3276 cleaned rows: 2620 train / 656 test; see [data/README.md](data/README.md)).
- **Features (9 numeric):** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`.
- **Target:** `Potability` (`0` = Non-potable, `1` = Potable).
- **Known properties:** Substantial missingness in `ph`, `Sulfate`, and `Trihalomethanes`; class imbalance; weak linear correlations between individual features and `Potability`.

## Folder structure

```text
ORS/
├── .agent/                      # GSD workflow scripts & skills
├── .planning/                   # GSD project, roadmap, state, and phase plans/verifications
├── .coderabbit.yaml
├── .gitignore
├── RALPH_LOG.md                 # Iterative verify_all.py verification log
├── REVIEW_LOG.md                # CodeRabbit & manual review log
├── README.md
├── requirements.txt
├── data/
│   ├── README.md
│   └── water_potability.csv     # User-provided dataset (git-ignored)
├── notebooks/
│   └── water_potability_analysis.ipynb
├── scripts/
│   └── verify_all.py            # Phase 0-7/8 single-source-of-truth verifier
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_utils.py
│   ├── plots.py
│   ├── pipelines.py
│   ├── evaluate.py
│   ├── train.py
│   ├── predict.py
│   └── build_notebook.py
├── api/
│   ├── __init__.py
│   ├── main.py                  # FastAPI service (/health, /model-info, /predict, /predict-batch)
│   └── schemas.py               # Pydantic validation schemas
├── models/                      # Saved .joblib pipelines and model_metadata.json
├── reports/
│   ├── figures/                 # 150-dpi EDA & evaluation PNGs
│   ├── model_comparison.csv
│   ├── metrics.json
│   └── feature_importance.csv
└── tests/
    ├── __init__.py
    ├── test_api.py
    └── test_pipeline.py
```

## Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Register Jupyter kernel
python -m ipykernel install --user --name water-potability --display-name "Python (water-potability)"
```

## How to run

```powershell
# Train all pipelines, tune via 5-fold CV, evaluate once on test, save models & reports
python -m src.train

# Run demonstration predictions (complete sample + missing ph/Sulfate sample)
python -m src.predict --demo

# Predict a custom sample from CLI flags
python -m src.predict --ph 7.2 --Hardness 195 --Solids 20000 --Chloramines 7.0 --Sulfate 330 --Conductivity 420 --Organic_carbon 14 --Trihalomethanes 66 --Turbidity 4.0

# Build and execute the full analysis notebook
python -m src.build_notebook

# Open the executed notebook interactively
jupyter notebook notebooks/water_potability_analysis.ipynb

# Run tests and automated verification
pytest -q
python scripts/verify_all.py --phase 8

# Start the FastAPI prediction server (interactive docs at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload
```

## API

The FastAPI service in [api/main.py](api/main.py) loads `models/best_model.joblib` and `models/model_metadata.json` once at startup via `lifespan` and reuses `src/predict.py` inference logic (returning HTTP `503` if artifacts are missing, and HTTP `422` for out-of-range or unknown inputs).

- **Start server:** `uvicorn api.main:app --reload`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **CORS:** Configured via `ORS_CORS_ORIGINS` (comma-separated, defaults to `http://localhost`).
- **Endpoints:** `GET /health`, `GET /model-info`, `POST /predict`, `POST /predict-batch` (1–100 samples).

### `curl` Example

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"ph": 7.2, "Hardness": 195.0, "Solids": 20000.0, "Chloramines": 7.0, "Sulfate": 330.0, "Conductivity": 420.0, "Organic_carbon": 14.0, "Trihalomethanes": 66.0, "Turbidity": 4.0}'
```

### Python `requests` Example

```python
import requests

payload = {
    "ph": None,
    "Hardness": 195.0,
    "Solids": 20000.0,
    "Chloramines": 7.0,
    "Sulfate": None,
    "Conductivity": 420.0,
    "Organic_carbon": 14.0,
    "Trihalomethanes": 66.0,
    "Turbidity": 4.0,
}
resp = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
print(resp.status_code, resp.json())
```

## Workflow tools used

- **GSD (Get Shit Done):** Structured project planning, requirements traceability, and phase execution logs in `.planning/`.
- **Ralph Loop:** Automated verification loop (`scripts/verify_all.py --phase N`) checking structure, leakage absence, model outputs, notebook execution, and tests, logged in [RALPH_LOG.md](RALPH_LOG.md).
- **CodeRabbit CLI:** Independent automated code review (`coderabbit review`) before phase commits, with labelled manual reviews when free-tier limits applied, logged in [REVIEW_LOG.md](REVIEW_LOG.md).
- **Antigravity:** Autonomous engineering environment orchestrating implementation, terminal verification, and documentation.

## Results

Full tabular metrics live in [reports/model_comparison.csv](reports/model_comparison.csv), [reports/metrics.json](reports/metrics.json), and [notebooks/water_potability_analysis.ipynb](notebooks/water_potability_analysis.ipynb).

### Model Comparison (Generated from `reports/model_comparison.csv`)

| model | cv_f1 | train_f1 | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.4179 | 0.4466 | 0.5305 | 0.4217 | 0.5469 | 0.4762 | 0.5488 |
| decision_tree | 0.5348 | 0.7615 | 0.6006 | 0.4901 | 0.5820 | 0.5321 | 0.6297 |
| random_forest | 0.5540 | 0.9942 | 0.6540 | 0.5681 | 0.4727 | 0.5160 | 0.6630 |
| dummy_most_frequent | 0.0000 | 0.0000 | 0.6098 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

- **Selected Best Model (highest 5-fold training CV F1):** `random_forest` (`cv_f1 = 0.5540`)
- **Best Model Held-Out Test Performance:** accuracy `0.6540`, precision `0.5681`, recall `0.4727`, F1 `0.5160`, ROC-AUC `0.6630` (vs. `dummy_most_frequent` accuracy `0.6098`, F1 `0.0000`).
- **Top 5 Features (Permutation F1 on Test Set):** `Sulfate, ph, Solids, Hardness, Chloramines`
- **Top 5 Features (Random Forest Gini):** `ph, Sulfate, Hardness, Chloramines, Solids`

### Feature Importance Summary (Generated from `reports/feature_importance.csv`)

| feature | decision_tree_importance | random_forest_importance | best_model_permutation_f1_mean | best_model_permutation_f1_std |
| --- | --- | --- | --- | --- |
| ph | 0.2016 | 0.1398 | 0.0710 | 0.0132 |
| Sulfate | 0.1332 | 0.1339 | 0.0972 | 0.0178 |
| Hardness | 0.1408 | 0.1220 | 0.0345 | 0.0130 |
| Chloramines | 0.1424 | 0.1177 | 0.0262 | 0.0137 |
| Solids | 0.0815 | 0.1121 | 0.0389 | 0.0090 |
| Conductivity | 0.0825 | 0.0962 | 0.0012 | 0.0110 |
| Turbidity | 0.0748 | 0.0946 | -0.0067 | 0.0114 |
| Organic_carbon | 0.0593 | 0.0929 | 0.0199 | 0.0086 |
| Trihalomethanes | 0.0838 | 0.0907 | 0.0077 | 0.0090 |

Modest test accuracy (0.6540) on this split is consistent with published leakage-free benchmarks on this dataset, where linear correlations with `Potability` are weak.

## Methodology

1. **Inspection & Cleaning (`src/data_utils.py`):** Range-validate measurements (`ph` in `[0, 14]`, all others `>= 0`, non-finite values converted to `NaN`), drop rows missing `Potability`, cast target to `int`, and deduplicate after normalization. Missing values are intentionally **not** imputed here.
2. **EDA (`src/plots.py`):** Six 150-dpi exploratory figures generated on cleaned data (`class_balance.png`, `missing_values.png`, `feature_distributions.png`, `boxplots_by_potability.png`, `correlation_heatmap.png`, `feature_vs_target_means.png`).
3. **Leakage-Safe Split & Pipelines (`src/pipelines.py`):** Stratified 80/20 `train_test_split` (`random_state=42`) performed **before** any imputation or scaling. Three pipelines (`logistic_regression` with `StandardScaler`, `decision_tree`, `random_forest`, all with `SimpleImputer(strategy="median")` and `class_weight="balanced"`) are tuned via 5-fold `StratifiedKFold` `GridSearchCV(scoring="f1")`.
4. **Single-Pass Evaluation (`src/evaluate.py`):** Model selection relies strictly on training CV F1; held-out test metrics, confusion matrices, ROC curves, and permutation importance (`n_repeats=10`) are computed once at the end alongside a `DummyClassifier(strategy="most_frequent")` baseline.

## Limitations and disclaimer

- **Weak feature-label signal:** Individual linear correlations with `Potability` are near zero; these baseline and tuned models achieved modest accuracy on this split without leakage.
- **Unclear label origin:** The Kaggle benchmark dataset does not document field sampling provenance or exact ground-truth criteria.
- **Missing critical hazards:** Microbiological pathogens (e.g., *E. coli*, coliforms), heavy metals (lead, arsenic, mercury), and nitrates/pesticides are absent.
- **Univariate median imputation:** Substantial missingness (`ph`, `Sulfate`, `Trihalomethanes`) is imputed via training-fold medians without multivariate chemistry modeling.
- **No spatiotemporal metadata:** Sampling time, season, treatment plant, and location are unknown.
- **Asymmetric error cost:** False positives (classifying unsafe water as potable) carry the highest real-world risk.
- **Single split variance:** Metrics come from a single stratified 80/20 holdout split (656 test samples).
- **Educational disclaimer:** Classroom screening exercise only—NOT a substitute for certified laboratory testing or WHO/EPA/BIS drinking-water standards.

## References

1. Patel, J., et al. *A Machine Learning-Based Water Potability Prediction Model by Using SMOTE and Explainable AI*. PubMed Central (`PMC9514946`).
2. Patel, S., et al. *Water Potability Prediction Using Machine Learning*. Research Square preprint, DOI: `10.21203/RS.3.RS-2965961/V1`.
3. Kaggle *Water Potability* Dataset (`water_potability.csv`).
4. scikit-learn Documentation (`Pipeline`, `SimpleImputer`, `GridSearchCV`, `StratifiedKFold`, `permutation_importance`).

## Notes

- CodeRabbit CLI v0.9.9 outputs plain text by default (so `--plain` is omitted in favor of `coderabbit review --uncommitted --fresh`). During Phases 3–5, the CodeRabbit free-tier rate limit window was active, so structured manual reviews were logged in [REVIEW_LOG.md](REVIEW_LOG.md).
- `Data/` was normalized to lowercase `data/` via a two-step rename in Phase 0 without modifying `water_potability.csv`.
