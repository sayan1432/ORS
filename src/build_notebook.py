"""Programmatically build and execute the Water Quality Analysis Jupyter notebook."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from src.config import NOTEBOOKS_DIR


def _resolve_kernel_spec() -> tuple[str, str]:
    """Select the water-potability kernelspec if registered, else python3."""
    manager = KernelSpecManager()
    specs = manager.find_kernel_specs()
    if "water-potability" in specs:
        return "water-potability", "Python (water-potability)"
    return "python3", "Python 3"


def build_notebook(output_path: Path | None = None) -> Path:
    """Create notebooks/water_potability_analysis.ipynb with all 15 sections."""
    target = (
        Path(output_path)
        if output_path is not None
        else NOTEBOOKS_DIR / "water_potability_analysis.ipynb"
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    kernel_name, display_name = _resolve_kernel_spec()
    cells = [
        # Section 1: Title, Objective, Dataset, Disclaimer
        new_markdown_cell(
            "# 1. Water Quality Prediction and Analysis\n\n"
            "**WHAT:** End-to-end binary classification workflow predicting water "
            "`Potability` (`0` = Non-potable, `1` = Potable) from nine physicochemical "
            "measurements in `data/water_potability.csv`.\n\n"
            "**WHY:** Establish a reproducible, leakage-free baseline comparing linear "
            "and tree-based models on noisy real-world screening measurements.\n\n"
            "> **Disclaimer:** This is an educational model and NOT a substitute for "
            "official laboratory water testing or regulatory standards (WHO, EPA, BIS)."
        ),
        # Section 2: Imports and Configuration
        new_markdown_cell(
            "## 2. Imports and Project Configuration\n\n"
            "**WHAT:** Add the repository root to `sys.path` and import centralized "
            "constants, utilities, plotting, pipeline, evaluation, and prediction "
            "helpers from `src/`.\n\n"
            "**WHY:** Keeping one shared code path across scripts, tests, and the "
            "notebook prevents drift and guarantees `RANDOM_STATE = 42` everywhere."
        ),
        new_code_cell(
            "import json\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "import joblib\n"
            "import pandas as pd\n"
            "from IPython.display import Image, Markdown, display\n\n"
            "cwd = Path.cwd().resolve()\n"
            "PROJECT_ROOT = next(\n"
            "    (p for p in (cwd, *cwd.parents) if (p / 'src').is_dir()),\n"
            "    cwd,\n"
            ")\n"
            "if str(PROJECT_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.config import (\n"
            "    DATA_PATH, DISCLAIMER_TEXT, FEATURE_COLUMNS, FIGURES_DIR,\n"
            "    MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COLUMN, TEST_SIZE,\n"
            ")\n"
            "from src.data_utils import (\n"
            "    clean_data, inspect_data, load_data, print_inspection, split_data,\n"
            ")\n"
            "from src.evaluate import run_evaluation\n"
            "from src.pipelines import build_pipelines, fit_baseline_models, get_param_grids, tune_all_models\n"
            "from src.plots import generate_all_eda_plots\n"
            "from src.predict import predict_sample\n\n"
            "print(f'Project root: {PROJECT_ROOT}')\n"
            "print(f'Seed: {RANDOM_STATE}, Test size: {TEST_SIZE}')\n"
            "print(DISCLAIMER_TEXT)"
        ),
        # Section 3: Loading and Inspection
        new_markdown_cell(
            "## 3. Data Loading and Initial Inspection\n\n"
            "**WHAT:** Load `data/water_potability.csv`, verify the 10 expected columns, "
            "and compute shape, missing counts, duplicates, and class balance.\n\n"
            "**WHY:** Identifying missingness (`ph`, `Sulfate`, `Trihalomethanes`) and "
            "class imbalance upfront informs both cleaning and metric selection."
        ),
        new_code_cell(
            "raw_df = load_data(DATA_PATH)\n"
            "inspection = inspect_data(raw_df)\n"
            "print_inspection(inspection)\n"
            "display(raw_df.head())\n"
            "display(pd.DataFrame(inspection['describe']).T)"
        ),
        # Section 4: Cleaning (No Imputation)
        new_markdown_cell(
            "## 4. Data Cleaning (Without Imputation)\n\n"
            "**WHAT:** Remove exact duplicates (after range normalization), convert "
            "physically impossible or non-finite values to `NaN`, drop any rows missing "
            "`Potability`, and cast the target to `int`.\n\n"
            "**WHY:** Imputation is **deliberately NOT performed here**. Computing "
            "medians on the full dataset before splitting would leak test-set "
            "distribution information into training features. All imputation happens "
            "strictly inside `sklearn` pipelines fitted on training folds only."
        ),
        new_code_cell(
            "cleaned_df, clean_log = clean_data(raw_df)\n"
            "print('Cleaning log:', json.dumps(clean_log, indent=2))\n"
            "display(Markdown(\n"
            "    f\"- Rows before cleaning: **{clean_log['initial_rows']}**; \"\n"
            "    f\"final rows: **{clean_log['final_rows']}**\\n\"\n"
            "    f\"- Duplicates removed: **{clean_log['duplicates_removed']}**; \"\n"
            "    f\"out-of-range values set to NaN: **{clean_log['total_out_of_range_set_nan']}**\\n\"\n"
            "    f\"- Remaining feature NaNs preserved for pipeline imputation: \"\n"
            "    f\"**{clean_log['remaining_missing_values']}**\"\n"
            "))"
        ),
        # Section 5: EDA Charts with Observations
        new_markdown_cell(
            "## 5. Exploratory Data Analysis (EDA)\n\n"
            "**WHAT:** Generate and inspect six 150-dpi exploratory plots on the "
            "cleaned dataset covering class balance, missingness, feature distributions, "
            "boxplots by potability, correlations, and standardized class means.\n\n"
            "**WHY:** Visualizing feature overlap and linear correlations checks "
            "whether individual measurements separate potable from non-potable samples."
        ),
        new_code_cell(
            "eda_paths = generate_all_eda_plots(cleaned_df, output_dir=FIGURES_DIR)\n"
            "for fig_path in eda_paths:\n"
            "    print(f'Figure: {fig_path.name}')\n"
            "    display(Image(filename=str(fig_path)))\n\n"
            "corrs = cleaned_df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()[TARGET_COLUMN].drop(TARGET_COLUMN)\n"
            "max_abs_corr_feat = corrs.abs().idxmax()\n"
            "max_abs_corr_val = float(corrs[max_abs_corr_feat])\n"
            "c0_pct = inspection['class_percent'].get(0, 0.0)\n"
            "c1_pct = inspection['class_percent'].get(1, 0.0)\n"
            "display(Markdown(\n"
            "    f\"**EDA Observations (computed at runtime):**\\n\"\n"
            "    f\"- Target imbalance: Non-potable (0) = **{c0_pct:.2f}%**, \"\n"
            "    f\"Potable (1) = **{c1_pct:.2f}%**.\\n\"\n"
            "    f\"- Missingness concentrates in `Sulfate` ({inspection['missing_percent']['Sulfate']:.2f}%), \"\n"
            "    f\"`ph` ({inspection['missing_percent']['ph']:.2f}%), and \"\n"
            "    f\"`Trihalomethanes` ({inspection['missing_percent']['Trihalomethanes']:.2f}%).\\n\"\n"
            "    f\"- Univariate Pearson correlations with `Potability` are very weak: \"\n"
            "    f\"strongest linear correlation is `{max_abs_corr_feat}` ({max_abs_corr_val:+.4f}).\"\n"
            "))"
        ),
        # Section 6: Train/Test Split
        new_markdown_cell(
            "## 6. Stratified Train / Test Split\n\n"
            "**WHAT:** Split the cleaned data 80/20 (`test_size=0.2`, `random_state=42`, "
            "`stratify=y`) before any imputation, scaling, or model fitting.\n\n"
            "**WHY:** Locking the test set away first guarantees unbiased evaluation "
            "and preserves identical class proportions across splits."
        ),
        new_code_cell(
            "x_train, x_test, y_train, y_test = split_data(cleaned_df)\n"
            "overlap = len(set(x_train.index).intersection(set(x_test.index)))\n"
            "train_pos_rate = float(y_train.mean()) * 100.0\n"
            "test_pos_rate = float(y_test.mean()) * 100.0\n"
            "display(Markdown(\n"
            "    f\"- `X_train`: **{x_train.shape}**, `X_test`: **{x_test.shape}**\\n\"\n"
            "    f\"- Row overlap: **{overlap}**\\n\"\n"
            "    f\"- Potable class rate: Train = **{train_pos_rate:.2f}%**, \"\n"
            "    f\"Test = **{test_pos_rate:.2f}%**\"\n"
            "))"
        ),
        # Section 7: Pipelines and Leakage Explanation
        new_markdown_cell(
            "## 7. Leakage-Safe Pipelines and Hyperparameter Grids\n\n"
            "**WHAT:** Inspect the three `sklearn.pipeline.Pipeline` definitions "
            "(`logistic_regression`, `decision_tree`, `random_forest`) and their "
            "`GridSearchCV` search spaces.\n\n"
            "**WHY:** Embedding median imputation (and feature scaling for Logistic "
            "Regression) inside each `Pipeline` ensures cross-validation folds only "
            "compute medians/means/variances from their own training folds, never from "
            "validation or test samples."
        ),
        new_code_cell(
            "pipelines = build_pipelines(random_state=RANDOM_STATE)\n"
            "print('Pipeline steps:', {name: list(pipe.named_steps.keys()) for name, pipe in pipelines.items()})\n"
            "grids = get_param_grids()\n"
            "print('Parameter search grids:')\n"
            "print(json.dumps(grids, indent=2))"
        ),
        # Section 8: Baseline then Tuned CV Results
        new_markdown_cell(
            "## 8. Baseline and Tuned 5-Fold Stratified CV Results\n\n"
            "**WHAT:** Run untuned 5-fold stratified CV baselines on the training set, "
            "followed by `GridSearchCV` optimizing `f1` for the potable class (`1`).\n\n"
            "**WHY:** Comparing untuned baselines against tuned pipelines quantifies "
            "whether hyperparameter search improves cross-validated generalization "
            "without touching the test set."
        ),
        new_code_cell(
            "baseline_results = fit_baseline_models(x_train, y_train, random_state=RANDOM_STATE)\n"
            "tuned_results = tune_all_models(x_train, y_train, random_state=RANDOM_STATE)\n\n"
            "cv_rows = []\n"
            "for name in tuned_results:\n"
            "    base = baseline_results[name]\n"
            "    tuned = tuned_results[name]\n"
            "    cv_rows.append({\n"
            "        'model': name,\n"
            "        'baseline_cv_f1': round(float(base['cv_f1']), 4),\n"
            "        'tuned_cv_f1': round(float(tuned.best_score_), 4),\n"
            "        'delta_cv_f1': round(float(tuned.best_score_) - float(base['cv_f1']), 4),\n"
            "        'best_params': json.dumps(tuned.best_params_),\n"
            "    })\n"
            "display(pd.DataFrame(cv_rows))"
        ),
        # Section 9: Held-Out Test Evaluation
        new_markdown_cell(
            "## 9. Held-Out Test Evaluation and Baseline Comparison\n\n"
            "**WHAT:** Evaluate all three tuned pipelines alongside a "
            "`DummyClassifier(strategy='most_frequent')` baseline on the held-out "
            "test set, and plot confusion matrices and ROC curves.\n\n"
            "**WHY:** Comparing against a majority-class dummy baseline reveals how "
            "much genuine signal the models learn beyond always predicting the majority class."
        ),
        new_code_cell(
            "metrics_payload = run_evaluation(\n"
            "    baseline_results=baseline_results,\n"
            "    tuned_results=tuned_results,\n"
            "    x_train=x_train,\n"
            "    y_train=y_train,\n"
            "    x_test=x_test,\n"
            "    y_test=y_test,\n"
            "    reports_dir=REPORTS_DIR,\n"
            "    figures_dir=FIGURES_DIR,\n"
            ")\n"
            "comp_df = pd.read_csv(REPORTS_DIR / 'model_comparison.csv')\n"
            "display(comp_df)\n"
            "display(Image(filename=str(FIGURES_DIR / 'confusion_matrices.png')))\n"
            "display(Image(filename=str(FIGURES_DIR / 'roc_curves.png')))"
        ),
        # Section 10: Best Model and Precision vs Recall
        new_markdown_cell(
            "## 10. Best Model Selection & Precision vs. Recall Trade-off\n\n"
            "**WHAT:** Examine the winning model chosen by training CV F1 and analyze "
            "its false-positive vs. false-negative error counts.\n\n"
            "**WHY:** In drinking-water screening, a **false positive** (predicting "
            "`Potable` when water is actually unsafe) is the most dangerous error "
            "because contaminated water could be consumed; therefore precision and "
            "confusion-matrix false positives matter as much as overall accuracy."
        ),
        new_code_cell(
            "best_name = metrics_payload['best_model']\n"
            "best_test = metrics_payload['best_model_test_metrics']\n"
            "cm = best_test['confusion_matrix']\n"
            "tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]\n"
            "display(Markdown(\n"
            "    f\"- **Selected Best Model (by 5-fold CV F1):** `{best_name}` \"\n"
            "    f\"(CV F1 = **{metrics_payload['best_cv_f1']:.4f}**)\\n\"\n"
            "    f\"- **Test Metrics:** Accuracy = **{best_test['accuracy']:.4f}**, \"\n"
            "    f\"Precision = **{best_test['precision']:.4f}**, \"\n"
            "    f\"Recall = **{best_test['recall']:.4f}**, \"\n"
            "    f\"F1 = **{best_test['f1']:.4f}**, \"\n"
            "    f\"ROC-AUC = **{best_test['roc_auc']:.4f}**\\n\"\n"
            "    f\"- **Confusion Matrix Breakdown:** TN={tn}, FP={fp} (unsafe water \"\n"
            "    f\"flagged potable — critical risk), FN={fn}, TP={tp}.\"\n"
            "))"
        ),
        # Section 11: Feature Importance
        new_markdown_cell(
            "## 11. Feature Importance and Permutation Importance\n\n"
            "**WHAT:** Inspect Decision Tree / Random Forest Gini importances and "
            "test-set permutation importance (`n_repeats=10`, `scoring='f1'`) for the "
            "best model.\n\n"
            "**WHY:** Comparing Gini split importance with out-of-sample permutation "
            "F1 drop shows which measurements actually drive test-set discrimination "
            "and whether importances differ by large or modest margins."
        ),
        new_code_cell(
            "fi_df = pd.read_csv(REPORTS_DIR / 'feature_importance.csv')\n"
            "display(fi_df)\n"
            "display(Image(filename=str(FIGURES_DIR / 'tree_feature_importance.png')))\n"
            "display(Image(filename=str(FIGURES_DIR / 'permutation_importance.png')))\n"
            "rf_range = float(fi_df['random_forest_importance'].max() - fi_df['random_forest_importance'].min())\n"
            "top_rf = fi_df.iloc[0]['feature']\n"
            "top_perm = fi_df.sort_values('best_model_permutation_f1_mean', ascending=False).iloc[0]['feature']\n"
            "display(Markdown(\n"
            "    f\"Note that Random Forest Gini importances span a narrow range \"\n"
            "    f\"(**{rf_range:.4f}** between top feature `{top_rf}` and lowest feature), \"\n"
            "    f\"confirming that no single chemical feature dominates potability prediction. \"\n"
            "    f\"Top test-set permutation feature: `{top_perm}`.\"\n"
            "))"
        ),
        # Section 12: Save, Reload, and Sample Predictions
        new_markdown_cell(
            "## 12. Model Persistence, Reload, and Sample Predictions\n\n"
            "**WHAT:** Reload `models/best_model.joblib`, inspect `models/model_metadata.json`, "
            "and run `predict_sample` on both a complete sample and a sample missing `ph` "
            "and `Sulfate`.\n\n"
            "**WHY:** Verifying round-trip serialization confirms inference works "
            "identically from disk with `predict_proba` and built-in pipeline imputation."
        ),
        new_code_cell(
            "from datetime import datetime, timezone\n"
            "import sklearn\n\n"
            "best_model_path = MODELS_DIR / 'best_model.joblib'\n"
            "meta_path = MODELS_DIR / 'model_metadata.json'\n"
            "joblib.dump(tuned_results[best_name].best_estimator_, best_model_path)\n"
            "meta_obj = {\n"
            "    'best_model': best_name,\n"
            "    'best_cv_f1': metrics_payload['best_cv_f1'],\n"
            "    'best_params': metrics_payload['tuned_cv'][best_name]['best_params'],\n"
            "    'feature_order': FEATURE_COLUMNS,\n"
            "    'trained_at_utc': datetime.now(timezone.utc).isoformat(),\n"
            "    'sklearn_version': sklearn.__version__,\n"
            "    'random_state': RANDOM_STATE,\n"
            "    'test_metrics': best_test,\n"
            "    'all_test_metrics': metrics_payload['test_metrics'],\n"
            "    'disclaimer': DISCLAIMER_TEXT,\n"
            "}\n"
            "meta_path.write_text(json.dumps(meta_obj, indent=2), encoding='utf-8')\n\n"
            "reloaded_model = joblib.load(best_model_path)\n"
            "metadata = json.loads(meta_path.read_text(encoding='utf-8'))\n"
            "print('Reloaded pipeline steps:', list(reloaded_model.named_steps.keys()))\n"
            "print('Saved best_model metadata:', metadata['best_model'], '| sklearn:', metadata['sklearn_version'])\n\n"
            "sample_complete = {\n"
            "    'ph': 7.2, 'Hardness': 195.0, 'Solids': 20000.0,\n"
            "    'Chloramines': 7.0, 'Sulfate': 330.0, 'Conductivity': 420.0,\n"
            "    'Organic_carbon': 14.0, 'Trihalomethanes': 66.0, 'Turbidity': 4.0,\n"
            "}\n"
            "sample_partial = dict(sample_complete, ph=None, Sulfate=None)\n"
            "res_complete = predict_sample(sample_complete)\n"
            "res_partial = predict_sample(sample_partial)\n"
            "print('Complete sample:', res_complete)\n"
            "print('Partial sample :', res_partial)\n"
            "print(DISCLAIMER_TEXT)"
        ),
        # Section 13: Answers to the 5 Guiding Questions
        new_markdown_cell(
            "## 13. Answers to the Five Guiding Questions\n\n"
            "**WHAT:** Summarize data-driven answers to the five core analytical "
            "questions using values computed in this run.\n\n"
            "**WHY:** Synthesizing methodology, metric choices, model behavior, "
            "drivers, and caveats ensures the modeling findings are transparent."
        ),
        new_code_cell(
            "top5_perm = metrics_payload['top_features_permutation']\n"
            "dummy_acc = metrics_payload['test_metrics']['dummy_most_frequent']['accuracy']\n"
            "display(Markdown(\n"
            "    f\"1. **Missing values and leakage:** `ph` ({inspection['missing_percent']['ph']:.2f}%), \"\n"
            "    f\"`Sulfate` ({inspection['missing_percent']['Sulfate']:.2f}%), and `Trihalomethanes` \"\n"
            "    f\"({inspection['missing_percent']['Trihalomethanes']:.2f}%) contain missing values. \"\n"
            "    f\"Cleaning leaves all `NaN`s intact; median imputation and scaling live inside \"\n"
            "    f\"each `Pipeline` so statistics are learned strictly on training folds.\\n\"\n"
            "    f\"2. **Class balance and metrics:** The dataset is imbalanced \"\n"
            "    f\"({c0_pct:.2f}% non-potable vs {c1_pct:.2f}% potable). Accuracy alone can look \"\n"
            "    f\"misleadingly high (a dummy majority baseline achieves {dummy_acc:.4f} accuracy \"\n"
            "    f\"with 0.0000 F1), so we tune on 5-fold CV F1 (class 1) and report precision, \"\n"
            "    f\"recall, F1, and ROC-AUC together.\\n\"\n"
            "    f\"3. **Best model:** `{best_name}` achieved the highest training 5-fold CV F1 \"\n"
            "    f\"({metrics_payload['best_cv_f1']:.4f}), delivering test accuracy \"\n"
            "    f\"{best_test['accuracy']:.4f} and ROC-AUC {best_test['roc_auc']:.4f}.\\n\"\n"
            "    f\"4. **Top features:** Permutation F1 importance ranks `{', '.join(top5_perm)}` \"\n"
            "    f\"highest, though individual feature contributions remain modest overall.\\n\"\n"
            "    f\"5. **Limitations:** Modest predictive accuracy reflects weak feature-label \"\n"
            "    f\"relationships and missing biological/toxicological variables; see Section 14.\"\n"
            "))"
        ),
        # Section 14: Limitations and Conclusion
        new_markdown_cell(
            "## 14. Limitations and Conclusion\n\n"
            "**WHAT:** Document methodological, dataset, and real-world deployment "
            "limitations alongside overall conclusions.\n\n"
            "**WHY:** Honest reporting prevents over-interpreting modest benchmark "
            "accuracy on water chemistry data as actionable safety certification.\n\n"
            "### Key Limitations\n"
            "- **Weak feature-label correlation:** Individual linear correlations with "
            "`Potability` are near zero, and even nonlinear ensembles achieved modest "
            "accuracy in this run (computed below).\n"
            "- **Unclear label origin & possible synthetic/unrepresentative data:** The "
            "Kaggle dataset does not document exact sampling protocols or how `Potability` "
            "ground truth was assigned, and distributions resemble synthetic or heavily "
            "standardized benchmark data.\n"
            "- **Missing critical contaminants:** No microbiological indicators (e.g., "
            "*E. coli*, coliforms), heavy metals (lead, arsenic, mercury), or nitrates/pesticides "
            "are included.\n"
            "- **Heavy missingness with simple median imputation:** Key chemical features "
            "(`Sulfate`, `ph`, `Trihalomethanes`) have substantial missingness filled via "
            "univariate training medians, ignoring multivariate water-chemistry interactions.\n"
            "- **No temporal or geographic context:** Measurements lack sampling timestamps, "
            "seasonality, water source type, or regional treatment metadata.\n"
            "- **False positives are the most dangerous error:** Misclassifying unsafe water "
            "as potable poses direct health risk.\n"
            "- **Single train/test split variance:** Evaluating on a single held-out test "
            "split yields a noisy performance estimate.\n"
            "- **Educational screening only:** Cannot replace certified laboratory testing "
            "or drinking-water standards (WHO, EPA, BIS).\n\n"
            "> **Disclaimer:** This is an educational model and NOT a substitute for "
            "official laboratory water testing."
        ),
        new_code_cell(
            "train_missing_pct = x_train.isna().mean() * 100.0\n"
            "display(Markdown(\n"
            "    f\"**Run-Specific Limitations Context (computed at runtime):**\\n\"\n"
            "    f\"- Observed best-model (`{best_name}`) test accuracy: **{best_test['accuracy']:.4f}**, \"\n"
            "    f\"F1: **{best_test['f1']:.4f}** (vs. dummy majority baseline **{dummy_acc:.4f}**).\\n\"\n"
            "    f\"- Held-out test split size: **{len(x_test)}** rows.\\n\"\n"
            "    f\"- Training-split feature missingness imputed via training medians: \"\n"
            "    f\"`Sulfate` **{train_missing_pct['Sulfate']:.2f}%**, \"\n"
            "    f\"`ph` **{train_missing_pct['ph']:.2f}%**, \"\n"
            "    f\"`Trihalomethanes` **{train_missing_pct['Trihalomethanes']:.2f}%**.\"\n"
            "))"
        ),
        # Section 15: References
        new_markdown_cell(
            "## 15. References\n\n"
            "**WHAT:** Cite primary dataset, scientific literature, and software "
            "documentation.\n\n"
            "**WHY:** Proper attribution grounds the benchmark expectations and "
            "reproducibility of this analysis.\n\n"
            "1. Patel, J., et al. *A Machine Learning-Based Water Potability Prediction "
            "Model by Using SMOTE and Explainable AI*. PubMed Central (PMC9514946).\n"
            "2. Patel, S., et al. *Water Potability Prediction Using Machine Learning*. "
            "Research Square preprint, DOI: `10.21203/RS.3.RS-2965961/V1`.\n"
            "3. Kaggle *Water Potability* Dataset (`water_potability.csv`).\n"
            "4. scikit-learn Documentation: `Pipeline`, `SimpleImputer`, `GridSearchCV`, "
            "`StratifiedKFold`, and `permutation_importance`."
        ),
    ]

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": display_name,
                "language": "python",
                "name": kernel_name,
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}",
            },
        },
    )
    nbformat.write(nb, target)
    return target


def execute_notebook(notebook_path: Path, timeout: int = 900) -> None:
    """Execute a Jupyter notebook in place using jupyter nbconvert."""
    cmd = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        str(notebook_path),
        f"--ExecutePreprocessor.timeout={timeout}",
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    """Build and execute notebooks/water_potability_analysis.ipynb."""
    nb_path = build_notebook()
    print(f"Built notebook: {nb_path}")
    execute_notebook(nb_path)
    print(f"Executed notebook cleanly: {nb_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
