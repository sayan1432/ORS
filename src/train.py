"""End-to-end training entrypoint saving pipelines, reports, and metadata."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import sklearn

from src.config import (
    DATA_PATH,
    DISCLAIMER_TEXT,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    ensure_directories,
)
from src.data_utils import (
    clean_data,
    inspect_data,
    load_data,
    print_inspection,
    split_data,
)
from src.evaluate import run_evaluation
from src.pipelines import fit_baseline_models, tune_all_models
from src.plots import generate_all_eda_plots


def train_and_save(
    data_path: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full training, EDA, evaluation, and model serialization workflow."""
    ensure_directories()
    target_models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    target_models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_data(data_path or DATA_PATH)
    inspection = inspect_data(raw_df)
    print_inspection(inspection)

    cleaned_df, clean_log = clean_data(raw_df)
    print(f"Cleaning summary: {clean_log}")

    generate_all_eda_plots(cleaned_df, output_dir=figures_dir or FIGURES_DIR)

    x_train, x_test, y_train, y_test = split_data(cleaned_df)
    print(f"Split shapes: X_train={x_train.shape}, X_test={x_test.shape}")

    baseline_results = fit_baseline_models(x_train, y_train, random_state=RANDOM_STATE)
    tuned_results = tune_all_models(x_train, y_train, random_state=RANDOM_STATE)

    metrics_payload = run_evaluation(
        baseline_results=baseline_results,
        tuned_results=tuned_results,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        reports_dir=reports_dir or REPORTS_DIR,
        figures_dir=figures_dir or FIGURES_DIR,
    )

    for name, search in tuned_results.items():
        joblib.dump(search.best_estimator_, target_models_dir / f"{name}.joblib")

    best_name = metrics_payload["best_model"]
    best_pipeline = tuned_results[best_name].best_estimator_
    joblib.dump(best_pipeline, target_models_dir / "best_model.joblib")

    metadata: dict[str, Any] = {
        "best_model": best_name,
        "best_cv_f1": metrics_payload["best_cv_f1"],
        "best_params": metrics_payload["tuned_cv"][best_name]["best_params"],
        "feature_order": FEATURE_COLUMNS,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "test_metrics": metrics_payload["best_model_test_metrics"],
        "all_test_metrics": metrics_payload["test_metrics"],
        "disclaimer": DISCLAIMER_TEXT,
    }
    (target_models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(f"Saved best model ({best_name}) and metadata to {target_models_dir}")
    print(DISCLAIMER_TEXT)
    return metadata


def main() -> int:
    """CLI entrypoint for python -m src.train."""
    train_and_save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
