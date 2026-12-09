"""Unit and integration tests using self-contained synthetic water datasets."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, MODELS_DIR, TARGET_COLUMN
from src.data_utils import clean_data, split_data
from src.pipelines import build_pipelines
from src.predict import predict_sample


def _make_synthetic_water_df(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic water quality DataFrame with controlled NaNs."""
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        "ph": rng.uniform(5.0, 9.0, size=n_rows),
        "Hardness": rng.uniform(100.0, 280.0, size=n_rows),
        "Solids": rng.uniform(8000.0, 35000.0, size=n_rows),
        "Chloramines": rng.uniform(3.0, 10.0, size=n_rows),
        "Sulfate": rng.uniform(200.0, 420.0, size=n_rows),
        "Conductivity": rng.uniform(250.0, 600.0, size=n_rows),
        "Organic_carbon": rng.uniform(6.0, 22.0, size=n_rows),
        "Trihalomethanes": rng.uniform(30.0, 95.0, size=n_rows),
        "Turbidity": rng.uniform(1.5, 6.0, size=n_rows),
        TARGET_COLUMN: np.array([0, 1] * (n_rows // 2), dtype=float),
    }
    df = pd.DataFrame(data)
    df.loc[[0, 5, 12], "ph"] = np.nan
    df.loc[[2, 9, 17], "Sulfate"] = np.nan
    df.loc[[4, 15], "Trihalomethanes"] = np.nan
    return df


def test_clean_data_no_imputation_and_removes_duplicates() -> None:
    """clean_data must preserve NaNs, normalize invalid values, and drop duplicates."""
    df = _make_synthetic_water_df(n_rows=40)
    df.loc[1, "ph"] = 18.5
    df.loc[3, "Solids"] = np.inf
    dup_row = df.iloc[[0]].copy()
    df_with_dup = pd.concat([df, dup_row], ignore_index=True)

    cleaned, log = clean_data(df_with_dup)

    assert len(cleaned) == len(df)
    assert log["duplicates_removed"] == 1
    assert log["total_out_of_range_set_nan"] == 2
    assert cleaned[FEATURE_COLUMNS].isna().sum().sum() > 0
    assert np.isnan(cleaned.loc[1, "ph"])
    assert np.isnan(cleaned.loc[3, "Solids"])
    assert cleaned[TARGET_COLUMN].dtype == int


def test_clean_data_rejects_non_binary_target() -> None:
    """clean_data must raise ValueError on fractional or non-binary target labels."""
    df = _make_synthetic_water_df(n_rows=20)
    df.loc[0, TARGET_COLUMN] = 0.5
    with pytest.raises(ValueError, match="binary 0/1"):
        clean_data(df)


def test_split_data_stratified_and_no_overlap() -> None:
    """split_data must produce disjoint indices with matching class proportions."""
    df = _make_synthetic_water_df(n_rows=100)
    cleaned, _ = clean_data(df)

    x_train, x_test, y_train, y_test = split_data(cleaned)

    assert len(x_train) == 80
    assert len(x_test) == 20
    assert set(x_train.index).isdisjoint(set(x_test.index))
    assert abs(float(y_train.mean()) - float(y_test.mean())) < 0.05


def test_pipelines_fit_and_predict_with_nans() -> None:
    """All three pipelines must fit and predict on synthetic data containing NaNs."""
    df = _make_synthetic_water_df(n_rows=60)
    cleaned, _ = clean_data(df)
    x_train, x_test, y_train, _ = split_data(cleaned)

    pipelines = build_pipelines()
    assert set(pipelines.keys()) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }

    for name, pipe in pipelines.items():
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_test)
        assert len(preds) == len(x_test), f"Prediction length mismatch for {name}"
        assert set(preds).issubset({0, 1})


def test_imputer_learns_training_medians_only() -> None:
    """Pipeline imputer statistics_ must match training medians, unaffected by test data."""
    df = _make_synthetic_water_df(n_rows=50)
    cleaned, _ = clean_data(df)
    x_train, x_test, y_train, _ = split_data(cleaned)

    # Corrupt test set with extreme values; training imputer medians must ignore them.
    x_test_extreme = x_test.copy()
    x_test_extreme.loc[:, FEATURE_COLUMNS] = 999999.0

    expected_medians = x_train[FEATURE_COLUMNS].median().to_numpy()
    pipelines = build_pipelines()
    for pipe in pipelines.values():
        pipe.fit(x_train, y_train)
        learned_medians = pipe.named_steps["imputer"].statistics_
        np.testing.assert_allclose(learned_medians, expected_medians)
        preds = pipe.predict(x_test_extreme)
        assert len(preds) == len(x_test_extreme)


def test_predict_sample_with_temp_model_and_unknown_key(tmp_path: Path) -> None:
    """predict_sample handles full and None inputs and rejects unknown keys."""
    df = _make_synthetic_water_df(n_rows=60)
    cleaned, _ = clean_data(df)
    x_train, _, y_train, _ = split_data(cleaned)
    pipe = build_pipelines()["random_forest"].fit(x_train, y_train)

    temp_model = tmp_path / "temp_model.joblib"
    joblib.dump(pipe, temp_model)

    full_sample = {
        "ph": 7.2,
        "Hardness": 195.0,
        "Solids": 20000.0,
        "Chloramines": 7.0,
        "Sulfate": 330.0,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 66.0,
        "Turbidity": 4.0,
    }
    res_full = predict_sample(full_sample, model_path=temp_model)
    assert res_full["prediction"] in (0, 1)
    assert 0.0 <= res_full["probability_potable"] <= 1.0
    assert res_full["warning"] is None

    partial_sample = dict(full_sample, ph=None, Sulfate=None)
    res_partial = predict_sample(partial_sample, model_path=temp_model)
    assert res_partial["prediction"] in (0, 1)
    assert res_partial["warning"] is not None
    assert "ph" in res_partial["warning"]

    with pytest.raises(ValueError, match="Unknown feature"):
        predict_sample({"unknown_metric": 1.0}, model_path=temp_model)


def test_predict_sample_with_saved_best_model() -> None:
    """predict_sample works against models/best_model.joblib when present."""
    best_path = MODELS_DIR / "best_model.joblib"
    if not best_path.is_file():
        pytest.skip("models/best_model.joblib not found; skipping saved-model check.")

    sample = {
        "ph": None,
        "Hardness": 195.0,
        "Solids": 20000.0,
        "Chloramines": 7.0,
        "Sulfate": 330.0,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 66.0,
        "Turbidity": 4.0,
    }
    result = predict_sample(sample, model_path=best_path)
    assert result["prediction"] in (0, 1)
    assert result["label"] in {"Potable", "Non-potable"}
    assert 0.0 <= result["probability_potable"] <= 1.0
