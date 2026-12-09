"""Leakage-free data loading, inspection, cleaning, and stratified splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PATH,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALID_RANGES,
)


def load_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load the water potability CSV dataset and validate required columns."""
    csv_path = Path(path) if path is not None else DATA_PATH
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found at '{csv_path}'. "
            "Place the Kaggle water_potability.csv file inside data/."
        )

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset at '{csv_path}' is missing expected columns: {missing_cols}"
        )
    return df


def inspect_data(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structural, missingness, duplicate, and target balance statistics."""
    total_rows = len(df)
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_percent = {
        col: round((count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        for col, count in missing_counts.items()
    }

    target_series = df[TARGET_COLUMN].dropna()
    raw_counts = target_series.value_counts().sort_index()
    class_counts = {int(k): int(v) for k, v in raw_counts.items()}
    total_labeled = sum(class_counts.values())
    class_percent = {
        k: round((v / total_labeled) * 100.0, 2) if total_labeled > 0 else 0.0
        for k, v in class_counts.items()
    }

    return {
        "shape": df.shape,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": missing_counts,
        "missing_percent": missing_percent,
        "duplicates": int(df.duplicated().sum()),
        "class_counts": class_counts,
        "class_percent": class_percent,
        "describe": df.describe().round(4).to_dict(),
    }


def print_inspection(summary: dict[str, Any]) -> None:
    """Print a concise human-readable summary of dataset inspection metrics."""
    rows, cols = summary["shape"]
    print(f"Dataset shape: {rows} rows x {cols} columns")
    print(f"Exact duplicate rows: {summary['duplicates']}")
    print("Missing values by column:")
    for col, count in summary["missing_counts"].items():
        pct = summary["missing_percent"][col]
        print(f"  - {col}: {count} ({pct:.2f}%)")
    print("Class balance (Potability):")
    for cls, count in summary["class_counts"].items():
        pct = summary["class_percent"][cls]
        label = "Potable" if cls == 1 else "Non-potable"
        print(f"  - Class {cls} ({label}): {count} ({pct:.2f}%)")


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw water data without replacing missing values.

    Converts physically invalid or non-finite measurements to NaN, drops rows
    with missing target labels, casts Potability to integer, and removes exact
    duplicate rows after range normalization. Missing feature values are
    intentionally preserved so imputation only occurs inside cross-validated
    training pipelines.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    out_of_range_counts: dict[str, int] = {}
    for col, (low, high) in VALID_RANGES.items():
        if col not in cleaned.columns:
            continue
        series = pd.to_numeric(cleaned[col], errors="coerce")
        non_na = series.notna()
        mask = non_na & ~np.isfinite(series)
        if low is not None:
            mask = mask | (non_na & (series < low))
        if high is not None:
            mask = mask | (non_na & (series > high))
        invalid_count = int(mask.sum())
        out_of_range_counts[col] = invalid_count
        cleaned[col] = series
        if invalid_count > 0:
            cleaned.loc[mask, col] = np.nan

    before_target_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()
    missing_target_dropped = before_target_drop - len(cleaned)
    target_vals = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
    invalid_targets = target_vals.isna() | ~target_vals.isin([0, 1])
    if invalid_targets.any():
        bad_values = sorted(cleaned.loc[invalid_targets, TARGET_COLUMN].unique().tolist())
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' must contain only binary 0/1 values; got {bad_values}"
        )
    cleaned[TARGET_COLUMN] = target_vals.astype(int)

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().copy()
    duplicates_removed = before_dedup - len(cleaned)

    log: dict[str, Any] = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "out_of_range_set_nan": out_of_range_counts,
        "total_out_of_range_set_nan": int(sum(out_of_range_counts.values())),
        "missing_target_dropped": missing_target_dropped,
        "final_rows": len(cleaned),
        "remaining_missing_values": int(cleaned[FEATURE_COLUMNS].isna().sum().sum()),
    }
    return cleaned, log


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train/test split on cleaned water quality data."""
    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return x_train, x_test, y_train, y_test
