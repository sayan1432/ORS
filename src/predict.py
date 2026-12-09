"""Sample prediction API and CLI with missing-value support and disclaimer."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import DISCLAIMER_TEXT, FEATURE_COLUMNS, MODELS_DIR


def predict_sample(
    sample: dict[str, float | int | None],
    model_path: Path | str | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    """Predict water potability for a single sample dictionary.

    Unknown keys raise ValueError. None or omitted feature values are converted
    to NaN so the saved sklearn Pipeline imputer handles them consistently.
    When an already-loaded ``model`` is provided, disk loading is skipped.
    """
    unknown_keys = sorted(set(sample.keys()) - set(FEATURE_COLUMNS))
    if unknown_keys:
        raise ValueError(f"Unknown feature key(s) in sample: {unknown_keys}")

    missing_or_none: list[str] = []
    row: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        val = sample.get(col, None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            row[col] = np.nan
            missing_or_none.append(col)
        else:
            row[col] = float(val)

    loaded_model = model
    if loaded_model is None:
        resolved_path = (
            Path(model_path)
            if model_path is not None
            else MODELS_DIR / "best_model.joblib"
        )
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Model file not found at '{resolved_path}'. Run 'python -m src.train' first."
            )
        loaded_model = joblib.load(resolved_path)

    features_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    prediction = int(loaded_model.predict(features_df)[0])
    if hasattr(loaded_model, "predict_proba"):
        prob_potable = float(loaded_model.predict_proba(features_df)[0, 1])
    else:
        prob_potable = float(prediction)

    warning = (
        f"Missing values imputed inside pipeline for: {', '.join(missing_or_none)}"
        if missing_or_none
        else None
    )

    return {
        "prediction": prediction,
        "label": "Potable" if prediction == 1 else "Non-potable",
        "probability_potable": round(prob_potable, 4),
        "warning": warning,
    }


def _build_demo_samples() -> list[tuple[str, dict[str, float | None]]]:
    """Return the two standard demonstration water samples."""
    complete_sample: dict[str, float | None] = {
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
    missing_sample = dict(complete_sample)
    missing_sample["ph"] = None
    missing_sample["Sulfate"] = None
    return [
        ("Sample A (complete measurements)", complete_sample),
        ("Sample B (missing ph and Sulfate)", missing_sample),
    ]


def _format_result(title: str, result: dict[str, Any]) -> str:
    """Format a prediction dictionary for terminal display."""
    lines = [
        f"{title}:",
        f"  prediction          : {result['prediction']} ({result['label']})",
        f"  probability_potable : {result['probability_potable']:.4f}",
    ]
    if result["warning"]:
        lines.append(f"  warning             : {result['warning']}")
    return "\n".join(lines)


def _parse_optional_float(raw: str) -> float | None:
    """Parse a CLI float argument, accepting 'none' or 'null' as None."""
    if raw.strip().lower() in {"none", "null", "nan"}:
        return None
    return float(raw)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-sample prediction or --demo."""
    parser = argparse.ArgumentParser(
        description="Predict water potability from nine physicochemical measurements."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run two predefined demonstration samples (complete and partial).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to a saved joblib Pipeline.",
    )
    for col in FEATURE_COLUMNS:
        parser.add_argument(
            f"--{col}",
            dest=col,
            type=_parse_optional_float,
            default=None,
            help=f"Measurement value for {col} (omit or pass None to impute).",
        )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for python -m src.predict."""
    args = parse_args()
    if args.demo:
        for title, sample in _build_demo_samples():
            res = predict_sample(sample, model_path=args.model)
            print(_format_result(title, res))
    else:
        sample = {col: getattr(args, col) for col in FEATURE_COLUMNS}
        res = predict_sample(sample, model_path=args.model)
        print(_format_result("Sample prediction", res))
    print(DISCLAIMER_TEXT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
