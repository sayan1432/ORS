"""Single source of truth verification script for Phases 0-7."""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPECTED_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
    "Potability",
]

EDA_FIGURES = [
    "class_balance.png",
    "missing_values.png",
    "feature_distributions.png",
    "boxplots_by_potability.png",
    "correlation_heatmap.png",
    "feature_vs_target_means.png",
]


def record_check(
    results: list[bool], name: str, fn: Callable[[], tuple[bool, str]]
) -> None:
    """Execute a verification check and print PASS or FAIL."""
    try:
        passed, detail = fn()
    except Exception as exc:  # noqa: BLE001
        passed, detail = False, f"{type(exc).__name__}: {exc}"
    status = "PASS" if passed else "FAIL"
    suffix = f" - {detail}" if detail and not passed else (f" ({detail})" if detail else "")
    print(f"{status}: {name}{suffix}")
    results.append(passed)


def check_p0() -> list[bool]:
    """Run Phase 0 checks: structure, dependencies, and dataset presence."""
    results: list[bool] = []

    def _structure() -> tuple[bool, str]:
        required_dirs = [
            "data",
            "models",
            "reports",
            "reports/figures",
            "notebooks",
            "scripts",
            "src",
            "tests",
            ".planning",
        ]
        required_files = [
            ".coderabbit.yaml",
            ".gitignore",
            "requirements.txt",
            "RALPH_LOG.md",
            "REVIEW_LOG.md",
            "README.md",
            "data/README.md",
            "scripts/verify_all.py",
            "src/__init__.py",
            "src/config.py",
            "src/data_utils.py",
            "src/plots.py",
            "src/pipelines.py",
            "src/evaluate.py",
            "src/train.py",
            "src/predict.py",
            "src/build_notebook.py",
            "tests/__init__.py",
            "tests/test_pipeline.py",
        ]
        missing = [
            d for d in required_dirs if not (PROJECT_ROOT / d).is_dir()
        ] + [f for f in required_files if not (PROJECT_ROOT / f).is_file()]
        if missing:
            return False, f"Missing paths: {missing}"
        return True, "all folders and files present"

    def _imports() -> tuple[bool, str]:
        packages = [
            "pandas",
            "numpy",
            "matplotlib",
            "seaborn",
            "sklearn",
            "joblib",
            "nbformat",
        ]
        failed = []
        for pkg in packages:
            try:
                importlib.import_module(pkg)
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{pkg} ({exc})")
        if failed:
            return False, f"Import failures: {failed}"
        return True, "all required packages imported"

    def _dataset() -> tuple[bool, str]:
        csv_path = PROJECT_ROOT / "data" / "water_potability.csv"
        if not csv_path.is_file():
            return False, f"Dataset not found at {csv_path}"
        import pandas as pd

        df = pd.read_csv(csv_path, nrows=5)
        missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        if missing_cols:
            return False, f"Missing columns: {missing_cols}"
        return True, f"10 expected columns verified in {csv_path.name}"

    record_check(results, "P0.1 Required folders and files exist", _structure)
    record_check(results, "P0.2 Core ML packages importable", _imports)
    record_check(results, "P0.3 Dataset exists with 10 columns", _dataset)
    return results


def check_p1() -> list[bool]:
    """Run Phase 1 checks: data loading, cleaning without imputation, stratified split."""
    results: list[bool] = []

    def _data_pipeline() -> tuple[bool, str]:
        from src.config import DATA_PATH
        from src.data_utils import clean_data, load_data, split_data

        raw_df = load_data(DATA_PATH)
        clean_df, clean_log = clean_data(raw_df)
        if clean_df.isna().sum().sum() == 0:
            return False, "clean_data removed all NaNs (imputation suspected)"
        x_train, x_test, y_train, y_test = split_data(clean_df)
        overlap = set(x_train.index).intersection(set(x_test.index))
        if overlap:
            return False, f"Train/test row overlap detected: {len(overlap)} rows"
        ratio_diff = abs(float(y_train.mean()) - float(y_test.mean()))
        if ratio_diff >= 0.01:
            return False, f"Stratification ratio difference {ratio_diff:.4f} >= 0.01"
        return (
            True,
            f"rows={clean_log.get('final_rows', len(clean_df))}, "
            f"nans={int(clean_df.isna().sum().sum())}, ratio_diff={ratio_diff:.5f}",
        )

    def _static_no_imputation() -> tuple[bool, str]:
        du_path = PROJECT_ROOT / "src" / "data_utils.py"
        text = du_path.read_text(encoding="utf-8")
        forbidden = [tok for tok in ("fillna", "SimpleImputer") if tok in text]
        if forbidden:
            return False, f"Forbidden tokens in data_utils.py: {forbidden}"
        return True, "no fillna or SimpleImputer in data_utils.py"

    record_check(results, "P1.1 Load, clean (keep NaNs), and stratified split", _data_pipeline)
    record_check(results, "P1.2 Static scan for no imputation in data_utils.py", _static_no_imputation)
    return results


def check_p2() -> list[bool]:
    """Run Phase 2 checks: 6 EDA PNGs exist and exceed 5 KB."""
    results: list[bool] = []

    def _eda_figures() -> tuple[bool, str]:
        fig_dir = PROJECT_ROOT / "reports" / "figures"
        problems = []
        for fname in EDA_FIGURES:
            fpath = fig_dir / fname
            if not fpath.is_file():
                problems.append(f"{fname} missing")
            elif fpath.stat().st_size <= 5 * 1024:
                problems.append(f"{fname} too small ({fpath.stat().st_size} bytes)")
        if problems:
            return False, "; ".join(problems)
        return True, f"all {len(EDA_FIGURES)} EDA figures > 5 KB"

    record_check(results, "P2.1 EDA figures generated (> 5 KB)", _eda_figures)
    return results


def check_p3() -> list[bool]:
    """Run Phase 3 checks: 3 pipelines build, fit with NaNs, and have param grids."""
    results: list[bool] = []

    def _pipelines() -> tuple[bool, str]:
        import numpy as np
        import pandas as pd
        from src.config import FEATURE_COLUMNS
        from src.pipelines import build_pipelines, get_param_grids

        pipes = build_pipelines()
        expected_names = {"logistic_regression", "decision_tree", "random_forest"}
        if set(pipes.keys()) != expected_names:
            return False, f"Expected pipelines {expected_names}, got {set(pipes.keys())}"

        for name, pipe in pipes.items():
            steps = list(pipe.named_steps.keys())
            if "imputer" not in steps or "model" not in steps:
                return False, f"{name} missing imputer/model steps: {steps}"
            if name == "logistic_regression" and "scaler" not in steps:
                return False, f"logistic_regression missing scaler step: {steps}"

        grids = get_param_grids()
        if set(grids.keys()) != expected_names:
            return False, f"Expected param grids for {expected_names}, got {set(grids.keys())}"

        rng = np.random.default_rng(42)
        x_sub = pd.DataFrame(
            rng.normal(size=(40, len(FEATURE_COLUMNS))),
            columns=FEATURE_COLUMNS,
        )
        x_sub.iloc[0, 0] = np.nan
        x_sub.iloc[3, 4] = np.nan
        y_sub = pd.Series(([0, 1] * 20), dtype=int)
        for name, pipe in pipes.items():
            pipe.fit(x_sub, y_sub)
        return True, "3 pipelines fitted cleanly on data with NaNs"

    record_check(results, "P3.1 Pipelines, steps, param grids, and NaN fit", _pipelines)
    return results


def check_p4() -> list[bool]:
    """Run Phase 4 checks: comparison CSV, metrics.json, feature importance, plots."""
    results: list[bool] = []

    def _reports() -> tuple[bool, str]:
        import pandas as pd

        comp_path = PROJECT_ROOT / "reports" / "model_comparison.csv"
        metrics_path = PROJECT_ROOT / "reports" / "metrics.json"
        fi_path = PROJECT_ROOT / "reports" / "feature_importance.csv"
        cm_path = PROJECT_ROOT / "reports" / "figures" / "confusion_matrices.png"

        for path in (comp_path, metrics_path, fi_path, cm_path):
            if not path.is_file():
                return False, f"Missing artifact: {path}"

        df = pd.read_csv(comp_path)
        req_cols = [
            "model",
            "cv_f1",
            "train_f1",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
        ]
        missing_cols = [c for c in req_cols if c not in df.columns]
        if missing_cols:
            return False, f"model_comparison.csv missing columns: {missing_cols}"
        if len(df) < 4:
            return False, f"Expected >= 4 rows (3 models + dummy), got {len(df)}"
        models_present = set(df["model"].astype(str).str.lower())
        expected_models = {"logistic_regression", "decision_tree", "random_forest"}
        missing_models = sorted(expected_models - models_present)
        if missing_models:
            return False, f"Missing model rows in model_comparison.csv: {missing_models}"
        if not df["model"].astype(str).str.contains("dummy", case=False).any():
            return False, "Dummy baseline row missing in model_comparison.csv"

        metric_cols = [c for c in req_cols if c != "model"]
        for col in metric_cols:
            for val in df[col]:
                if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                    return False, f"Invalid metric value in {col}: {val}"

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if "best_model" not in metrics or not metrics["best_model"]:
            return False, "metrics.json missing best_model"
        return True, f"best_model={metrics['best_model']}, rows={len(df)}"

    record_check(results, "P4.1 Evaluation reports, JSON metrics, and confusion matrices", _reports)
    return results


def check_p5() -> list[bool]:
    """Run Phase 5 checks: saved pipeline, metadata, predict CLI --demo, None handling."""
    results: list[bool] = []

    def _model_artifacts() -> tuple[bool, str]:
        import joblib
        from sklearn.pipeline import Pipeline

        best_path = PROJECT_ROOT / "models" / "best_model.joblib"
        meta_path = PROJECT_ROOT / "models" / "model_metadata.json"
        if not best_path.is_file():
            return False, f"Missing {best_path}"
        if not meta_path.is_file():
            return False, f"Missing {meta_path}"

        model = joblib.load(best_path)
        if not isinstance(model, Pipeline) or "imputer" not in model.named_steps:
            return False, "best_model.joblib is not a Pipeline with an imputer step"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "best_model" not in meta:
            return False, "model_metadata.json missing best_model"
        return True, f"loaded Pipeline ({meta['best_model']})"

    def _predict_cli_and_none() -> tuple[bool, str]:
        from src.predict import predict_sample

        proc = subprocess.run(
            [sys.executable, "-m", "src.predict", "--demo"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return False, f"predict --demo exited {proc.returncode}: {proc.stderr.strip()}"
        if "Disclaimer" not in proc.stdout:
            return False, "predict --demo output missing 'Disclaimer'"

        res = predict_sample(
            {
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
        )
        if res.get("prediction") not in (0, 1):
            return False, f"Invalid prediction with ph=None: {res}"
        return True, f"CLI demo passed; ph=None prediction={res['prediction']}"

    record_check(results, "P5.1 Saved Pipeline and model_metadata.json valid", _model_artifacts)
    record_check(results, "P5.2 predict --demo disclaimer and ph=None handling", _predict_cli_and_none)
    return results


def check_p6() -> list[bool]:
    """Run Phase 6 checks: notebook exists, executed cleanly, >= 15 headings, Disclaimer."""
    results: list[bool] = []

    def _notebook() -> tuple[bool, str]:
        nb_path = PROJECT_ROOT / "notebooks" / "water_potability_analysis.ipynb"
        if not nb_path.is_file():
            return False, f"Missing notebook at {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        if not cells:
            return False, "Notebook has no cells"

        headings = 0
        code_cells = 0
        has_disclaimer = False
        unexecuted = []
        errors = []
        for idx, cell in enumerate(cells):
            ctype = cell.get("cell_type")
            src = "".join(cell.get("source", []))
            if "Disclaimer" in src or "DISCLAIMER" in src or "disclaimer" in src.lower():
                has_disclaimer = True
            if ctype == "markdown":
                for line in src.splitlines():
                    if re.match(r"^\s*#{1,6}\s+\S", line):
                        headings += 1
            elif ctype == "code":
                code_cells += 1
                if cell.get("execution_count") is None:
                    unexecuted.append(idx)
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        errors.append(f"cell {idx}: {out.get('ename')}: {out.get('evalue')}")
                    text_blob = "".join(out.get("text", []))
                    if "Disclaimer" in text_blob:
                        has_disclaimer = True

        if errors:
            return False, f"Error outputs found: {errors}"
        if code_cells == 0:
            return False, "Notebook has zero code cells"
        if unexecuted:
            return False, f"Unexecuted code cells: {unexecuted}"
        if headings < 15:
            return False, f"Found {headings} markdown headings (< 15)"
        if not has_disclaimer:
            return False, "Notebook missing 'Disclaimer'"
        return True, f"headings={headings}, code cells all executed, 0 errors"

    record_check(results, "P6.1 Executed notebook valid (>= 15 headings, 0 errors)", _notebook)
    return results


def check_p7() -> list[bool]:
    """Run Phase 7 checks: pytest, README sections, AST leakage scan, train.py split order."""
    results: list[bool] = []

    def _pytest() -> tuple[bool, str]:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return False, f"pytest failed:\n{proc.stdout}\n{proc.stderr}"
        return True, proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "passed"

    def _readme() -> tuple[bool, str]:
        readme_path = PROJECT_ROOT / "README.md"
        if not readme_path.is_file():
            return False, "README.md missing"
        text = readme_path.read_text(encoding="utf-8")
        required_sections = [
            "Overview",
            "Setup",
            "How to run",
            "Results",
            "Limitations",
            "References",
        ]
        missing = [
            sec
            for sec in required_sections
            if not re.search(rf"^#+\s+.*{re.escape(sec)}", text, flags=re.IGNORECASE | re.MULTILINE)
        ]
        if missing:
            return False, f"README.md missing sections: {missing}"
        return True, "all required README sections present"

    def _leakage_scan() -> tuple[bool, str]:
        src_dir = PROJECT_ROOT / "src"
        violations = []
        for py_file in sorted(src_dir.glob("*.py")):
            if py_file.name == "pipelines.py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name in {"SimpleImputer", "StandardScaler"}:
                            violations.append(f"{py_file.name}: imports {alias.name}")
                elif isinstance(node, ast.Name) and node.id in {"SimpleImputer", "StandardScaler"}:
                    violations.append(f"{py_file.name}: references {node.id}")
                elif isinstance(node, ast.Attribute) and node.attr in {"SimpleImputer", "StandardScaler"}:
                    violations.append(f"{py_file.name}: references {node.attr}")
        if violations:
            return False, f"Leakage/scaler rule violation: {violations}"

        train_text = (src_dir / "train.py").read_text(encoding="utf-8")
        split_match = re.search(r"\b(split_data|train_test_split)\s*\(", train_text)
        fit_match = re.search(r"\b(tune_model|evaluate_baseline_cv|fit_baseline_models|\.fit)\s*\(", train_text)
        if not split_match:
            return False, "train.py does not call split_data or train_test_split"
        if fit_match and split_match.start() > fit_match.start():
            return False, "train.py appears to fit before splitting train/test"
        return True, "AST scan clean; train.py splits before fitting"

    record_check(results, "P7.1 pytest -q passes", _pytest)
    record_check(results, "P7.2 README.md required sections present", _readme)
    record_check(results, "P7.3 Leakage-safety static scan", _leakage_scan)
    return results


def check_p8() -> list[bool]:
    """Run Phase 8 checks: FastAPI module imports, API tests, and Disclaimer output."""
    results: list[bool] = []

    def _api_imports() -> tuple[bool, str]:
        import api.main  # noqa: F401
        from api.schemas import PredictionResponse, WaterSample  # noqa: F401

        return True, "api.main and api.schemas imported cleanly"

    def _api_tests() -> tuple[bool, str]:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests/test_api.py"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return False, f"test_api.py failed:\n{proc.stdout}\n{proc.stderr}"
        summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "passed"
        return True, summary

    def _api_predict_disclaimer() -> tuple[bool, str]:
        from fastapi.testclient import TestClient
        from api.main import app

        sample = {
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
        with TestClient(app) as client:
            health = client.get("/health")
            if health.status_code != 200:
                return False, f"/health returned {health.status_code}"
            resp = client.post("/predict", json=sample)
        if resp.status_code != 200:
            return False, f"/predict returned {resp.status_code}: {resp.text}"
        body = resp.json()
        if "Disclaimer" not in body.get("disclaimer", ""):
            return False, f"/predict disclaimer missing: {body}"
        return True, f"/predict 200 OK (prediction={body['prediction']})"

    record_check(results, "P8.1 FastAPI api modules importable", _api_imports)
    record_check(results, "P8.2 tests/test_api.py passes", _api_tests)
    record_check(results, "P8.3 FastAPI /predict returns Disclaimer", _api_predict_disclaimer)
    return results


PHASE_CHECKS: list[Callable[[], list[bool]]] = [
    check_p0,
    check_p1,
    check_p2,
    check_p3,
    check_p4,
    check_p5,
    check_p6,
    check_p7,
    check_p8,
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Verify Water Quality project phases 0-8.")
    parser.add_argument(
        "--phase",
        type=int,
        default=8,
        choices=range(0, 9),
        help="Highest phase to verify (runs checks for 0..N, default 8).",
    )
    return parser.parse_args()


def main() -> int:
    """Run all checks up to the requested phase and return process exit code."""
    args = parse_args()
    all_results: list[bool] = []
    for phase_idx in range(args.phase + 1):
        print(f"=== Verifying Phase {phase_idx} ===")
        all_results.extend(PHASE_CHECKS[phase_idx]())
    failed = sum(1 for ok in all_results if not ok)
    total = len(all_results)
    print(f"\nSummary (Phases 0..{args.phase}): {total - failed}/{total} checks passed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
