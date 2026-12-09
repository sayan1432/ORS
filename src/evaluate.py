"""Model evaluation, baseline comparison, feature importance, and metrics export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_score

from src.config import (
    DISCLAIMER_TEXT,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.pipelines import get_cv_splitter
from src.plots import (
    plot_confusion_matrices,
    plot_feature_importances,
    plot_roc_curves,
)


def evaluate_model(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute classification metrics, probabilities, and confusion matrix on test data."""
    y_pred = model.predict(x_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(x_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = np.clip(model.decision_function(x_test), -500.0, 500.0)
        y_prob = 1.0 / (1.0 + np.exp(-scores))
    else:
        y_prob = y_pred.astype(float)

    roc_auc = (
        float(roc_auc_score(y_test, y_prob))
        if len(np.unique(y_test)) > 1
        else 0.5
    )
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def select_best_model(tuned_results: dict[str, GridSearchCV]) -> str:
    """Select the winning model strictly by highest training 5-fold CV F1 score."""
    if not tuned_results:
        raise ValueError("tuned_results must not be empty.")
    return max(
        tuned_results.keys(),
        key=lambda name: float(tuned_results[name].best_score_),
    )


def build_comparison_table(
    tuned_results: dict[str, GridSearchCV],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build comparison table across tuned models and DummyClassifier baseline."""
    rows: list[dict[str, Any]] = []
    eval_details: dict[str, Any] = {}

    for name, search in tuned_results.items():
        estimator = search.best_estimator_
        train_preds = estimator.predict(x_train)
        train_f1 = float(f1_score(y_train, train_preds, zero_division=0))
        test_res = evaluate_model(estimator, x_test, y_test)
        eval_details[name] = test_res
        rows.append(
            {
                "model": name,
                "cv_f1": round(float(search.best_score_), 6),
                "train_f1": round(train_f1, 6),
                "test_accuracy": round(test_res["accuracy"], 6),
                "test_precision": round(test_res["precision"], 6),
                "test_recall": round(test_res["recall"], 6),
                "test_f1": round(test_res["f1"], 6),
                "test_roc_auc": round(test_res["roc_auc"], 6),
            }
        )

    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_STATE)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy_cv_f1 = float(
        np.mean(cross_val_score(dummy, x_train, y_train, cv=cv, scoring="f1"))
    )
    dummy.fit(x_train, y_train)
    dummy_train_f1 = float(
        f1_score(y_train, dummy.predict(x_train), zero_division=0)
    )
    dummy_test = evaluate_model(dummy, x_test, y_test)
    eval_details["dummy_most_frequent"] = dummy_test
    rows.append(
        {
            "model": "dummy_most_frequent",
            "cv_f1": round(dummy_cv_f1, 6),
            "train_f1": round(dummy_train_f1, 6),
            "test_accuracy": round(dummy_test["accuracy"], 6),
            "test_precision": round(dummy_test["precision"], 6),
            "test_recall": round(dummy_test["recall"], 6),
            "test_f1": round(dummy_test["f1"], 6),
            "test_roc_auc": round(dummy_test["roc_auc"], 6),
        }
    )

    df = pd.DataFrame(rows)
    csv_path = (
        Path(output_path)
        if output_path is not None
        else REPORTS_DIR / "model_comparison.csv"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df, eval_details


def compute_feature_importances(
    tuned_results: dict[str, GridSearchCV],
    best_model_name: str,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Collect DT/RF Gini importances and best-model test permutation F1 importances."""
    dt_imp = tuned_results["decision_tree"].best_estimator_.named_steps[
        "model"
    ].feature_importances_
    rf_imp = tuned_results["random_forest"].best_estimator_.named_steps[
        "model"
    ].feature_importances_

    best_estimator = tuned_results[best_model_name].best_estimator_
    perm = permutation_importance(
        best_estimator,
        x_test,
        y_test,
        n_repeats=10,
        scoring="f1",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "decision_tree_importance": np.round(dt_imp, 6),
            "random_forest_importance": np.round(rf_imp, 6),
            "best_model_permutation_f1_mean": np.round(perm.importances_mean, 6),
            "best_model_permutation_f1_std": np.round(perm.importances_std, 6),
        }
    ).sort_values("random_forest_importance", ascending=False)

    csv_path = (
        Path(output_path)
        if output_path is not None
        else REPORTS_DIR / "feature_importance.csv"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(csv_path, index=False)
    return importance_df


def run_evaluation(
    baseline_results: dict[str, dict[str, Any]],
    tuned_results: dict[str, GridSearchCV],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Run complete evaluation, plotting, importance extraction, and JSON export."""
    rep_dir = Path(reports_dir) if reports_dir is not None else REPORTS_DIR
    fig_dir = Path(figures_dir) if figures_dir is not None else FIGURES_DIR
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    comparison_df, eval_details = build_comparison_table(
        tuned_results=tuned_results,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        output_path=rep_dir / "model_comparison.csv",
    )

    best_model_name = select_best_model(tuned_results)

    cm_dict = {
        name: np.asarray(eval_details[name]["confusion_matrix"])
        for name in tuned_results.keys()
    }
    plot_confusion_matrices(cm_dict, output_dir=fig_dir)

    roc_data: dict[str, dict[str, object]] = {}
    for name in tuned_results.keys():
        y_prob = eval_details[name]["y_prob"]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": eval_details[name]["roc_auc"],
        }
    plot_roc_curves(roc_data, output_dir=fig_dir)

    importance_df = compute_feature_importances(
        tuned_results=tuned_results,
        best_model_name=best_model_name,
        x_test=x_test,
        y_test=y_test,
        output_path=rep_dir / "feature_importance.csv",
    )
    plot_feature_importances(
        importance_df=importance_df,
        best_model_name=best_model_name,
        output_dir=fig_dir,
    )

    baseline_summary = {
        name: {
            "cv_f1": round(float(res["cv_f1"]), 6),
            "cv_f1_std": round(float(res["cv_f1_std"]), 6),
            "cv_accuracy": round(float(res["cv_accuracy"]), 6),
            "cv_roc_auc": round(float(res["cv_roc_auc"]), 6),
            "train_f1": round(float(res["train_f1"]), 6),
        }
        for name, res in baseline_results.items()
    }

    tuned_summary: dict[str, Any] = {}
    for name, search in tuned_results.items():
        best_idx = int(search.best_index_)
        cv_std = float(search.cv_results_["std_test_score"][best_idx])
        row = comparison_df.loc[comparison_df["model"] == name].iloc[0]
        tuned_summary[name] = {
            "cv_f1": round(float(search.best_score_), 6),
            "cv_f1_std": round(cv_std, 6),
            "train_f1": float(row["train_f1"]),
            "best_params": search.best_params_,
        }

    test_summary = {
        name: {
            "accuracy": round(float(res["accuracy"]), 6),
            "precision": round(float(res["precision"]), 6),
            "recall": round(float(res["recall"]), 6),
            "f1": round(float(res["f1"]), 6),
            "roc_auc": round(float(res["roc_auc"]), 6),
            "confusion_matrix": res["confusion_matrix"],
        }
        for name, res in eval_details.items()
    }

    metrics_payload: dict[str, Any] = {
        "best_model": best_model_name,
        "best_cv_f1": round(float(tuned_results[best_model_name].best_score_), 6),
        "selection_criterion": "5-fold stratified CV F1 (potable class=1) on training set",
        "random_state": RANDOM_STATE,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "baseline_cv": baseline_summary,
        "tuned_cv": tuned_summary,
        "test_metrics": test_summary,
        "best_model_test_metrics": test_summary[best_model_name],
        "comparison_table": comparison_df.to_dict(orient="records"),
        "top_features_rf": importance_df.head(5)["feature"].tolist(),
        "top_features_permutation": (
            importance_df.sort_values(
                "best_model_permutation_f1_mean", ascending=False
            )
            .head(5)["feature"]
            .tolist()
        ),
        "disclaimer": DISCLAIMER_TEXT,
    }

    metrics_path = rep_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


if __name__ == "__main__":
    from src.data_utils import clean_data, load_data, split_data
    from src.pipelines import fit_baseline_models, tune_all_models

    raw_df = load_data()
    cleaned_df, _ = clean_data(raw_df)
    x_tr, x_te, y_tr, y_te = split_data(cleaned_df)
    baselines = fit_baseline_models(x_tr, y_tr)
    tuned = tune_all_models(x_tr, y_tr)
    payload = run_evaluation(baselines, tuned, x_tr, y_tr, x_te, y_te)
    print(f"Best model (CV F1): {payload['best_model']} ({payload['best_cv_f1']:.4f})")
    print("Test metrics:", payload["best_model_test_metrics"])
