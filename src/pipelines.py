"""Leakage-safe sklearn pipelines, baseline cross-validation, and GridSearchCV."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE


def build_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct the three leakage-safe classification pipelines."""
    logistic_regression = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )

    decision_tree = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                DecisionTreeClassifier(
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    random_forest = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "logistic_regression": logistic_regression,
        "decision_tree": decision_tree,
        "random_forest": random_forest,
    }


def get_param_grids() -> dict[str, dict[str, list[Any]]]:
    """Return hyperparameter search grids for all three model pipelines."""
    return {
        "logistic_regression": {
            "model__C": [0.01, 0.1, 1, 10],
        },
        "decision_tree": {
            "model__max_depth": [3, 5, 7, 10, None],
            "model__min_samples_leaf": [1, 5, 10, 20],
        },
        "random_forest": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 3, 5],
        },
    }


def get_cv_splitter(
    n_splits: int = 5, random_state: int = RANDOM_STATE
) -> StratifiedKFold:
    """Create a reproducible stratified K-fold cross-validator."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def fit_baseline_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, Any]]:
    """Evaluate untuned baseline pipelines with 5-fold stratified CV and fit on train."""
    pipelines = build_pipelines(random_state=random_state)
    cv = get_cv_splitter(n_splits=5, random_state=random_state)
    results: dict[str, dict[str, Any]] = {}

    for name, pipeline in pipelines.items():
        cv_scores = cross_validate(
            clone(pipeline),
            x_train,
            y_train,
            cv=cv,
            scoring={"f1": "f1", "accuracy": "accuracy", "roc_auc": "roc_auc"},
            n_jobs=-1,
        )
        fitted_pipe = clone(pipeline).fit(x_train, y_train)
        train_preds = fitted_pipe.predict(x_train)
        results[name] = {
            "pipeline": fitted_pipe,
            "cv_f1": float(np.mean(cv_scores["test_f1"])),
            "cv_f1_std": float(np.std(cv_scores["test_f1"])),
            "cv_accuracy": float(np.mean(cv_scores["test_accuracy"])),
            "cv_roc_auc": float(np.mean(cv_scores["test_roc_auc"])),
            "train_f1": float(f1_score(y_train, train_preds, zero_division=0)),
        }
    return results


def tune_model(
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold | None = None,
    scoring: str = "f1",
) -> GridSearchCV:
    """Tune a pipeline on training data using stratified 5-fold GridSearchCV."""
    splitter = cv if cv is not None else get_cv_splitter()
    search = GridSearchCV(
        estimator=clone(pipeline),
        param_grid=param_grid,
        cv=splitter,
        scoring=scoring,
        refit=True,
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    return search


def tune_all_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> dict[str, GridSearchCV]:
    """Run GridSearchCV for all configured pipelines on training data only."""
    pipelines = build_pipelines(random_state=random_state)
    grids = get_param_grids()
    cv = get_cv_splitter(n_splits=5, random_state=random_state)
    tuned: dict[str, GridSearchCV] = {}
    for name, pipeline in pipelines.items():
        tuned[name] = tune_model(
            pipeline=pipeline,
            param_grid=grids[name],
            x_train=x_train,
            y_train=y_train,
            cv=cv,
            scoring="f1",
        )
    return tuned
