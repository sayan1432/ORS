"""Exploratory data analysis visualization utilities (150-dpi PNG outputs)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FEATURE_COLUMNS, FIGURES_DIR, TARGET_COLUMN

DPI: int = 150


def _ensure_output_dir(output_dir: Path | None) -> Path:
    """Resolve and create the target figure directory."""
    target_dir = Path(output_dir) if output_dir is not None else FIGURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def plot_class_balance(
    df: pd.DataFrame, output_dir: Path | None = None
) -> Path:
    """Plot Potability class distribution with counts and percentage labels."""
    out_dir = _ensure_output_dir(output_dir)
    out_path = out_dir / "class_balance.png"

    counts = df[TARGET_COLUMN].value_counts().sort_index()
    total = int(counts.sum())
    labels = ["Non-potable (0)" if int(k) == 0 else "Potable (1)" for k in counts.index]
    palette = ["#4C72B0", "#55A868"][: len(counts)]

    fig, ax = plt.subplots(figsize=(7, 5))
    try:
        bars = ax.bar(labels, counts.values, color=palette, edgecolor="black", width=0.55)
        for bar, count in zip(bars, counts.values):
            pct = (count / total) * 100.0 if total > 0 else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(counts.values) * 0.02,
                f"{int(count)} ({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_title("Water Potability Class Balance", fontsize=13, pad=12)
        ax.set_xlabel("Potability Class", fontsize=11)
        ax.set_ylabel("Sample Count", fontsize=11)
        ax.set_ylim(0, max(counts.values) * 1.15 if total > 0 else 1)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI)
    finally:
        plt.close(fig)
    return out_path


def plot_missing_values(
    df: pd.DataFrame, output_dir: Path | None = None
) -> Path:
    """Plot missing value counts and percentages for all features."""
    out_dir = _ensure_output_dir(output_dir)
    out_path = out_dir / "missing_values.png"

    missing_counts = df[FEATURE_COLUMNS].isna().sum().sort_values(ascending=True)
    total_rows = len(df)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    try:
        bars = ax.barh(
            missing_counts.index,
            missing_counts.values,
            color="#C44E52",
            edgecolor="black",
        )
        max_val = max(missing_counts.values) if len(missing_counts) > 0 else 0
        for bar, count in zip(bars, missing_counts.values):
            pct = (count / total_rows) * 100.0 if total_rows > 0 else 0.0
            ax.text(
                bar.get_width() + max(max_val * 0.015, 5),
                bar.get_y() + bar.get_height() / 2.0,
                f"{int(count)} ({pct:.1f}%)",
                va="center",
                ha="left",
                fontsize=9,
            )
        ax.set_title("Missing Values by Water Quality Feature", fontsize=13, pad=12)
        ax.set_xlabel("Missing Value Count", fontsize=11)
        ax.set_ylabel("Feature", fontsize=11)
        ax.set_xlim(0, max(max_val * 1.22, 10))
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI)
    finally:
        plt.close(fig)
    return out_path


def plot_distributions(
    df: pd.DataFrame, output_dir: Path | None = None
) -> Path:
    """Plot a 3x3 grid of histograms with KDE curves for the 9 features."""
    out_dir = _ensure_output_dir(output_dir)
    out_path = out_dir / "feature_distributions.png"

    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    try:
        for ax, col in zip(axes.flat, FEATURE_COLUMNS):
            series = df[col].dropna()
            sns.histplot(series, kde=True, bins=30, ax=ax, color="#4C72B0")
            ax.set_title(f"{col} Distribution", fontsize=11)
            ax.set_xlabel(col, fontsize=9)
            ax.set_ylabel("Count", fontsize=9)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
        fig.suptitle(
            "Feature Distributions (Cleaned Dataset, Non-Missing Values)",
            fontsize=14,
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def plot_boxplots_by_potability(
    df: pd.DataFrame, output_dir: Path | None = None
) -> Path:
    """Plot a 3x3 grid of feature boxplots grouped by Potability class."""
    out_dir = _ensure_output_dir(output_dir)
    out_path = out_dir / "boxplots_by_potability.png"

    plot_df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    plot_df["PotabilityLabel"] = plot_df[TARGET_COLUMN].map(
        {0: "Non-potable (0)", 1: "Potable (1)"}
    )

    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    try:
        for ax, col in zip(axes.flat, FEATURE_COLUMNS):
            sns.boxplot(
                data=plot_df,
                x="PotabilityLabel",
                y=col,
                hue="PotabilityLabel",
                palette={"Non-potable (0)": "#4C72B0", "Potable (1)": "#55A868"},
                legend=False,
                ax=ax,
            )
            ax.set_title(f"{col} by Potability", fontsize=11)
            ax.set_xlabel("")
            ax.set_ylabel(col, fontsize=9)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
        fig.suptitle(
            "Feature Spread by Potability Class",
            fontsize=14,
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def plot_correlation_heatmap(
    df: pd.DataFrame, output_dir: Path | None = None
) -> Path:
    """Plot an annotated Pearson correlation heatmap including Potability."""
    out_dir = _ensure_output_dir(output_dir)
    out_path = out_dir / "correlation_heatmap.png"

    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    try:
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0.0,
            vmin=-1.0,
            vmax=1.0,
            square=True,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title(
            "Pearson Correlation Matrix (Features and Potability)",
            fontsize=13,
            pad=12,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI)
    finally:
        plt.close(fig)
    return out_path


def plot_feature_vs_target_means(
    df: pd.DataFrame, output_dir: Path | None = None
) -> Path:
    """Plot standardized (z-score) feature means grouped by Potability class."""
    out_dir = _ensure_output_dir(output_dir)
    out_path = out_dir / "feature_vs_target_means.png"

    features = df[FEATURE_COLUMNS]
    means = features.mean(skipna=True)
    stds = features.std(skipna=True).replace(0.0, np.nan)
    z_df = (features - means) / stds
    z_df[TARGET_COLUMN] = df[TARGET_COLUMN]

    grouped = z_df.groupby(TARGET_COLUMN)[FEATURE_COLUMNS].mean().T
    grouped = grouped.rename(columns={0: "Non-potable (0)", 1: "Potable (1)"})

    y_pos = np.arange(len(grouped.index))
    height = 0.36

    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        if "Non-potable (0)" in grouped.columns:
            ax.barh(
                y_pos - height / 2,
                grouped["Non-potable (0)"].values,
                height=height,
                label="Non-potable (0)",
                color="#4C72B0",
                edgecolor="black",
            )
        if "Potable (1)" in grouped.columns:
            ax.barh(
                y_pos + height / 2,
                grouped["Potable (1)"].values,
                height=height,
                label="Potable (1)",
                color="#55A868",
                edgecolor="black",
            )
        ax.axvline(0.0, color="black", linewidth=0.9, linestyle="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(grouped.index, fontsize=10)
        ax.set_xlabel("Standardized Mean (z-score)", fontsize=11)
        ax.set_title(
            "Standardized Feature Means by Potability Class",
            fontsize=13,
            pad=12,
        )
        ax.legend(loc="best")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI)
    finally:
        plt.close(fig)
    return out_path


def generate_all_eda_plots(
    df: pd.DataFrame, output_dir: Path | None = None
) -> list[Path]:
    """Generate all six exploratory plots on the cleaned dataset."""
    return [
        plot_class_balance(df, output_dir=output_dir),
        plot_missing_values(df, output_dir=output_dir),
        plot_distributions(df, output_dir=output_dir),
        plot_boxplots_by_potability(df, output_dir=output_dir),
        plot_correlation_heatmap(df, output_dir=output_dir),
        plot_feature_vs_target_means(df, output_dir=output_dir),
    ]


def plot_confusion_matrices(
    confusion_matrices: dict[str, np.ndarray],
    output_dir: Path | None = None,
) -> Path:
    """Plot side-by-side confusion matrix heatmaps labelled Non-potable/Potable."""
    out_dir = _ensure_output_dir(output_dir)
    out_path = out_dir / "confusion_matrices.png"

    names = list(confusion_matrices.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5))
    if len(names) == 1:
        axes = [axes]

    labels = ["Non-potable", "Potable"]
    try:
        for ax, name in zip(axes, names):
            cm = np.asarray(confusion_matrices[name], dtype=int)
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=labels,
                yticklabels=labels,
                ax=ax,
            )
            ax.set_title(name.replace("_", " ").title(), fontsize=12)
            ax.set_xlabel("Predicted Label", fontsize=10)
            ax.set_ylabel("True Label", fontsize=10)
        fig.suptitle("Test Set Confusion Matrices", fontsize=14, y=1.02)
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def plot_roc_curves(
    roc_data: dict[str, dict[str, object]],
    output_dir: Path | None = None,
) -> Path:
    """Plot test-set ROC curves with AUC scores for all tuned models."""
    out_dir = _ensure_output_dir(output_dir)
    out_path = out_dir / "roc_curves.png"

    fig, ax = plt.subplots(figsize=(7.5, 6))
    try:
        for name, item in roc_data.items():
            fpr = item["fpr"]
            tpr = item["tpr"]
            auc_val = float(item["auc"])
            label = f"{name.replace('_', ' ').title()} (AUC = {auc_val:.3f})"
            ax.plot(fpr, tpr, linewidth=2, label=label)

        ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle="--",
            color="gray",
            linewidth=1.2,
            label="Random Chance (AUC = 0.500)",
        )
        ax.set_title("Test Set ROC Curves", fontsize=13, pad=12)
        ax.set_xlabel("False Positive Rate", fontsize=11)
        ax.set_ylabel("True Positive Rate", fontsize=11)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI)
    finally:
        plt.close(fig)
    return out_path


def plot_feature_importances(
    importance_df: pd.DataFrame,
    best_model_name: str,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Save bar charts for tree feature importances and best-model permutation F1."""
    out_dir = _ensure_output_dir(output_dir)
    tree_path = out_dir / "tree_feature_importance.png"
    perm_path = out_dir / "permutation_importance.png"

    df_tree = importance_df.sort_values("random_forest_importance", ascending=True)
    y_pos = np.arange(len(df_tree))
    height = 0.36

    fig, ax = plt.subplots(figsize=(9, 6))
    try:
        ax.barh(
            y_pos - height / 2,
            df_tree["decision_tree_importance"].values,
            height=height,
            label="Decision Tree",
            color="#DD8452",
            edgecolor="black",
        )
        ax.barh(
            y_pos + height / 2,
            df_tree["random_forest_importance"].values,
            height=height,
            label="Random Forest",
            color="#55A868",
            edgecolor="black",
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_tree["feature"], fontsize=10)
        ax.set_xlabel("Gini Feature Importance", fontsize=11)
        ax.set_title(
            "Tree-Based Feature Importance (Decision Tree vs Random Forest)",
            fontsize=13,
            pad=12,
        )
        ax.legend(loc="lower right")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(tree_path, dpi=DPI)
    finally:
        plt.close(fig)

    df_perm = importance_df.sort_values(
        "best_model_permutation_f1_mean", ascending=True
    )
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    try:
        ax2.barh(
            df_perm["feature"],
            df_perm["best_model_permutation_f1_mean"].values,
            xerr=df_perm["best_model_permutation_f1_std"].values,
            color="#4C72B0",
            edgecolor="black",
            capsize=3,
        )
        ax2.axvline(0.0, color="black", linewidth=0.9, linestyle="--")
        ax2.set_xlabel("Mean F1 Drop on Permutation (Test Set)", fontsize=11)
        ax2.set_title(
            f"Permutation Importance ({best_model_name.replace('_', ' ').title()}, n_repeats=10)",
            fontsize=13,
            pad=12,
        )
        ax2.grid(axis="x", linestyle="--", alpha=0.4)
        fig2.tight_layout()
        fig2.savefig(perm_path, dpi=DPI)
    finally:
        plt.close(fig2)

    return tree_path, perm_path


if __name__ == "__main__":
    from src.data_utils import clean_data, load_data

    raw_df = load_data()
    cleaned_df, _ = clean_data(raw_df)
    paths = generate_all_eda_plots(cleaned_df)
    for path in paths:
        print(f"Saved EDA plot: {path}")
