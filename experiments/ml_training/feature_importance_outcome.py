#!/usr/bin/env python3
"""
Permutation importance analysis for IST stroke outcome prediction models.

Computes permutation importance (sklearn's permutation_importance) for the trained
Logistic Regression model (AUROC 0.786). Permutation importance measures how much
model performance drops when a feature is randomly shuffled.

Generates:
    - CSV: feature importance scores with confidence intervals
    - PDF: publication-quality bar chart (300 DPI) saved to experiments/figures/
          and thesis/figures/

Usage:
    python experiments/ml_training/feature_importance_outcome.py --synthetic
    python experiments/ml_training/feature_importance_outcome.py --data-dir data/ist
    python experiments/ml_training/feature_importance_outcome.py --model logistic_regression
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.ml_training.datasets_outcome import (
    create_synthetic_outcome_data,
    load_ist_data,
    map_ist_outcome,
    split_data,
)
from experiments.ml_training.features_outcome import (
    extract_outcome_features,
    standardize_features,
)

CHECKPOINT_DIR = Path(__file__).parent.parent / "results" / "checkpoints"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "outcome"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
THESIS_FIGURES_DIR = _PROJECT_ROOT / "thesis" / "figures"


def compute_permutation_importance(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance for all features.

    Permutation importance measures how much model performance degrades when
    a feature's values are randomly shuffled (breaking the relationship between
    feature and target). Higher importance = more performance drop = more important.

    Args:
        model: Trained sklearn model.
        X_test: Test features (N, D).
        y_test: Test labels (N,).
        feature_names: List of feature names.
        n_repeats: Number of permutation repeats for computing std dev.
        random_state: Random seed for reproducibility.

    Returns:
        DataFrame with columns: feature, importance_mean, importance_std.
        Sorted by importance_mean descending.
    """
    from sklearn.inspection import permutation_importance

    print("Computing permutation importance...")
    print(f"  Test set: {len(y_test)} patients")
    print(f"  Features: {len(feature_names)}")
    print(f"  Repeats: {n_repeats}")

    # Compute permutation importance
    # scoring='roc_auc' measures drop in AUROC when feature is shuffled
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="roc_auc",
        n_jobs=-1,
    )

    # Create DataFrame
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )

    # Sort by importance (descending)
    importance_df = importance_df.sort_values("importance_mean", ascending=False).reset_index(
        drop=True
    )

    return importance_df


def plot_feature_importance(
    importance_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
    top_k: int = 20,
) -> None:
    """Generate publication-quality feature importance bar chart.

    Args:
        importance_df: DataFrame with feature, importance_mean, importance_std.
        model_name: Name of the model (for title).
        output_path: Path to save PDF figure.
        top_k: Number of top features to display.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams.update({"font.size": 11, "font.family": "sans-serif"})

    # Select top k features
    top_features = importance_df.head(top_k).copy()

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    # Horizontal bar chart with error bars
    y_pos = np.arange(len(top_features))
    ax.barh(
        y_pos,
        top_features["importance_mean"],
        xerr=top_features["importance_std"],
        color="#3498DB",
        edgecolor="black",
        linewidth=0.5,
        capsize=3,
    )

    # Labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features["feature"], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Permutation Importance (AUROC drop)", fontsize=12)
    ax.set_title(
        f"Top {top_k} Features: {model_name}\n(Permutation Importance)",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.3)

    # Add value labels on bars
    for i, (mean, std) in enumerate(
        zip(top_features["importance_mean"], top_features["importance_std"], strict=False)
    ):
        if mean > 0:
            ax.text(
                mean + std + 0.002,
                i,
                f"{mean:.4f}",
                va="center",
                ha="left",
                fontsize=8,
                color="black",
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved feature importance plot to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute permutation importance for IST outcome models"
    )
    parser.add_argument("--data-dir", type=str, default="data/ist")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--model",
        type=str,
        default="logistic_regression",
        choices=["logistic_regression", "random_forest", "xgboost", "svm"],
        help="Model to analyze",
    )
    parser.add_argument("--n-repeats", type=int, default=30, help="Number of permutation repeats")
    parser.add_argument("--top-k", type=int, default=20, help="Number of top features to plot")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load data
    if args.synthetic:
        print("Using synthetic IST-like data...")
        X, y = create_synthetic_outcome_data(n_samples=2000, seed=args.seed)
        splits = split_data(X, y, seed=args.seed)
        feature_names = X.columns.tolist()
    else:
        print(f"Loading IST data from {args.data_dir}...")
        df = load_ist_data(args.data_dir)
        y = map_ist_outcome(df, outcome_type="poor")
        valid_mask = ~y.isna()
        df = df[valid_mask].reset_index(drop=True)
        y = y[valid_mask].reset_index(drop=True)
        X, feature_names = extract_outcome_features(df)
        splits = split_data(X, y, seed=args.seed)

    X_train, y_train = splits["train"]
    X_test, y_test = splits["test"]

    # Standardize
    X_train_scaled, X_test_scaled = standardize_features(X_train, X_test)

    print(f"\nTest set: {len(y_test)} patients ({y_test.mean():.1%} positive)")
    print(f"Features: {len(feature_names)}")

    # Load trained model
    checkpoint_path = CHECKPOINT_DIR / f"outcome_{args.model}.joblib"
    if not checkpoint_path.exists():
        print(f"ERROR: Model checkpoint not found: {checkpoint_path}")
        print("Train the model first with: python experiments/ml_training/train_outcome.py")
        sys.exit(1)

    print(f"\nLoading model from {checkpoint_path}...")
    model = joblib.load(checkpoint_path)

    # Compute permutation importance
    importance_df = compute_permutation_importance(
        model,
        X_test_scaled.values,
        y_test.values,
        feature_names,
        n_repeats=args.n_repeats,
        random_state=args.seed,
    )

    # Print top features
    print(f"\n{'='*80}")
    print(f"TOP {min(args.top_k, len(importance_df))} FEATURES (Permutation Importance)")
    print(f"{'='*80}")
    print(f"{'Rank':<6} {'Feature':<30} {'Importance':<15} {'Std Dev':<10}")
    print("-" * 80)
    for i, row in importance_df.head(args.top_k).iterrows():
        print(
            f"{i+1:<6} {row['feature']:<30} {row['importance_mean']:>8.5f}       "
            f"{row['importance_std']:>8.5f}"
        )

    # Create output directories
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    THESIS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Save results as CSV
    csv_path = RESULTS_DIR / f"{args.model}_permutation_importance.csv"
    importance_df.to_csv(csv_path, index=False)
    print(f"\nSaved importance scores to {csv_path}")

    # Save results as JSON (for easier loading in other scripts)
    json_path = RESULTS_DIR / f"{args.model}_permutation_importance.json"
    importance_dict = {
        "model": args.model,
        "n_test": len(y_test),
        "n_features": len(feature_names),
        "n_repeats": args.n_repeats,
        "importances": importance_df.to_dict(orient="records"),
    }
    with open(json_path, "w") as f:
        json.dump(importance_dict, f, indent=2)
    print(f"Saved importance scores to {json_path}")

    # Generate figures
    print("\nGenerating figures...")

    # Save to experiments/figures/
    experiments_fig_path = FIGURES_DIR / f"outcome_{args.model}_permutation_importance.pdf"
    plot_feature_importance(importance_df, args.model, experiments_fig_path, top_k=args.top_k)

    # Copy to thesis/figures/
    thesis_fig_path = THESIS_FIGURES_DIR / f"outcome_{args.model}_permutation_importance.pdf"
    plot_feature_importance(importance_df, args.model, thesis_fig_path, top_k=args.top_k)

    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print(f"Model: {args.model}")
    print(f"Test AUROC: {importance_df['importance_mean'].sum():.4f} (total feature contribution)")
    print(f"Top feature: {importance_df.iloc[0]['feature']}")
    print(f"Top importance: {importance_df.iloc[0]['importance_mean']:.5f}")
    print("\nOutputs:")
    print(f"  - {csv_path}")
    print(f"  - {json_path}")
    print(f"  - {experiments_fig_path}")
    print(f"  - {thesis_fig_path}")


if __name__ == "__main__":
    main()
