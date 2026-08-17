#!/usr/bin/env python3
"""
Train classical ML models for stroke outcome prediction.

Trains 4 models on IST (International Stroke Trial) data for 6-month outcome
prediction: poor outcome (death or dependence) vs good outcome (recovered).

Models:
    1. Logistic Regression (L2 penalty)
    2. Random Forest
    3. Gradient Boosting (sklearn GradientBoostingClassifier)
    4. SVM (RBF kernel)

Protocol:
    1. Extract ~25-35 clinical features from IST data
    2. Binary target: poor outcome (dead or dependent) vs good (recovered)
    3. GridSearchCV with 5-fold stratified CV on training set
    4. Retrain best params on full training set
    5. Evaluate on held-out test set with bootstrap 95% CIs

Usage:
    python experiments/ml_training/train_outcome.py --synthetic
    python experiments/ml_training/train_outcome.py --data-dir data/ist
    python experiments/ml_training/train_outcome.py --synthetic --outcome death
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import contextlib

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

RESULTS_DIR = Path(__file__).parent.parent / "results" / "outcome"
CHECKPOINT_DIR = Path(__file__).parent.parent / "results" / "checkpoints"


def get_model_configs() -> dict:
    """Return GridSearchCV configurations for all outcome prediction models."""
    return {
        "logistic_regression": {
            "model_class": "sklearn.linear_model.LogisticRegression",
            "param_grid": {
                "C": [0.001, 0.01, 0.1, 1.0, 10.0],
                "penalty": ["l2"],
                "solver": ["lbfgs"],
                "max_iter": [1000],
                "class_weight": ["balanced", None],
            },
            "cv_folds": 5,
        },
        "random_forest": {
            "model_class": "sklearn.ensemble.RandomForestClassifier",
            "param_grid": {
                "n_estimators": [100, 200, 300],
                "max_depth": [5, 10, 15, 20, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "class_weight": ["balanced", None],
            },
            "cv_folds": 5,
        },
        "xgboost": {
            "model_class": "sklearn.ensemble.GradientBoostingClassifier",
            "param_grid": {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
            },
            "cv_folds": 5,
        },
        "svm": {
            "model_class": "sklearn.svm.SVC",
            "param_grid": {
                "C": [0.1, 1.0, 10.0, 100.0],
                "gamma": ["scale", "auto"],
                "kernel": ["rbf"],
                "probability": [True],
                "class_weight": ["balanced", None],
            },
            "cv_folds": 5,
        },
    }


def create_model(model_class_str: str):
    """Instantiate a sklearn model from its class string."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    model_map = {
        "sklearn.linear_model.LogisticRegression": LogisticRegression,
        "sklearn.ensemble.RandomForestClassifier": RandomForestClassifier,
        "sklearn.ensemble.GradientBoostingClassifier": GradientBoostingClassifier,
        "sklearn.svm.SVC": SVC,
    }
    cls = model_map[model_class_str]
    return cls()


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: callable,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> tuple[float, float]:
    """Compute bootstrap confidence intervals for a metric.

    Args:
        y_true: Ground truth labels (N,).
        y_prob: Predicted probabilities (N,).
        metric_fn: Function that takes (y_true, y_prob) and returns a scalar.
        n_bootstrap: Number of bootstrap resamples.
        confidence_level: Confidence level (e.g. 0.95 for 95% CI).
        random_seed: Random seed.

    Returns:
        Tuple of (ci_lower, ci_upper).
    """
    rng = np.random.default_rng(random_seed)
    alpha = 1 - confidence_level

    bootstrap_scores = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        y_t = y_true[indices]
        y_p = y_prob[indices]
        if len(np.unique(y_t)) > 1:
            with contextlib.suppress(Exception):
                bootstrap_scores.append(metric_fn(y_t, y_p))

    if bootstrap_scores:
        ci_lower = float(np.percentile(bootstrap_scores, 100 * alpha / 2))
        ci_upper = float(np.percentile(bootstrap_scores, 100 * (1 - alpha / 2)))
    else:
        ci_lower = ci_upper = 0.0

    return ci_lower, ci_upper


def train_and_evaluate(
    name: str,
    config: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Train a single outcome prediction model with GridSearchCV and evaluate.

    Args:
        name: Model name (e.g., "logistic_regression").
        config: Model configuration dict.
        X_train: Training features (already standardized).
        y_train: Training labels (binary).
        X_test: Test features (already standardized).
        y_test: Test labels (binary).

    Returns:
        Dict with model name, best params, and evaluation metrics.
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from sklearn.model_selection import GridSearchCV

    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"{'='*60}")

    # GridSearchCV
    model = create_model(config["model_class"])
    grid_search = GridSearchCV(
        model,
        config["param_grid"],
        cv=config["cv_folds"],
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
    )

    start_time = time.time()
    grid_search.fit(X_train, y_train)
    train_time = time.time() - start_time

    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Best CV AUROC: {grid_search.best_score_:.4f}")
    print(f"  Training time: {train_time:.1f}s")

    # Evaluate on test set
    best_model = grid_search.best_estimator_

    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test)[:, 1]
    elif hasattr(best_model, "decision_function"):
        y_prob = best_model.decision_function(X_test)
    else:
        y_prob = best_model.predict(X_test).astype(float)

    y_pred = best_model.predict(X_test)

    # Compute metrics
    auroc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.0
    auprc = average_precision_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.0
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    # Bootstrap 95% CIs
    auroc_ci = bootstrap_ci(y_test, y_prob, roc_auc_score)
    auprc_ci = bootstrap_ci(y_test, y_prob, average_precision_score)

    results = {
        "model": name,
        "best_params": {k: str(v) for k, v in grid_search.best_params_.items()},
        "cv_auroc": round(grid_search.best_score_, 4),
        "test_auroc": round(auroc, 4),
        "test_auroc_ci_lower": round(auroc_ci[0], 4),
        "test_auroc_ci_upper": round(auroc_ci[1], 4),
        "test_auprc": round(auprc, 4),
        "test_auprc_ci_lower": round(auprc_ci[0], 4),
        "test_auprc_ci_upper": round(auprc_ci[1], 4),
        "test_accuracy": round(accuracy, 4),
        "test_f1": round(f1, 4),
        "test_sensitivity": round(sensitivity, 4),
        "test_specificity": round(specificity, 4),
        "confusion_matrix": cm.tolist(),
        "train_time_seconds": round(train_time, 1),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "train_positive_rate": round(y_train.mean(), 4),
        "test_positive_rate": round(y_test.mean(), 4),
    }

    print(f"  Test AUROC: {auroc:.4f} [{auroc_ci[0]:.4f}, {auroc_ci[1]:.4f}]")
    print(f"  Test AUPRC: {auprc:.4f} [{auprc_ci[0]:.4f}, {auprc_ci[1]:.4f}]")
    print(f"  Test Accuracy: {accuracy:.4f}")
    print(f"  Test F1: {f1:.4f}")
    print(f"  Sensitivity: {sensitivity:.4f}")
    print(f"  Specificity: {specificity:.4f}")

    return results, best_model


def run_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict]:
    """Train and evaluate all outcome prediction models.

    Args:
        X_train: Training features.
        y_train: Training labels (binary: poor outcome).
        X_test: Test features.
        y_test: Test labels.

    Returns:
        List of result dicts, one per model.
    """
    configs = get_model_configs()
    all_results = []

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for name, config in configs.items():
        results, model = train_and_evaluate(name, config, X_train, y_train, X_test, y_test)
        all_results.append(results)

        # Save results
        with open(RESULTS_DIR / f"{name}_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved results to {RESULTS_DIR / f'{name}_results.json'}")

        # Save model checkpoint
        checkpoint_path = CHECKPOINT_DIR / f"outcome_{name}.joblib"
        joblib.dump(model, checkpoint_path)
        print(f"  Saved model to {checkpoint_path}")

    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ML models for stroke outcome prediction")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/ist",
        help="Path to IST dataset directory",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data for testing the pipeline",
    )
    parser.add_argument(
        "--outcome",
        type=str,
        default="poor",
        choices=["poor", "death", "dependent"],
        help="Outcome type to predict",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.synthetic:
        print("Using synthetic IST-like data for pipeline testing...")
        X, y = create_synthetic_outcome_data(n_samples=2000, seed=args.seed)
        splits = split_data(X, y, seed=args.seed)

    else:
        print(f"Loading IST data from {args.data_dir}...")
        df = load_ist_data(args.data_dir)
        y = map_ist_outcome(df, outcome_type=args.outcome)

        # Remove rows with missing outcome
        valid_mask = ~y.isna()
        df = df[valid_mask].reset_index(drop=True)
        y = y[valid_mask].reset_index(drop=True)

        X, feature_names = extract_outcome_features(df)
        print(f"Extracted {len(feature_names)} features")

        splits = split_data(X, y, seed=args.seed)

    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    print(f"\nTrain: {len(y_train)} patients ({y_train.mean():.1%} positive)")
    print(f"Val:   {len(y_val)} patients ({y_val.mean():.1%} positive)")
    print(f"Test:  {len(y_test)} patients ({y_test.mean():.1%} positive)")
    print(f"Feature dimension: {X_train.shape[1]}")

    # Standardize features
    X_train_scaled, X_val_scaled, X_test_scaled = standardize_features(X_train, X_val, X_test)

    # Train all models
    all_results = run_all_models(
        X_train_scaled.values,
        y_train.values,
        X_test_scaled.values,
        y_test.values,
    )

    # Print summary
    print(f"\n{'='*80}")
    print("OUTCOME PREDICTION MODEL COMPARISON")
    print(f"{'='*80}")
    print(f"{'Model':<25} {'AUROC':>12} {'AUPRC':>12} {'Sens':>8} {'Spec':>8} {'F1':>8}")
    print("-" * 80)
    for r in all_results:
        auroc_str = (
            f"{r['test_auroc']:.4f} [{r['test_auroc_ci_lower']:.3f},{r['test_auroc_ci_upper']:.3f}]"
        )
        auprc_str = (
            f"{r['test_auprc']:.4f} [{r['test_auprc_ci_lower']:.3f},{r['test_auprc_ci_upper']:.3f}]"
        )
        print(
            f"{r['model']:<25} {auroc_str:>12} {auprc_str:>12} "
            f"{r['test_sensitivity']:>8.4f} {r['test_specificity']:>8.4f} "
            f"{r['test_f1']:>8.4f}"
        )


if __name__ == "__main__":
    main()
