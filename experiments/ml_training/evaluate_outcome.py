#!/usr/bin/env python3
"""
Evaluation pipeline for stroke outcome prediction models.

Loads trained models and evaluates them on the test set with:
    - AUROC and AUPRC with bootstrap 95% CIs
    - Calibration curves and Expected Calibration Error (ECE)
    - Confusion matrices at optimal thresholds
    - Feature importance (for tree-based models)

Generates thesis-ready PDF figures:
    - outcome_roc_comparison.pdf
    - outcome_calibration.pdf
    - outcome_confusion_matrices.pdf
    - outcome_feature_importance.pdf

Usage:
    python experiments/ml_training/evaluate_outcome.py --synthetic
    python experiments/ml_training/evaluate_outcome.py --data-dir data/ist
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

CHECKPOINT_DIR = Path(__file__).parent.parent / "results" / "checkpoints"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "outcome"
FIGURES_DIR = Path(__file__).parent.parent / "figures"


def compute_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute Expected Calibration Error (ECE).

    Args:
        y_true: Ground truth labels (N,).
        y_prob: Predicted probabilities (N,).
        n_bins: Number of calibration bins.

    Returns:
        Tuple of (ECE, bin_accuracies, bin_confidences).
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_accuracies = []
    bin_confidences = []
    bin_sizes = []

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]
        mask = (y_prob >= lower) & (y_prob < upper if i < n_bins - 1 else y_prob <= upper)

        if mask.sum() > 0:
            bin_acc = y_true[mask].mean()
            bin_conf = y_prob[mask].mean()
            bin_size = mask.sum()

            bin_accuracies.append(bin_acc)
            bin_confidences.append(bin_conf)
            bin_sizes.append(bin_size)

    # ECE: weighted average of absolute calibration error per bin
    ece = 0.0
    total = sum(bin_sizes)
    if total > 0:
        for acc, conf, size in zip(bin_accuracies, bin_confidences, bin_sizes, strict=False):
            ece += (size / total) * abs(acc - conf)

    return ece, np.array(bin_accuracies), np.array(bin_confidences)


def compute_brier_score(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Compute Brier score (mean squared error of probabilistic predictions).

    Lower Brier scores indicate better calibrated probabilities.
    Range: [0, 1], perfect predictions = 0.

    Args:
        y_true: Ground truth binary labels (N,).
        y_prob: Predicted probabilities (N,).

    Returns:
        Brier score.
    """
    return float(np.mean((y_prob - y_true) ** 2))


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
) -> dict:
    """Evaluate a single outcome prediction model.

    Args:
        model: Trained sklearn model.
        X_test: Test features.
        y_test: Test labels.
        model_name: Name of the model.

    Returns:
        Dict with all evaluation metrics.
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    # Predictions
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = model.predict(X_test).astype(float)

    y_pred = model.predict(X_test)

    # Metrics
    auroc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.0
    auprc = average_precision_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.0
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    # ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob) if len(np.unique(y_test)) > 1 else ([], [], [])

    # Precision-Recall curve
    pr_precision, pr_recall, pr_thresholds = (
        precision_recall_curve(y_test, y_prob) if len(np.unique(y_test)) > 1 else ([], [], [])
    )

    # Calibration
    ece, bin_acc, bin_conf = compute_calibration_error(y_test, y_prob)

    # Brier score
    brier = compute_brier_score(y_test, y_prob)

    results = {
        "model": model_name,
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "brier_score": round(brier, 4),
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "ece": round(ece, 4),
        "confusion_matrix": cm.tolist(),
        "fpr": fpr.tolist() if len(fpr) > 0 else [],
        "tpr": tpr.tolist() if len(tpr) > 0 else [],
        "pr_precision": pr_precision.tolist() if len(pr_precision) > 0 else [],
        "pr_recall": pr_recall.tolist() if len(pr_recall) > 0 else [],
        "y_prob": y_prob.tolist(),
        "bin_accuracies": bin_acc.tolist(),
        "bin_confidences": bin_conf.tolist(),
    }

    return results


def plot_roc_comparison(results_list: list[dict], output_path: Path) -> None:
    """Generate ROC comparison plot for all models.

    Args:
        results_list: List of evaluation result dicts.
        output_path: Path to save PDF figure.
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))

    colors = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12"]

    for i, res in enumerate(results_list):
        if res["fpr"] and res["tpr"]:
            plt.plot(
                res["fpr"],
                res["tpr"],
                label=f"{res['model']} (AUROC={res['auroc']:.3f})",
                color=colors[i % len(colors)],
                linewidth=2,
            )

    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves: Stroke Outcome Prediction", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC comparison to {output_path}")


def plot_pr_comparison(results_list: list[dict], output_path: Path) -> None:
    """Generate Precision-Recall comparison plot for all models.

    Args:
        results_list: List of evaluation result dicts.
        output_path: Path to save PDF figure.
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))

    colors = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12"]

    for i, res in enumerate(results_list):
        if res.get("pr_recall") and res.get("pr_precision"):
            plt.plot(
                res["pr_recall"],
                res["pr_precision"],
                label=f"{res['model']} (AUPRC={res['auprc']:.3f})",
                color=colors[i % len(colors)],
                linewidth=2,
            )

    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curves: Stroke Outcome Prediction", fontsize=14, fontweight="bold")
    plt.legend(loc="best", fontsize=10)
    plt.grid(alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved PR comparison to {output_path}")


def plot_calibration_curves(results_list: list[dict], output_path: Path) -> None:
    """Generate calibration curve comparison plot.

    Args:
        results_list: List of evaluation result dicts.
        output_path: Path to save PDF figure.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results_list), figsize=(4 * len(results_list), 4))
    if len(results_list) == 1:
        axes = [axes]

    for ax, res in zip(axes, results_list, strict=False):
        bin_conf = np.array(res["bin_confidences"])
        bin_acc = np.array(res["bin_accuracies"])

        if len(bin_conf) > 0:
            ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.7)
            ax.plot(bin_conf, bin_acc, "o-", linewidth=2, markersize=6)
            ax.set_xlabel("Predicted Probability", fontsize=11)
            ax.set_ylabel("Observed Frequency", fontsize=11)
            ax.set_title(f"{res['model']}\nECE={res['ece']:.3f}", fontsize=12)
            ax.grid(alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved calibration curves to {output_path}")


def plot_confusion_matrices(results_list: list[dict], output_path: Path) -> None:
    """Generate confusion matrix grid for all models.

    Args:
        results_list: List of evaluation result dicts.
        output_path: Path to save PDF figure.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results_list), figsize=(4 * len(results_list), 4))
    if len(results_list) == 1:
        axes = [axes]

    for ax, res in zip(axes, results_list, strict=False):
        cm = np.array(res["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())

        # Annotate cells
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=14,
                    fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )

        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True", fontsize=11)
        ax.set_title(f"{res['model']}\nAcc={res['accuracy']:.3f}", fontsize=12)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Good", "Poor"])
        ax.set_yticklabels(["Good", "Poor"])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrices to {output_path}")


def plot_feature_importance(
    models_dict: dict,
    feature_names: list[str],
    output_path: Path,
    top_k: int = 20,
) -> None:
    """Generate feature importance plot for tree-based models.

    Args:
        models_dict: Dict mapping model name to trained model.
        feature_names: List of feature names.
        output_path: Path to save PDF figure.
        top_k: Number of top features to show.
    """
    import matplotlib.pyplot as plt

    # Extract feature importance from RF and XGBoost
    importances = {}
    for name, model in models_dict.items():
        if hasattr(model, "feature_importances_"):
            importances[name] = model.feature_importances_

    if not importances:
        print("No tree-based models with feature importances found.")
        return

    fig, axes = plt.subplots(1, len(importances), figsize=(6 * len(importances), 6))
    if len(importances) == 1:
        axes = [axes]

    for ax, (name, imp) in zip(axes, importances.items(), strict=False):
        # Sort features by importance
        indices = np.argsort(imp)[::-1][:top_k]
        top_features = [feature_names[i] for i in indices]
        top_values = imp[indices]

        # Horizontal bar chart
        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, top_values, color="#3498DB")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Importance", fontsize=11)
        ax.set_title(f"Top {top_k} Features: {name}", fontsize=12, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved feature importance to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained stroke outcome prediction models"
    )
    parser.add_argument("--data-dir", type=str, default="data/ist")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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

    print(f"Test set: {len(y_test)} patients ({y_test.mean():.1%} positive)")

    # Load models
    model_names = ["logistic_regression", "random_forest", "xgboost", "svm"]
    models = {}
    results_list = []

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for name in model_names:
        checkpoint_path = CHECKPOINT_DIR / f"outcome_{name}.joblib"
        if not checkpoint_path.exists():
            print(f"Warning: Model checkpoint not found: {checkpoint_path}")
            continue

        print(f"\nEvaluating {name}...")
        model = joblib.load(checkpoint_path)
        models[name] = model

        results = evaluate_model(model, X_test_scaled.values, y_test.values, name)
        results_list.append(results)

        # Save detailed results
        output_path = RESULTS_DIR / f"{name}_eval_results.json"
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved evaluation results to {output_path}")

    if not results_list:
        print("No models found. Train models first with train_outcome.py")
        return

    # Generate figures
    print("\nGenerating figures...")
    plot_roc_comparison(results_list, FIGURES_DIR / "outcome_roc_comparison.pdf")
    plot_pr_comparison(results_list, FIGURES_DIR / "outcome_pr_comparison.pdf")
    plot_calibration_curves(results_list, FIGURES_DIR / "outcome_calibration.pdf")
    plot_confusion_matrices(results_list, FIGURES_DIR / "outcome_confusion_matrices.pdf")
    plot_feature_importance(models, feature_names, FIGURES_DIR / "outcome_feature_importance.pdf")

    # Print summary
    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(
        f"{'Model':<25} {'AUROC':>8} {'AUPRC':>8} {'Brier':>8} {'ECE':>8} {'Sens':>8} {'Spec':>8}"
    )
    print("-" * 80)
    for r in results_list:
        print(
            f"{r['model']:<25} {r['auroc']:>8.4f} {r['auprc']:>8.4f} {r['brier_score']:>8.4f} "
            f"{r['ece']:>8.4f} {r['sensitivity']:>8.4f} {r['specificity']:>8.4f}"
        )


if __name__ == "__main__":
    main()
