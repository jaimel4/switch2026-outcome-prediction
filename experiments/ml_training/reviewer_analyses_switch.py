#!/usr/bin/env python3
"""
Analyses requested by the SWITCH+ 2026 reviewers, for the camera-ready.

1. Feature correlation and variance-inflation factors (Reviewer ugzV): how much
   overlapping information is there between predictors, and could the model
   compensate for a missing column?
2. Grouped permutation importance (Reviewer WyeK): one-hot stroke-type dummies
   should count as a single variable, not four separate ones.
3. Bootstrap confidence intervals on ECE (Reviewer WyeK): is GBM's roughly
   sevenfold better calibration a real difference, and does it change model choice?
4. Final selected hyperparameters per model (Reviewer WyeK).

Output: experiments/results/outcome/reviewer_analyses.json

Usage (from project root):
  python experiments/ml_training/reviewer_analyses_switch.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.ml_training.datasets_outcome import (  # noqa: E402
    create_ist_features,
    load_ist_data,
    map_ist_outcome,
    split_data,
)

DATA_DIR = _PROJECT_ROOT / "data" / "ist"
RESULTS = _PROJECT_ROOT / "experiments" / "results" / "outcome"
OUT = RESULTS / "reviewer_analyses.json"
MODELS = ["logistic_regression", "random_forest", "xgboost", "svm"]
DISPLAY = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "Gradient Boosting (GBM)",
    "svm": "SVM",
}


def feature_correlation(X: pd.DataFrame) -> dict:
    """Reviewer ugzV: how much information do the predictors share?"""
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = (
        upper.stack()
        .sort_values(ascending=False)
        .head(12)
        .reset_index()
        .rename(columns={"level_0": "a", "level_1": "b", 0: "r"})
    )

    # Variance inflation factor via the diagonal of the inverse correlation matrix.
    # Guarded: a singular matrix means perfectly collinear columns.
    vif = {}
    try:
        inv = np.linalg.pinv(X.corr().values)
        for name, v in zip(X.columns, np.diag(inv), strict=True):
            vif[name] = float(v)
    except np.linalg.LinAlgError:
        vif = {}

    return {
        "n_features": int(X.shape[1]),
        "top_correlated_pairs": [
            {"a": r.a, "b": r.b, "abs_r": round(float(r.r), 3)} for r in pairs.itertuples()
        ],
        "max_abs_correlation": round(float(pairs["r"].max()), 3),
        "n_pairs_above_0.5": int((upper > 0.5).sum().sum()),
        "n_pairs_above_0.7": int((upper > 0.7).sum().sum()),
        "vif_top": dict(
            sorted(((k, round(v, 2)) for k, v in vif.items()), key=lambda kv: -kv[1])[:8]
        ),
    }


def grouped_importance() -> dict:
    """Reviewer WyeK: sum one-hot dummies back into their source variable."""
    path = RESULTS / "logistic_regression_permutation_importance.csv"
    if not path.exists():
        return {"error": f"missing {path.name}"}
    df = pd.read_csv(path)
    col = "feature" if "feature" in df.columns else df.columns[0]
    imp = "importance_mean" if "importance_mean" in df.columns else df.columns[1]

    def group_of(f: str) -> str:
        f_l = f.lower()
        for prefix, label in [
            ("stroke_type", "Stroke subtype (grouped)"),
            ("tacs", "Stroke subtype (grouped)"),
            ("pacs", "Stroke subtype (grouped)"),
            ("lacs", "Stroke subtype (grouped)"),
            ("pocs", "Stroke subtype (grouped)"),
            ("conscious", "Conscious level (grouped)"),
            ("sbp_cat", "SBP category (grouped)"),
        ]:
            if f_l.startswith(prefix) or prefix in f_l:
                return label
        return f

    df["group"] = df[col].map(group_of)
    grouped = df.groupby("group")[imp].sum().sort_values(ascending=False).reset_index()
    return {
        "ungrouped_top10": [
            {"feature": r[col], "importance": round(float(r[imp]), 5)}
            for _, r in df.nlargest(10, imp).iterrows()
        ],
        "grouped_top10": [
            {"feature": r["group"], "importance": round(float(r[imp]), 5)}
            for _, r in grouped.head(10).iterrows()
        ],
    }


def ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error, equal-width bins (matches the paper)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (y_prob > lo) & (y_prob <= hi) if lo > 0 else (y_prob >= lo) & (y_prob <= hi)
        if m.sum() == 0:
            continue
        total += (m.sum() / len(y_prob)) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(total)


def ece_bootstrap(y_true: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Reviewer WyeK: is the ECE gap between models statistically real?"""
    rng = np.random.default_rng(seed)
    probs = {}
    for m in MODELS:
        p = RESULTS / f"{m}_eval_results.json"
        if p.exists():
            probs[m] = np.asarray(json.loads(p.read_text())["y_prob"], dtype=float)
    if not probs:
        return {"error": "no eval results found"}

    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    draws = {}
    for m, p in probs.items():
        vals = np.array([ece(y_true[i], p[i]) for i in idx])
        draws[m] = vals
        out[DISPLAY[m]] = {
            "ece": round(ece(y_true, p), 4),
            "ci_lower": round(float(np.percentile(vals, 2.5)), 4),
            "ci_upper": round(float(np.percentile(vals, 97.5)), 4),
        }

    # Paired difference: GBM vs logistic regression, the comparison the reviewer asked about.
    if "xgboost" in draws and "logistic_regression" in draws:
        d = draws["logistic_regression"] - draws["xgboost"]
        out["gbm_vs_logreg_difference"] = {
            "mean_difference": round(float(d.mean()), 4),
            "ci_lower": round(float(np.percentile(d, 2.5)), 4),
            "ci_upper": round(float(np.percentile(d, 97.5)), 4),
            "excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0),
        }
    return out


def hyperparameters() -> dict:
    """Reviewer WyeK: report the selected hyperparameters and CV score."""
    out = {}
    for m in MODELS:
        p = RESULTS / f"{m}_results.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        out[DISPLAY[m]] = {
            "best_params": d.get("best_params"),
            "cv_auroc": round(d.get("cv_auroc", float("nan")), 4),
            "test_auroc": round(d.get("test_auroc", float("nan")), 4),
        }
    return out


def main() -> None:
    print("Loading IST and rebuilding the exact test split (stratified, seed 42)...")
    df = load_ist_data(DATA_DIR)
    y_all = map_ist_outcome(df, outcome_type="poor")
    X_all, _ = create_ist_features(df)
    mask = y_all.notna()
    X_all, y_all = X_all[mask], y_all[mask]
    splits = split_data(X_all, y_all)
    X_train, _ = splits["train"]
    _, y_test_s = splits["test"]
    y_test = np.asarray(y_test_s, dtype=float)
    print(f"  test set: {len(y_test)} patients (paper reports 2,893)")

    results = {
        "n_test": int(len(y_test)),
        "feature_correlation": feature_correlation(X_train),
        "grouped_importance": grouped_importance(),
        "ece_bootstrap": ece_bootstrap(y_test),
        "hyperparameters": hyperparameters(),
    }
    OUT.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {OUT}\n")

    fc = results["feature_correlation"]
    print(
        f"Correlation: max |r| = {fc['max_abs_correlation']}, "
        f"{fc['n_pairs_above_0.7']} pairs above 0.7, {fc['n_pairs_above_0.5']} above 0.5"
    )
    for p in fc["top_correlated_pairs"][:5]:
        print(f"   {p['a']} ~ {p['b']}: {p['abs_r']}")
    print("\nECE with bootstrap CIs:")
    for k, v in results["ece_bootstrap"].items():
        if isinstance(v, dict) and "ece" in v:
            print(f"   {k:24s} {v['ece']:.4f} [{v['ci_lower']:.4f}, {v['ci_upper']:.4f}]")
    d = results["ece_bootstrap"].get("gbm_vs_logreg_difference")
    if d:
        print(
            f"   LR - GBM difference: {d['mean_difference']:.4f} "
            f"[{d['ci_lower']:.4f}, {d['ci_upper']:.4f}] excludes zero: {d['excludes_zero']}"
        )
    print("\nGrouped importance (top 5):")
    for r in results["grouped_importance"].get("grouped_top10", [])[:5]:
        print(f"   {r['feature']:34s} {r['importance']}")


if __name__ == "__main__":
    main()
