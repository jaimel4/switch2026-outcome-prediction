#!/usr/bin/env python3
"""
Regenerate the SWITCH+ feature-importance figure using grouped permutation
importance (Reviewer WyeK), replacing the version that permuted one-hot dummies
independently.

Reads experiments/results/outcome/grouped_importance.json and writes
papers/switch2026/figures/feature_importance.pdf.

Designed to stay legible in greyscale print: grey bars, no hue-dependent
encoding, grouped variables marked by hatching rather than colour.

Usage (from project root):
  python experiments/figure_scripts/generate_switch_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC = _PROJECT_ROOT / "experiments" / "results" / "outcome" / "grouped_importance.json"
OUT = _PROJECT_ROOT / "papers" / "switch2026" / "figures" / "feature_importance.pdf"

LABELS = {
    "deficit_severity": "Deficit severity",
    "age": "Age",
    "Conscious level": "Conscious level*",
    "Stroke subtype": "Stroke subtype*",
    "age_deficit_interaction": "Age $\\times$ deficit",
    "sex_male": "Sex (male)",
    "deficit_count": "Deficit count",
    "atrial_fib": "Atrial fibrillation",
    "prior_aspirin": "Prior aspirin",
    "visible_infarct": "Visible infarct",
    "sbp": "Systolic BP",
    "sbp_high": "Systolic BP high",
}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


CAL_OUT = _PROJECT_ROOT / "papers" / "switch2026" / "figures" / "calibration.pdf"
RESULTS = _PROJECT_ROOT / "experiments" / "results" / "outcome"
# Reviewer WyeK: the previous figure labelled this model "XGBoost"; it is sklearn's
# GradientBoostingClassifier, so it is labelled GBM here to match the text.
CAL_MODELS = [
    ("logistic_regression", "Logistic Regression", "o", "#666666", "-"),
    ("xgboost", "GBM", "s", "black", "-"),
]


def calibration_figure() -> None:
    """Reliability diagram, rebuilt from stored predictions with correct labels."""
    import sys

    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))
    import numpy as np

    from experiments.ml_training.datasets_outcome import (
        create_ist_features,
        load_ist_data,
        map_ist_outcome,
        split_data,
    )

    df = load_ist_data(_PROJECT_ROOT / "data" / "ist")
    y_all = map_ist_outcome(df, outcome_type="poor")
    X_all, _ = create_ist_features(df)
    mask = y_all.notna()
    splits = split_data(X_all[mask], y_all[mask])
    _, y_test = splits["test"]
    y_true = np.asarray(y_test, dtype=float)

    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.plot([0, 1], [0, 1], ls=":", color="#999999", lw=1, label="Perfect calibration")
    edges = np.linspace(0, 1, 11)
    for key, label, marker, colour, ls in CAL_MODELS:
        path = RESULTS / f"{key}_eval_results.json"
        if not path.exists():
            continue
        p_hat = np.asarray(json.loads(path.read_text())["y_prob"], dtype=float)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = (p_hat > lo) & (p_hat <= hi) if lo > 0 else (p_hat >= lo) & (p_hat <= hi)
            if m.sum() < 10:
                continue
            xs.append(p_hat[m].mean())
            ys.append(y_true[m].mean())
        ax.plot(xs, ys, marker=marker, color=colour, ls=ls, lw=1.2, ms=4, label=label)

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(CAL_OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {CAL_OUT}")


def main() -> None:
    data = json.loads(SRC.read_text())
    rows = data["importance"][:10][::-1]  # top 10, ascending for a horizontal bar chart

    labels = [LABELS.get(r["feature"], r["feature"]) for r in rows]
    means = [r["importance_mean"] for r in rows]
    stds = [r["importance_std"] for r in rows]
    grouped = [r["n_columns"] > 1 for r in rows]

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bars = ax.barh(
        range(len(rows)),
        means,
        xerr=stds,
        color=["#8c8c8c" if g else "#d0d0d0" for g in grouped],
        edgecolor="black",
        linewidth=0.6,
        error_kw={"ecolor": "#333333", "elinewidth": 0.8, "capsize": 2},
    )
    for bar, g in zip(bars, grouped, strict=True):
        if g:
            bar.set_hatch("//")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Drop in test AUROC when permuted (30 repeats)")
    ax.set_xlim(left=0)
    ax.text(
        0.98,
        0.04,
        "* one-hot columns permuted as a block",
        transform=ax.transAxes,
        ha="right",
        fontsize=7,
        color="#444444",
    )
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")
    calibration_figure()


if __name__ == "__main__":
    main()
