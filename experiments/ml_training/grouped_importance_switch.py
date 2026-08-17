#!/usr/bin/env python3
"""
Grouped permutation importance for the SWITCH+ camera-ready (Reviewer WyeK).

The reviewer asked that one-hot stroke-type dummies be treated as a single
variable rather than appearing separately. Simply summing the per-dummy
importances is not valid: sklearn's permutation_importance shuffles each column
independently, which for one-hot columns creates impossible patients (drowsy and
unconscious at once, or neither). That is why `conscious_u` carries a large
negative importance in the original run.

The correct treatment is to permute all dummies belonging to one categorical
*together*, preserving mutual exclusivity. This script does that, and first
reproduces the published test AUROC so the numbers can be trusted.

Output: experiments/results/outcome/grouped_importance.json

Usage (from project root):
  python experiments/ml_training/grouped_importance_switch.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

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
OUT = _PROJECT_ROOT / "experiments" / "results" / "outcome" / "grouped_importance.json"
PUBLISHED_TEST_AUROC = 0.7856

# Columns that belong to one underlying categorical and must be permuted together.
GROUPS = {
    "Conscious level": ["conscious_f", "conscious_d", "conscious_u"],
    "Stroke subtype": ["stype_tacs", "stype_pacs", "stype_lacs", "stype_pocs"],
}


def grouped_permutation_importance(
    model, X: pd.DataFrame, y: np.ndarray, groups: dict, n_repeats: int = 30, seed: int = 42
) -> pd.DataFrame:
    """Permute each group's columns jointly, keeping rows aligned within a group."""
    rng = np.random.default_rng(seed)
    baseline = roc_auc_score(y, model.predict_proba(X)[:, 1])

    # Every column not in a declared group is its own group of one.
    grouped_cols = {c for cols in groups.values() for c in cols}
    all_groups = dict(groups)
    for c in X.columns:
        if c not in grouped_cols:
            all_groups[c] = [c]

    rows = []
    for name, cols in all_groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            order = rng.permutation(len(Xp))
            # One shared permutation across the group's columns preserves the
            # one-hot structure: each patient keeps a valid category, just
            # someone else's.
            Xp[cols] = Xp[cols].to_numpy()[order]
            drops.append(baseline - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append(
            {
                "feature": name,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
                "n_columns": len(cols),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False)


def main() -> None:
    print("Rebuilding the published split and refitting logistic regression...")
    df = load_ist_data(DATA_DIR)
    y_all = map_ist_outcome(df, outcome_type="poor")
    X_all, _ = create_ist_features(df)
    mask = y_all.notna()
    X_all, y_all = X_all[mask], y_all[mask]
    splits = split_data(X_all, y_all)
    X_train, y_train = splits["train"]
    X_test, y_test = splits["test"]

    scaler = StandardScaler().fit(X_train)
    X_train_s = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    # Hyperparameters as selected by the original 5-fold grid search.
    model = LogisticRegression(
        C=10.0, class_weight="balanced", max_iter=1000, penalty="l2", solver="lbfgs"
    ).fit(X_train_s, y_train)

    auroc = roc_auc_score(y_test, model.predict_proba(X_test_s)[:, 1])
    delta = abs(auroc - PUBLISHED_TEST_AUROC)
    print(
        f"  reproduced test AUROC {auroc:.4f} vs published {PUBLISHED_TEST_AUROC:.4f} "
        f"(delta {delta:.4f})"
    )
    if delta > 0.01:
        raise SystemExit(
            "Reproduction differs from the published value by more than 0.01 — "
            "not proceeding, the numbers would not be trustworthy."
        )

    print("Computing grouped permutation importance (30 repeats)...")
    imp = grouped_permutation_importance(model, X_test_s, np.asarray(y_test), GROUPS)

    OUT.write_text(
        json.dumps(
            {
                "reproduced_test_auroc": round(float(auroc), 4),
                "published_test_auroc": PUBLISHED_TEST_AUROC,
                "groups": dict(GROUPS),
                "importance": [
                    {
                        "feature": r.feature,
                        "importance_mean": round(r.importance_mean, 5),
                        "importance_std": round(r.importance_std, 5),
                        "n_columns": int(r.n_columns),
                    }
                    for r in imp.itertuples()
                ],
            },
            indent=2,
        )
    )
    print(f"\nWrote {OUT}\n")
    for r in imp.head(10).itertuples():
        tag = f" ({r.n_columns} cols)" if r.n_columns > 1 else ""
        print(f"  {r.feature + tag:34s} {r.importance_mean:+.5f} +/- {r.importance_std:.5f}")


if __name__ == "__main__":
    main()
