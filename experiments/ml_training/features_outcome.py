"""
Feature engineering for tabular stroke outcome prediction.

This module provides feature extraction and preprocessing for clinical stroke
outcome models. Unlike the image-based ICH detection pipeline, outcome
prediction uses tabular clinical data (demographics, vitals, neurological
deficits, stroke characteristics).

Feature Groups:
    1. Demographics: age, sex
    2. Clinical: consciousness level, blood pressure
    3. Stroke characteristics: type (Bamford), deficit count/severity
    4. Medical history: atrial fibrillation, medications
    5. Imaging: CT findings
    6. Derived: interactions, ratios, binned categories

Total feature dimension: ~25-35 features after one-hot encoding.

References:
    - PLAN score (Patel et al. 2012): Pre-stroke disability, Level of
      consciousness, Age, Neurological deficit
    - Saposnik et al. (2011): iScore for outcome prediction
    - IST Collaborative Group (1997): International Stroke Trial
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler


def extract_outcome_features(
    df: pd.DataFrame,
    outcome_type: str = "poor",
) -> tuple[pd.DataFrame, list[str]]:
    """Extract features for stroke outcome prediction from IST-like data.

    This is the main entry point for feature extraction. It wraps the detailed
    feature engineering in datasets_outcome.py.

    Args:
        df: DataFrame with IST-style columns.
        outcome_type: Type of outcome to predict ("poor", "death", "dependent").

    Returns:
        Tuple of (feature DataFrame, list of feature names).
    """
    from experiments.ml_training.datasets_outcome import create_ist_features

    return create_ist_features(df)


def standardize_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame | None = None,
    X_test: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, ...]:
    """Standardize numeric features to zero mean and unit variance.

    Fits scaler on training data only to prevent data leakage.

    Args:
        X_train: Training feature DataFrame.
        X_val: Validation feature DataFrame (optional).
        X_test: Test feature DataFrame (optional).

    Returns:
        Tuple of standardized DataFrames in the same order as inputs.
    """
    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    outputs = [X_train_scaled]

    if X_val is not None:
        X_val_scaled = pd.DataFrame(
            scaler.transform(X_val),
            columns=X_val.columns,
            index=X_val.index,
        )
        outputs.append(X_val_scaled)

    if X_test is not None:
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index,
        )
        outputs.append(X_test_scaled)

    return tuple(outputs)


def compute_plan_score(df: pd.DataFrame) -> pd.Series:
    """Compute PLAN score for stroke outcome prediction.

    PLAN score (Patel et al. 2012) is a validated clinical score:
        P = Pre-stroke disability (0-5 points)
        L = Level of consciousness (0-2 points)
        A = Age (0-3 points)
        N = Neurological deficit severity (0-4 points)

    Total: 0-14 points (higher = worse prognosis).

    Args:
        df: IST-style DataFrame with AGE, RCONSC, RDEF* columns.

    Returns:
        Series of PLAN scores.
    """
    plan = pd.Series(0, index=df.index)

    # Age component (0-3 points)
    # <60: 0, 60-70: 1, 70-80: 2, >80: 3
    if "AGE" in df.columns:
        age = df["AGE"]
        plan += (age >= 60).astype(int)
        plan += (age >= 70).astype(int)
        plan += (age >= 80).astype(int)

    # Level of consciousness (0-2 points)
    # Fully alert: 0, Drowsy: 1, Unconscious: 2
    if "RCONSC" in df.columns:
        plan += (df["RCONSC"] == "D").astype(int)  # Drowsy: +1
        plan += (df["RCONSC"] == "U").astype(int) * 2  # Unconscious: +2

    # Neurological deficit severity (0-4 points)
    # Count major deficits: arm weakness, leg weakness, dysphasia
    deficit_cols = ["RDEF2", "RDEF3", "RDEF4"]  # arm, leg, dysphasia
    for col in deficit_cols:
        if col in df.columns:
            plan += (df[col] == "Y").astype(int)
            plan = plan.clip(upper=4)  # Cap deficit component at 4

    # Pre-stroke disability: IST doesn't have explicit Rankin/Barthel scores,
    # but we can approximate from prior aspirin use and age (proxy for frailty)
    # In real IST analysis, this would need additional data sources.
    # For now, assign 0-1 points based on age >80.
    if "AGE" in df.columns:
        plan += (df["AGE"] > 80).astype(int)

    return plan.clip(0, 14)


def compute_iscore(df: pd.DataFrame) -> pd.Series:
    """Compute iScore (simplified) for ischemic stroke outcome.

    iScore (Saposnik et al. 2011) predicts death/disability at discharge
    using: age, stroke severity (NIHSS proxy), stroke subtype, comorbidities.

    IST doesn't have NIHSS, so we approximate with deficit count.

    Args:
        df: IST-style DataFrame.

    Returns:
        Series of approximate iScore values.
    """
    score = pd.Series(0, index=df.index)

    # Age (dominant predictor)
    if "AGE" in df.columns:
        age = df["AGE"]
        score += (age // 10) - 5  # ~0 for age 50, ~3 for age 80

    # Stroke severity (approximate NIHSS from deficit count)
    deficit_cols = [f"RDEF{i}" for i in range(1, 9)]
    existing = [c for c in deficit_cols if c in df.columns]
    if existing:
        deficit_count = df[existing].apply(lambda col: (col == "Y").astype(int)).sum(axis=1)
        score += deficit_count  # Each deficit adds ~1 point

    # Stroke type (TACS worse than LACS)
    if "STYPE" in df.columns:
        score += (df["STYPE"] == "TACS").astype(int) * 2
        score += (df["STYPE"] == "PACS").astype(int) * 1

    # Atrial fibrillation
    if "RATRIAL" in df.columns:
        score += (df["RATRIAL"] == "Y").astype(int)

    return score.clip(0, 20)


def add_clinical_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add PLAN and iScore as additional features.

    Args:
        df: IST-style DataFrame.

    Returns:
        DataFrame with added "plan_score" and "iscore" columns.
    """
    df_aug = df.copy()
    df_aug["plan_score"] = compute_plan_score(df)
    df_aug["iscore"] = compute_iscore(df)
    return df_aug


def select_features(
    X: pd.DataFrame,
    feature_names: list[str] | None = None,
    method: str = "all",
    k: int = 20,
) -> tuple[pd.DataFrame, list[str]]:
    """Feature selection for outcome models.

    Args:
        X: Feature DataFrame.
        feature_names: List of feature names (defaults to X.columns).
        method: Selection method ("all", "top_k", "variance_threshold").
        k: Number of features to select (if method="top_k").

    Returns:
        Tuple of (selected features DataFrame, selected feature names).
    """
    if feature_names is None:
        feature_names = X.columns.tolist()

    if method == "all":
        return X, feature_names

    elif method == "top_k":
        # Variance-based selection: keep top k most variable features
        variances = X.var()
        top_k_names = variances.nlargest(k).index.tolist()
        return X[top_k_names], top_k_names

    elif method == "variance_threshold":
        from sklearn.feature_selection import VarianceThreshold

        selector = VarianceThreshold(threshold=0.01)
        X_selected = selector.fit_transform(X)
        selected_names = [
            name for name, keep in zip(feature_names, selector.get_support(), strict=False) if keep
        ]
        return pd.DataFrame(X_selected, columns=selected_names, index=X.index), selected_names

    raise ValueError(f"Unknown selection method: {method}")


def main():
    """Demo: extract and standardize features from synthetic data."""
    import sys
    from pathlib import Path

    _PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

    from experiments.ml_training.datasets_outcome import (
        create_synthetic_outcome_data,
        split_data,
    )

    print("Generating synthetic outcome data...")
    X, y = create_synthetic_outcome_data(n_samples=1000)

    print(f"\nFeature matrix: {X.shape}")
    print(f"Feature names: {list(X.columns)}")

    # Split data
    splits = split_data(X, y)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    print(f"\nTrain: {len(y_train)} ({y_train.mean():.1%} positive)")
    print(f"Val:   {len(y_val)} ({y_val.mean():.1%} positive)")
    print(f"Test:  {len(y_test)} ({y_test.mean():.1%} positive)")

    # Standardize
    X_train_scaled, X_val_scaled, X_test_scaled = standardize_features(X_train, X_val, X_test)

    print(
        f"\nStandardized train: mean={X_train_scaled.mean().mean():.3f}, "
        f"std={X_train_scaled.std().mean():.3f}"
    )
    print(f"Feature importance (variance): {X_train_scaled.var().nlargest(5)}")


if __name__ == "__main__":
    main()
