"""
Dataset loader for stroke outcome prediction using IST (International Stroke Trial) data.

The IST dataset (International Stroke Trial Collaborative Group, 1997) contains
19,435 acute ischemic stroke patients with 6-month outcomes. This is one of the
largest stroke trials and is widely used for outcome prediction model development.

References:
    - IST Collaborative Group (1997): The International Stroke Trial (IST):
      a randomised trial of aspirin, subcutaneous heparin, both, or neither
      among 19435 patients with acute ischaemic stroke. Lancet 349:1569-1581.
    - Edinburgh DataShare: https://datashare.ed.ac.uk/handle/10283/128

IST Outcome Labels:
    - OCCODE: Primary outcome classification (1=dead, 2=dependent, 3=not recovered,
              4=recovered, 5/6/9=missing)
    - FDEAD: Death at 6 months (Y/N)
    - FDENNIS: Dependent at 6 months (Dennis scale)
    - FRECOVER: Recovered at 6 months

Key Predictors:
    - Demographics: AGE, SEX
    - Clinical: RCONSC (consciousness: F=fully alert, D=drowsy, U=unconscious)
    - Vitals: RSBP (systolic BP)
    - Stroke type: STYPE (TACS/PACS/LACS/POCS - Bamford classification)
    - Deficits: RDEF1-8 (neurological deficit flags: face, arm, leg, dysphasia,
                hemianopia, visuospatial, brainstem, other)
    - History: RATRIAL (atrial fibrillation), RASP3 (prior aspirin)
    - Imaging: RVISINF (visible infarct on CT)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# IST data can be downloaded from Edinburgh DataShare
IST_DATASHARE_URL = "https://datashare.ed.ac.uk/handle/10283/128"

# Bamford stroke classification (STYPE)
STROKE_TYPES = ["TACS", "PACS", "LACS", "POCS"]

# Consciousness levels (RCONSC)
CONSCIOUSNESS_LEVELS = ["F", "D", "U"]  # Fully alert, Drowsy, Unconscious


def load_ist_data(data_dir: str | Path) -> pd.DataFrame:
    """Load IST dataset from CSV file.

    The IST CSV should contain columns for patient demographics, clinical
    variables, stroke characteristics, and 6-month outcomes.

    Args:
        data_dir: Path to directory containing 'ist_corrected.csv' or similar.

    Returns:
        DataFrame with IST data.
    """
    data_dir = Path(data_dir)

    # Try common IST filenames
    for filename in [
        "IST_corrected.csv",
        "ist_corrected.csv",
        "ist.csv",
        "IST.csv",
    ]:
        csv_path = data_dir / filename
        if csv_path.exists():
            # IST CSV uses latin-1 encoding (non-ASCII chars in hospital names)
            df = pd.read_csv(csv_path, encoding="latin-1")
            print(f"Loaded IST data from {csv_path}: {len(df)} patients")
            return df

    raise FileNotFoundError(
        f"IST dataset not found in {data_dir}. " f"Please download from {IST_DATASHARE_URL}"
    )


def map_ist_outcome(df: pd.DataFrame, outcome_type: str = "poor") -> pd.Series:
    """Map IST outcome codes to binary labels.

    Args:
        df: IST DataFrame with OCCODE column.
        outcome_type: Type of outcome to predict:
            - "poor": Dead or dependent (OCCODE 1-2) vs good (3-4)
            - "death": Death at 6 months (FDEAD = "Y")
            - "dependent": Death or dependence (OCCODE 1-2)

    Returns:
        Binary outcome series (1 = poor outcome, 0 = good outcome).
    """
    if outcome_type == "poor" or outcome_type == "dependent":
        # Poor outcome: dead (1) or dependent (2)
        # Good outcome: not recovered (3) or recovered (4)
        # Missing: 5, 6, 9
        outcomes = pd.Series(np.nan, index=df.index)
        if "OCCODE" in df.columns:
            outcomes = df["OCCODE"].map({1: 1, 2: 1, 3: 0, 4: 0})
        return outcomes

    elif outcome_type == "death":
        # Death at 6 months
        if "FDEAD" in df.columns:
            return (df["FDEAD"] == "Y").astype(float)
        elif "OCCODE" in df.columns:
            # Fallback: OCCODE 1 = dead
            return (df["OCCODE"] == 1).astype(float)

    raise ValueError(f"Unknown outcome_type: {outcome_type}")


def create_ist_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Extract and engineer features from IST data.

    Features include:
    - Demographics: age, sex
    - Clinical: consciousness level (one-hot), systolic BP
    - Stroke characteristics: stroke type (one-hot), deficit count, deficit severity
    - Medical history: atrial fibrillation, prior aspirin use
    - Imaging: visible infarct on CT
    - Derived: age × deficit interaction, BP category

    Args:
        df: IST DataFrame.

    Returns:
        Tuple of (feature DataFrame, list of feature names).
    """
    features = pd.DataFrame(index=df.index)
    feature_names = []

    # Age
    if "AGE" in df.columns:
        features["age"] = df["AGE"].fillna(df["AGE"].median())
        feature_names.append("age")

    # Sex (M=1, F=0)
    if "SEX" in df.columns:
        features["sex_male"] = (df["SEX"] == "M").astype(int)
        feature_names.append("sex_male")

    # Systolic blood pressure
    if "RSBP" in df.columns:
        features["sbp"] = df["RSBP"].fillna(df["RSBP"].median())
        feature_names.append("sbp")

        # BP category (high BP associated with worse outcome)
        features["sbp_high"] = (features["sbp"] > 160).astype(int)
        feature_names.append("sbp_high")

    # Consciousness level (one-hot: F=fully alert, D=drowsy, U=unconscious)
    if "RCONSC" in df.columns:
        for level in CONSCIOUSNESS_LEVELS:
            col = f"conscious_{level.lower()}"
            features[col] = (df["RCONSC"] == level).astype(int)
            feature_names.append(col)

    # Stroke type (Bamford classification: TACS, PACS, LACS, POCS)
    if "STYPE" in df.columns:
        for stype in STROKE_TYPES:
            col = f"stype_{stype.lower()}"
            features[col] = (df["STYPE"] == stype).astype(int)
            feature_names.append(col)

    # Neurological deficits (RDEF1-8: face, arm, leg, dysphasia, hemianopia,
    # visuospatial, brainstem, other)
    deficit_cols = [f"RDEF{i}" for i in range(1, 9)]
    existing_deficits = [c for c in deficit_cols if c in df.columns]

    if existing_deficits:
        # Deficit count
        deficit_binary = df[existing_deficits].apply(lambda col: (col == "Y").astype(int))
        features["deficit_count"] = deficit_binary.sum(axis=1)
        feature_names.append("deficit_count")

        # Severity score (weighted: motor deficits count double)
        severity = deficit_binary.copy()
        # RDEF1=face, RDEF2=arm, RDEF3=leg (motor deficits)
        for motor_col in ["RDEF1", "RDEF2", "RDEF3"]:
            if motor_col in deficit_binary.columns:
                severity[motor_col] *= 2

        features["deficit_severity"] = severity.sum(axis=1)
        feature_names.append("deficit_severity")

    # Atrial fibrillation
    if "RATRIAL" in df.columns:
        features["atrial_fib"] = (df["RATRIAL"] == "Y").astype(int)
        feature_names.append("atrial_fib")

    # Prior aspirin use
    if "RASP3" in df.columns:
        features["prior_aspirin"] = (df["RASP3"] == "Y").astype(int)
        feature_names.append("prior_aspirin")

    # Visible infarct on CT
    if "RVISINF" in df.columns:
        features["visible_infarct"] = (df["RVISINF"] == "Y").astype(int)
        feature_names.append("visible_infarct")

    # Derived interaction: age × deficit severity
    if "age" in features.columns and "deficit_severity" in features.columns:
        features["age_deficit_interaction"] = features["age"] * features["deficit_severity"]
        feature_names.append("age_deficit_interaction")

    # Fill any remaining NaN with 0 (missing indicator)
    features = features.fillna(0)

    return features, feature_names


def create_synthetic_outcome_data(
    n_samples: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate synthetic stroke outcome data matching IST distributions.

    Useful for testing the pipeline without requiring real data.

    Args:
        n_samples: Number of synthetic patients.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (features DataFrame, binary outcome series).
    """
    rng = np.random.default_rng(seed)

    # Generate synthetic IST-like data
    data = {
        "AGE": rng.normal(70, 12, n_samples).clip(18, 100).astype(int),
        "SEX": rng.choice(["M", "F"], n_samples, p=[0.48, 0.52]),
        "RSBP": rng.normal(155, 25, n_samples).clip(80, 250).astype(int),
        "RCONSC": rng.choice(CONSCIOUSNESS_LEVELS, n_samples, p=[0.75, 0.18, 0.07]),
        "STYPE": rng.choice(STROKE_TYPES, n_samples, p=[0.15, 0.35, 0.25, 0.25]),
        "RATRIAL": rng.choice(["Y", "N"], n_samples, p=[0.20, 0.80]),
        "RASP3": rng.choice(["Y", "N"], n_samples, p=[0.30, 0.70]),
        "RVISINF": rng.choice(["Y", "N"], n_samples, p=[0.55, 0.45]),
    }

    # Neurological deficits (face, arm, leg, dysphasia, hemianopia, visuospatial, brainstem, other)
    for i in range(1, 9):
        data[f"RDEF{i}"] = rng.choice(["Y", "N", "C"], n_samples, p=[0.40, 0.55, 0.05])

    df = pd.DataFrame(data)

    # Generate synthetic outcome based on clinical logic
    # Poor outcome risk factors: age, unconscious, TACS, high deficit count
    X, _ = create_ist_features(df)

    # Simple logistic model for synthetic outcomes
    risk_score = (
        0.02 * X["age"]
        + 0.5 * X.get("conscious_u", 0)
        + 0.3 * X.get("conscious_d", 0)
        + 0.4 * X.get("stype_tacs", 0)
        + 0.1 * X.get("deficit_severity", 0)
        + 0.2 * X.get("atrial_fib", 0)
        - 0.5
    )

    prob_poor = 1 / (1 + np.exp(-risk_score))
    y = (rng.random(n_samples) < prob_poor).astype(int)

    print(f"Generated {n_samples} synthetic patients")
    print(f"  Poor outcome rate: {y.mean():.1%}")
    print(f"  Age: {X['age'].mean():.1f} ± {X['age'].std():.1f}")

    return X, pd.Series(y, name="poor_outcome")


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> dict:
    """Patient-level stratified train/val/test split.

    Args:
        X: Feature DataFrame.
        y: Binary outcome series.
        test_size: Fraction for test set.
        val_size: Fraction for validation set.
        seed: Random seed.

    Returns:
        Dict with "train", "val", "test" keys mapping to (X, y) tuples.
    """
    from sklearn.model_selection import train_test_split

    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # Second split: train vs val
    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction, stratify=y_temp, random_state=seed
    )

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def main():
    """Demo: load IST data or generate synthetic data."""
    import argparse

    parser = argparse.ArgumentParser(description="IST outcome dataset loader")
    parser.add_argument("--data-dir", type=str, default="data/ist")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if args.synthetic:
        X, y = create_synthetic_outcome_data(n_samples=2000)
        print(f"\nFeature matrix shape: {X.shape}")
        print(f"Outcome distribution: {y.value_counts()}")
    else:
        df = load_ist_data(args.data_dir)
        y = map_ist_outcome(df, outcome_type="poor")
        X, feature_names = create_ist_features(df)
        print(f"\nFeature matrix shape: {X.shape}")
        print(f"Feature names: {feature_names}")
        print(f"Outcome distribution: {y.value_counts()}")

    splits = split_data(X, y)
    print(f"\nTrain: {len(splits['train'][1])} patients")
    print(f"Val:   {len(splits['val'][1])} patients")
    print(f"Test:  {len(splits['test'][1])} patients")


if __name__ == "__main__":
    main()
