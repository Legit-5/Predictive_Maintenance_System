"""
============================================================
src/preprocessing.py
Predictive Maintenance System — Data Preprocessing Pipeline
============================================================

Responsibilities:
  - Load raw dataset
  - Validate schema
  - Clean: missing values, duplicates, outlier capping
  - Encode categorical variables
  - Scale numerical features
  - Handle class imbalance (SMOTE / oversampling)
  - Train / test split
  - Build a reusable sklearn Pipeline + ColumnTransformer
============================================================
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline

from src.utils import load_config, save_artifact, timer, PROJECT_ROOT  # FIX Bug 4: import PROJECT_ROOT for absolute save paths

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# 1.  SCHEMA VALIDATOR
# ─────────────────────────────────────────────────────────────

_REQUIRED_COLUMNS: List[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
]


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check that required columns are present; coerce types.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    pd.DataFrame
        Schema-validated DataFrame.

    Raises
    ------
    ValueError
        If any required column is missing.
    """
    missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Coerce numeric columns
    num_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    logger.info("Schema validation passed ✔")
    return df


# ─────────────────────────────────────────────────────────────
# 2.  DATA CLEANING
# ─────────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop exact duplicate rows.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame without duplicates.
    """
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    logger.info(f"Duplicates removed: {removed}  (remaining: {len(df):,})")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values.

    - Numerical  → median imputation
    - Categorical → most-frequent imputation
    - Target      → rows dropped

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    target = "Machine failure"
    # Drop rows where target is missing
    before = len(df)
    df = df.dropna(subset=[target])
    if len(df) < before:
        logger.warning(f"Dropped {before - len(df)} rows with missing target.")

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    # Numerical: median
    for col in num_cols:
        n_miss = df[col].isna().sum()
        if n_miss:
            # FIX Bug 3: Avoid chained assignment (df[col].fillna(..., inplace=True)).
            # In pandas 2.x this raises ChainedAssignmentError. Use explicit re-assignment.
            df[col] = df[col].fillna(df[col].median())
            logger.debug(f"  Imputed {n_miss} NaNs in '{col}' (median)")

    # Categorical: mode
    for col in cat_cols:
        n_miss = df[col].isna().sum()
        if n_miss:
            # FIX Bug 3: Same chained-assignment fix for categorical columns.
            df[col] = df[col].fillna(df[col].mode()[0])
            logger.debug(f"  Imputed {n_miss} NaNs in '{col}' (mode)")

    logger.info("Missing-value handling complete ✔")
    return df


def cap_outliers(df: pd.DataFrame, columns: List[str], factor: float = 3.0) -> pd.DataFrame:
    """
    Cap extreme outliers using the IQR fence (Winsorisation).

    Values below ``Q1 - factor*IQR`` are replaced with the lower fence;
    values above ``Q3 + factor*IQR`` are replaced with the upper fence.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str]
        Numerical columns to cap.
    factor : float
        IQR multiplier (default 3.0 is lenient — only caps extremes).

    Returns
    -------
    pd.DataFrame
    """
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr     = q3 - q1
        lower   = q1 - factor * iqr
        upper   = q3 + factor * iqr
        clipped = df[col].clip(lower, upper)
        n_capped = (df[col] != clipped).sum()
        if n_capped:
            logger.debug(f"  Capped {n_capped} outliers in '{col}'")
        df[col] = clipped
    logger.info("Outlier capping complete ✔")
    return df


def clean_dataset(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """
    Full cleaning pipeline.

    1. Validate schema
    2. Remove duplicates
    3. Handle missing values
    4. Drop unnecessary columns
    5. Cap outliers

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.
    config : dict
        Full project configuration.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset.
    """
    df = validate_schema(df)
    df = remove_duplicates(df)
    df = handle_missing_values(df)

    # Drop identifier / sub-failure columns
    drop_cols = [
        c for c in config["dataset"]["drop_columns"] if c in df.columns
    ]
    df = df.drop(columns=drop_cols, errors="ignore")
    logger.info(f"Dropped columns: {drop_cols}")

    # Cap outliers in numerical columns
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    target   = config["dataset"]["target_column"]
    num_cols = [c for c in num_cols if c != target]
    df = cap_outliers(df, num_cols)

    logger.info(f"Clean dataset shape: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────
# 3.  SCALER FACTORY
# ─────────────────────────────────────────────────────────────

_SCALERS: Dict[str, Any] = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler":   MinMaxScaler,
    "RobustScaler":   RobustScaler,
}


def get_scaler(name: str):
    """
    Instantiate a scaler by name.

    Parameters
    ----------
    name : str
        One of ``StandardScaler``, ``MinMaxScaler``, ``RobustScaler``.

    Returns
    -------
    sklearn transformer
    """
    if name not in _SCALERS:
        logger.warning(f"Unknown scaler '{name}'. Defaulting to StandardScaler.")
        name = "StandardScaler"
    return _SCALERS[name]()


# ─────────────────────────────────────────────────────────────
# 4.  PREPROCESSOR PIPELINE (reusable sklearn ColumnTransformer)
# ─────────────────────────────────────────────────────────────

def build_preprocessor(
    numerical_features: List[str],
    categorical_features: List[str],
    scaler_name: str = "StandardScaler",
) -> ColumnTransformer:
    """
    Build a reusable ``ColumnTransformer`` that:
      - Imputes + scales numerical features
      - Imputes + one-hot-encodes categorical features

    Parameters
    ----------
    numerical_features : list[str]
    categorical_features : list[str]
    scaler_name : str

    Returns
    -------
    sklearn.compose.ColumnTransformer
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  get_scaler(scaler_name)),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = [("num", num_pipeline, numerical_features)]
    if categorical_features:
        transformers.append(("cat", cat_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    logger.info(
        f"Preprocessor built — {len(numerical_features)} numerical, "
        f"{len(categorical_features)} categorical features"
    )
    return preprocessor


# ─────────────────────────────────────────────────────────────
# 5.  TRAIN / TEST SPLIT + IMBALANCE HANDLING
# ─────────────────────────────────────────────────────────────

def split_data(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split.

    Parameters
    ----------
    df : pd.DataFrame
    target : str
        Name of the target column.
    test_size : float
    random_state : int
    stratify : bool
        Preserve class distribution in both splits.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=strat,
    )
    logger.info(
        f"Split → train={len(X_train):,}  test={len(X_test):,}  "
        f"failure_rate_train={y_train.mean():.2%}"
    )
    return X_train, X_test, y_train, y_test


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str = "SMOTE",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Oversample the minority class to address class imbalance.

    Parameters
    ----------
    X_train : array-like
    y_train : array-like
    strategy : str
        ``"SMOTE"`` or ``"RandomOverSampler"``.
    random_state : int

    Returns
    -------
    X_resampled, y_resampled : Tuple[np.ndarray, np.ndarray]
    """
    before = np.bincount(y_train.astype(int))

    if strategy == "SMOTE":
        sampler = SMOTE(random_state=random_state)
    else:
        sampler = RandomOverSampler(random_state=random_state)

    X_res, y_res = sampler.fit_resample(X_train, y_train)
    after = np.bincount(y_res.astype(int))

    logger.info(
        f"Imbalance handling ({strategy}): "
        f"before={before.tolist()}  after={after.tolist()}"
    )
    return X_res, y_res


# ─────────────────────────────────────────────────────────────
# 6.  FULL PREPROCESSING RUNNER
# ─────────────────────────────────────────────────────────────

@timer
def run_preprocessing(
    df: pd.DataFrame,
    config: Dict[str, Any],
    save_pipeline: bool = True,
) -> Dict[str, Any]:
    """
    End-to-end preprocessing.

    Steps:
      1. Clean dataset
      2. Encode 'Type' column with LabelEncoder (for reference)
      3. Split into train / test
      4. Build & fit ColumnTransformer preprocessor
      5. Apply SMOTE on training set
      6. Optionally persist artifacts

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.
    config : dict
        Full project configuration.
    save_pipeline : bool
        Whether to persist the fitted preprocessor to disk.

    Returns
    -------
    dict with keys:
        X_train_proc, X_test_proc, y_train, y_test,
        feature_names, preprocessor, label_encoder, df_clean
    """
    pp_cfg = config["preprocessing"]
    ds_cfg = config["dataset"]

    # ── Clean ────────────────────────────────────────────────
    df_clean = clean_dataset(df.copy(), config)

    # ── Label-encode 'Type' so LabelEncoder is available ─────
    le = LabelEncoder()
    if "Type" in df_clean.columns:
        df_clean["Type_encoded"] = le.fit_transform(df_clean["Type"])
    else:
        le = None

    # ── Identify feature groups ───────────────────────────────
    target   = ds_cfg["target_column"]
    num_cols = df_clean.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df_clean.select_dtypes(include="object").columns.tolist()
    num_cols = [c for c in num_cols if c != target]

    # ── Train / Test split ────────────────────────────────────
    X_train, X_test, y_train, y_test = split_data(
        df_clean,
        target=target,
        test_size=pp_cfg["test_size"],
        random_state=pp_cfg["random_state"],
        stratify=pp_cfg["stratify"],
    )

    # ── Fit preprocessor on TRAINING data only ────────────────
    preprocessor = build_preprocessor(num_cols, cat_cols, pp_cfg["scaler"])
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc  = preprocessor.transform(X_test)

    # ── Reconstruct feature names after one-hot encoding ─────
    feature_names = num_cols.copy()
    if cat_cols:
        ohe_enc    = preprocessor.named_transformers_["cat"]["onehot"]
        ohe_names  = ohe_enc.get_feature_names_out(cat_cols).tolist()
        feature_names += ohe_names

    # ── SMOTE on training set ─────────────────────────────────
    if pp_cfg["handle_imbalance"]:
        X_train_proc, y_train_bal = apply_smote(
            X_train_proc, y_train.values,
            strategy=pp_cfg["imbalance_strategy"],
            random_state=pp_cfg["random_state"],
        )
    else:
        y_train_bal = y_train.values

    y_test_arr = y_test.values

    logger.info(
        f"Preprocessing complete ✔  "
        f"X_train={X_train_proc.shape}  X_test={X_test_proc.shape}"
    )

    # ── Persist artifacts ─────────────────────────────────────
    if save_pipeline:
        mp = config["model_paths"]
        # FIX Bug 4: Use PROJECT_ROOT / path to get absolute paths that work
        # regardless of the current working directory (CWD) when Streamlit runs.
        save_artifact(preprocessor,   PROJECT_ROOT / mp["preprocessor"])
        save_artifact(feature_names,  PROJECT_ROOT / mp["feature_names"])
        if le:
            save_artifact(le, PROJECT_ROOT / mp["label_encoder"])

    return {
        "X_train_proc":  X_train_proc,
        "X_test_proc":   X_test_proc,
        "y_train":       y_train_bal,
        "y_test":        y_test_arr,
        "feature_names": feature_names,
        "preprocessor":  preprocessor,
        "label_encoder": le,
        "df_clean":      df_clean,
        "X_train_raw":   X_train,
        "X_test_raw":    X_test,
    }
