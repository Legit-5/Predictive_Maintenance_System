"""
============================================================
src/feature_engineering.py
Predictive Maintenance System — Feature Engineering Module
============================================================

Creates 10+ physics-informed and statistical features from
the AI4I 2020 raw columns, improving model performance and
interpretability.

Feature families:
  - Thermal features  (temperature-based)
  - Mechanical features (torque / speed / wear)
  - Power features
  - Health / degradation scores
  - Polynomial & interaction terms
  - Rolling statistics (if sorted by UDI)
============================================================
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.utils import timer


# ─────────────────────────────────────────────────────────────
# 1.  INDIVIDUAL FEATURE CREATORS
# ─────────────────────────────────────────────────────────────

def add_thermal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Thermal feature engineering.

    - **Temp_Difference**: Process temp − Air temp.
      Large delta suggests heat-buildup risk.
    - **Thermal_Efficiency**: Ratio of air to process temp,
      normalised (higher = worse cooling).
    - **Thermal_Stress**: Absolute temp deviation from 300 K.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Air temperature [K]' and
        'Process temperature [K]'.

    Returns
    -------
    pd.DataFrame
        DataFrame with new thermal columns added in-place.
    """
    air  = df["Air temperature [K]"]
    proc = df["Process temperature [K]"]

    df["Temp_Difference"]  = proc - air
    df["Thermal_Efficiency"] = (air / proc.replace(0, np.nan)).fillna(0)
    df["Thermal_Stress"]   = np.abs(proc - 300.0)           # deviation from 300 K baseline
    logger.debug("Thermal features added.")
    return df


def add_mechanical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mechanical / kinematic feature engineering.

    - **Rotational_Stress_Index**: Torque × RPM / 9549 ≈ mechanical power (kW).
    - **Wear_Index**: Tool wear × Torque.
      High when worn tool works against high torque.
    - **Normalized_Torque**: Torque / RPM.
      Captures load per unit speed.
    - **Mechanical_Load**: RPM² × Torque (inertia proxy).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    rpm    = df["Rotational speed [rpm]"].replace(0, np.nan)
    torque = df["Torque [Nm]"]
    wear   = df["Tool wear [min]"]

    df["Rotational_Stress_Index"] = (torque * rpm / 9549.0).fillna(0)
    df["Wear_Index"]              = wear * torque
    df["Normalized_Torque"]       = (torque / rpm).fillna(0)
    df["Mechanical_Load"]         = (rpm ** 2) * torque / 1e6   # scaled
    logger.debug("Mechanical features added.")
    return df


def add_power_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Power / energy feature engineering.

    - **Power_Usage_Score**: Torque × RPM / 9549 (kW) — same as
      Rotational_Stress_Index but from energy perspective.
    - **Process_Load**: Temp_Difference × Torque.
      Captures thermal + mechanical combined stress.
    - **Operational_Stress_Score**: Composite normalised score
      combining wear, torque and speed.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    rpm    = df["Rotational speed [rpm]"].replace(0, np.nan)
    torque = df["Torque [Nm]"]
    wear   = df["Tool wear [min]"]
    t_diff = df.get("Temp_Difference", pd.Series(0, index=df.index))

    df["Power_Usage_Score"] = (torque * rpm / 9549.0).fillna(0)
    df["Process_Load"]      = t_diff * torque

    # Operational Stress Score: normalise each component to [0,1] then sum
    def _norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng else s * 0.0

    df["Operational_Stress_Score"] = (
        _norm(wear) + _norm(torque) + _norm(rpm.fillna(rpm.median()))
    ) / 3.0
    logger.debug("Power features added.")
    return df


def add_health_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Machine Health Score — composite degradation indicator.

    Combines Operational_Stress_Score, Wear_Index (normalised),
    Thermal_Stress (normalised) and Rotational_Stress_Index
    (normalised) into a single [0, 1] score.

    A score near **1** means high degradation (bad health);
    near **0** means low degradation (good health).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    def _norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        return ((s - s.min()) / rng).fillna(0) if rng else s * 0.0

    stress_score = df.get("Operational_Stress_Score", pd.Series(0, index=df.index))
    wear_idx     = _norm(df.get("Wear_Index", pd.Series(0, index=df.index)))
    therm_stress = _norm(df.get("Thermal_Stress", pd.Series(0, index=df.index)))
    rot_stress   = _norm(df.get("Rotational_Stress_Index", pd.Series(0, index=df.index)))

    df["Machine_Health_Score"] = (
        0.30 * stress_score +
        0.30 * wear_idx     +
        0.20 * therm_stress +
        0.20 * rot_stress
    ).clip(0, 1)
    logger.debug("Machine health score added.")
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise interaction / ratio features.

    - **RPM_Torque_Interaction**: RPM × Torque
    - **Temp_Wear_Interaction**: Temp_Difference × Tool wear
    - **Speed_Wear_Ratio**: RPM / (Tool wear + 1) — wear-adjusted speed
    - **Heat_Mechanical_Index**: Process temp × Torque / 1000

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    rpm    = df["Rotational speed [rpm]"]
    torque = df["Torque [Nm]"]
    wear   = df["Tool wear [min]"]
    proc   = df["Process temperature [K]"]
    t_diff = df.get("Temp_Difference", pd.Series(0, index=df.index))

    df["RPM_Torque_Interaction"]  = rpm * torque / 1e6
    df["Temp_Wear_Interaction"]   = t_diff * wear
    df["Speed_Wear_Ratio"]        = rpm / (wear + 1)
    df["Heat_Mechanical_Index"]   = proc * torque / 1000.0
    logger.debug("Interaction features added.")
    return df


def add_polynomial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Squared terms for high-leverage features.

    - **Tool_Wear_Squared**: wear²
    - **Torque_Squared**: torque²
    - **Temp_Diff_Squared**: Temp_Difference²

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    wear   = df["Tool wear [min]"]
    torque = df["Torque [Nm]"]
    t_diff = df.get("Temp_Difference", pd.Series(0, index=df.index))

    df["Tool_Wear_Squared"] = wear   ** 2
    df["Torque_Squared"]    = torque ** 2
    df["Temp_Diff_Squared"] = t_diff ** 2
    logger.debug("Polynomial features added.")
    return df


def add_rolling_features(
    df: pd.DataFrame,
    window: int = 5,
    uid_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Rolling window statistics (mean, std) for key numerical columns.

    If *uid_col* is present the DataFrame is first sorted by it so
    rolling windows are temporally ordered.

    Features created for each base column:
      ``<col>_rolling_mean_<window>``
      ``<col>_rolling_std_<window>``

    Parameters
    ----------
    df : pd.DataFrame
    window : int
        Rolling window size (number of observations).
    uid_col : str, optional
        Column to sort by before rolling (e.g. 'UDI').

    Returns
    -------
    pd.DataFrame
    """
    base_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    base_cols = [c for c in base_cols if c in df.columns]

    if uid_col and uid_col in df.columns:
        df = df.sort_values(uid_col).reset_index(drop=True)

    for col in base_cols:
        roll = df[col].rolling(window=window, min_periods=1)
        df[f"{col}_roll_mean_{window}"] = roll.mean()
        df[f"{col}_roll_std_{window}"]  = roll.std().fillna(0)

    logger.debug(f"Rolling features (window={window}) added.")
    return df


def add_type_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ordinal-encode the 'Type' column if present.

    AI4I encodes quality as H (High) → L (Low) → M (Medium).
    Map: L=0, M=1, H=2 so the column carries ordinal meaning.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    if "Type" not in df.columns:
        return df

    mapping = {"L": 0, "M": 1, "H": 2}
    df["Type_Ordinal"] = df["Type"].map(mapping).fillna(1).astype(int)
    logger.debug("Type ordinal encoding added.")
    return df


# ─────────────────────────────────────────────────────────────
# 2.  MASTER FEATURE ENGINEERING PIPELINE
# ─────────────────────────────────────────────────────────────

@timer
def run_feature_engineering(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    add_rolling: bool = True,
    rolling_window: int = 5,
) -> pd.DataFrame:
    """
    Apply the complete feature engineering pipeline to *df*.

    Order matters: thermal features are computed first because
    mechanical and health features depend on them.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset (output of ``run_preprocessing``).
    config : dict, optional
        Project configuration (used to retrieve uid_col).
    add_rolling : bool
        Whether to compute rolling window features.
    rolling_window : int
        Window size for rolling features.

    Returns
    -------
    pd.DataFrame
        DataFrame with all engineered features appended.
    """
    uid_col = None
    if config:
        uid_col = config["dataset"].get("uid_column")

    df = df.copy()

    # ── Step 1: Thermal ───────────────────────────────────────
    df = add_thermal_features(df)

    # ── Step 2: Mechanical ────────────────────────────────────
    df = add_mechanical_features(df)

    # ── Step 3: Power & Stress ────────────────────────────────
    df = add_power_features(df)

    # ── Step 4: Health Score ──────────────────────────────────
    df = add_health_score(df)

    # ── Step 5: Interactions ──────────────────────────────────
    df = add_interaction_features(df)

    # ── Step 6: Polynomial ────────────────────────────────────
    df = add_polynomial_features(df)

    # ── Step 7: Type Ordinal ──────────────────────────────────
    df = add_type_encoding(df)

    # ── Step 8: Rolling (optional) ────────────────────────────
    if add_rolling:
        df = add_rolling_features(df, window=rolling_window, uid_col=uid_col)

    n_new = df.shape[1]
    logger.info(
        f"Feature engineering complete ✔  "
        f"Total columns: {n_new}  "
        f"(added {n_new - 8} engineered features)"
    )
    return df


# ─────────────────────────────────────────────────────────────
# 3.  REMAINING USEFUL LIFE (RUL) ESTIMATOR
# ─────────────────────────────────────────────────────────────

def estimate_rul(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Estimate Remaining Useful Life (RUL) in days for each row.

    The AI4I dataset does not contain actual RUL, so we derive
    a proxy using a degradation model:

    Health (%) = 100 × (1 − Machine_Health_Score)
    RUL (days) = Health × max_rul_days / 100

    where ``max_rul_days`` is inferred from max tool wear /
    typical daily wear rate.

    Additionally produces:
      - ``Health_Pct``       : 0–100 health percentage
      - ``RUL_Days``         : estimated remaining days
      - ``Health_Status``    : "Healthy" | "Warning" | "Critical" | "Failure Imminent"
      - ``Maintenance_Priority``: 1 (urgent) – 5 (low)

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Machine_Health_Score'.
    config : dict, optional
        Project configuration (reads rul thresholds).

    Returns
    -------
    pd.DataFrame
    """
    rul_cfg = (config or {}).get("rul", {})
    max_wear       = rul_cfg.get("max_tool_wear", 250)
    crit_thresh    = rul_cfg.get("critical_threshold", 0.25)
    warn_thresh    = rul_cfg.get("warning_threshold", 0.50)
    healthy_thresh = rul_cfg.get("healthy_threshold", 0.75)

    health_score = df["Machine_Health_Score"] if "Machine_Health_Score" in df.columns \
                   else pd.Series(0.5, index=df.index)

    # Health percentage: invert score (0 = perfect, 1 = dead)
    health_pct = ((1.0 - health_score) * 100).clip(0, 100)

    # Approximate daily wear rate: assume 8h/day * 60min/h = 480 min/day
    daily_wear  = 480.0
    max_rul     = max_wear / daily_wear  # in days
    rul_days    = (health_pct / 100.0) * max_rul

    df["Health_Pct"] = health_pct.round(2)
    df["RUL_Days"]   = rul_days.round(2)

    # Status labels
    def _status(h: float) -> str:
        if h >= healthy_thresh * 100:
            return "Healthy"
        elif h >= warn_thresh * 100:
            return "Warning"
        elif h >= crit_thresh * 100:
            return "Critical"
        else:
            return "Failure Imminent"

    df["Health_Status"] = health_pct.apply(_status)

    # Priority: 1 = immediate, 5 = low priority
    def _priority(h: float) -> int:
        if h >= healthy_thresh * 100: return 5
        elif h >= warn_thresh * 100:  return 4
        elif h >= crit_thresh * 100:  return 2
        else:                         return 1

    df["Maintenance_Priority"] = health_pct.apply(_priority)

    logger.info("RUL estimation complete ✔")
    return df
