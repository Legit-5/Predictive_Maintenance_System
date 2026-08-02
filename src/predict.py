"""
============================================================
src/predict.py
Predictive Maintenance System — Inference Module
============================================================

Provides:
  - Single-row prediction from user input dict
  - Batch prediction on a DataFrame
  - Maintenance recommendation generation
  - Prediction history management
============================================================
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from src.utils import (
    load_artifact, load_config, risk_level,
    health_label, maintenance_recommendation, PROJECT_ROOT,
)
from src.feature_engineering import run_feature_engineering, estimate_rul


# ─────────────────────────────────────────────────────────────
# 1.  ARTIFACT LOADER (cached across calls)
# ─────────────────────────────────────────────────────────────

_cache: Dict[str, Any] = {}


def load_inference_artifacts(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load model, preprocessor, and feature names from disk.

    Results are cached in-process so repeat calls are O(1).

    Parameters
    ----------
    config : dict
        Full project configuration.

    Returns
    -------
    dict with keys: model, preprocessor, feature_names, label_encoder
    """
    global _cache
    if _cache:
        return _cache

    mp = config["model_paths"]
    _cache = {
        "model":         load_artifact(PROJECT_ROOT / mp["best_model"]),
        "preprocessor":  load_artifact(PROJECT_ROOT / mp["preprocessor"]),
        "feature_names": load_artifact(PROJECT_ROOT / mp["feature_names"]),
        "label_encoder": None,
    }
    try:
        _cache["label_encoder"] = load_artifact(
            PROJECT_ROOT / mp["label_encoder"]
        )
    except FileNotFoundError:
        pass

    logger.info("Inference artifacts loaded ✔")
    return _cache


# ─────────────────────────────────────────────────────────────
# 2.  INPUT BUILDER
# ─────────────────────────────────────────────────────────────

def build_input_df(input_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert a flat dict of raw sensor readings to a DataFrame row.

    Expected keys (matching AI4I column names):
      - Type, Air temperature [K], Process temperature [K],
        Rotational speed [rpm], Torque [Nm], Tool wear [min]

    Parameters
    ----------
    input_data : dict
        Raw sensor values from the user.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame ready for feature engineering.
    """
    # Normalise key casing / whitespace
    normalised = {k.strip(): v for k, v in input_data.items()}

    # Build minimal row matching raw dataset structure
    row = {
        "Type":                       normalised.get("Type", "M"),
        "Air temperature [K]":        float(normalised.get("Air temperature [K]",      300.0)),
        "Process temperature [K]":    float(normalised.get("Process temperature [K]",  310.0)),
        "Rotational speed [rpm]":     float(normalised.get("Rotational speed [rpm]",  1500.0)),
        "Torque [Nm]":                float(normalised.get("Torque [Nm]",               40.0)),
        "Tool wear [min]":            float(normalised.get("Tool wear [min]",            0.0)),
    }
    return pd.DataFrame([row])


# ─────────────────────────────────────────────────────────────
# 3.  SINGLE-ROW PREDICTION
# ─────────────────────────────────────────────────────────────

def predict_single(
    input_data: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Predict failure probability and generate recommendations
    for a single machine reading.

    Parameters
    ----------
    input_data : dict
        Raw sensor input (see ``build_input_df`` for expected keys).
    config : dict, optional
        Project configuration (auto-loaded if None).

    Returns
    -------
    dict with keys:
        prediction, probability, confidence, risk_label,
        risk_colour, health_pct, health_label, rul_days,
        recommendation, timestamp, input_data
    """
    if config is None:
        config = load_config()

    artifacts = load_inference_artifacts(config)
    model      = artifacts["model"]
    preproc    = artifacts["preprocessor"]

    # ── Build + engineer features ──────────────────────────────
    df_raw = build_input_df(input_data)
    df_eng = run_feature_engineering(df_raw, config, add_rolling=False)
    df_rul = estimate_rul(df_eng, config)

    # ── Align columns to what the preprocessor expects ─────────
    expected_num = [
        c for c in preproc.transformers[0][2]
        if c in df_rul.columns
    ]
    try:
        expected_cat = [
            c for c in preproc.transformers[1][2]
            if c in df_rul.columns
        ]
    except IndexError:
        expected_cat = []

    all_expected = expected_num + expected_cat
    df_input = df_rul[all_expected].copy()

    # Fill any missing columns with 0
    for col in all_expected:
        if col not in df_input.columns:
            df_input[col] = 0

    X_proc = preproc.transform(df_input)

    # ── Inference ─────────────────────────────────────────────
    prediction   = int(model.predict(X_proc)[0])
    proba_arr    = model.predict_proba(X_proc)[0]
    probability  = float(proba_arr[1])
    confidence   = float(max(proba_arr))

    # ── Decode outputs ────────────────────────────────────────
    r_label, r_colour   = risk_level(probability)
    health_pct          = float(df_rul["Health_Pct"].iloc[0])
    rul_days            = float(df_rul["RUL_Days"].iloc[0])
    h_label, h_colour   = health_label(health_pct)
    recommendation      = maintenance_recommendation(probability, rul_days)

    result = {
        "prediction":     prediction,
        "probability":    round(probability, 4),
        "confidence":     round(confidence,  4),
        "risk_label":     r_label,
        "risk_colour":    r_colour,
        "health_pct":     round(health_pct, 2),
        "health_label":   h_label,
        "health_colour":  h_colour,
        "rul_days":       round(rul_days, 2),
        "recommendation": recommendation,
        "timestamp":      datetime.now().isoformat(),
        "input_data":     input_data,
    }

    logger.info(
        f"Prediction: {'FAILURE' if prediction else 'NORMAL'}  "
        f"P={probability:.3f}  Health={health_pct:.1f}%  "
        f"RUL={rul_days:.1f}d"
    )
    return result


# ─────────────────────────────────────────────────────────────
# 4.  BATCH PREDICTION
# ─────────────────────────────────────────────────────────────

def predict_batch(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Run inference on every row of *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset (columns matching AI4I schema).
    config : dict, optional
        Project configuration.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with appended prediction columns.
    """
    if config is None:
        config = load_config()

    artifacts = load_inference_artifacts(config)
    model     = artifacts["model"]
    preproc   = artifacts["preprocessor"]

    df_eng = run_feature_engineering(df.copy(), config, add_rolling=False)
    df_rul = estimate_rul(df_eng, config)

    # Align columns
    expected_num = preproc.transformers[0][2]
    try:
        expected_cat = preproc.transformers[1][2]
    except IndexError:
        expected_cat = []
    all_expected = list(expected_num) + list(expected_cat)

    df_input = df_rul.reindex(columns=all_expected, fill_value=0)
    X_proc   = preproc.transform(df_input)

    df_rul["Predicted_Failure"]     = model.predict(X_proc).astype(int)
    df_rul["Failure_Probability"]   = model.predict_proba(X_proc)[:, 1].round(4)
    df_rul["Risk_Level"]            = df_rul["Failure_Probability"].apply(
        lambda p: risk_level(p)[0]
    )
    df_rul["Recommendation"]        = df_rul.apply(
        lambda r: maintenance_recommendation(
            r["Failure_Probability"], r["RUL_Days"]
        ), axis=1
    )
    df_rul["Prediction_Timestamp"]  = datetime.now().isoformat()

    logger.info(
        f"Batch prediction complete: {len(df_rul):,} rows  "
        f"failures={df_rul['Predicted_Failure'].sum()}"
    )
    return df_rul


# ─────────────────────────────────────────────────────────────
# 5.  PREDICTION HISTORY  (JSON-based)
# ─────────────────────────────────────────────────────────────

_HISTORY_PATH: Path = PROJECT_ROOT / "reports" / "prediction_history.json"


def save_prediction(result: Dict[str, Any]) -> None:
    """
    Append a single prediction result to the JSON history file.

    Parameters
    ----------
    result : dict
        Output of ``predict_single``.
    """
    _HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    if _HISTORY_PATH.exists():
        with open(_HISTORY_PATH, "r", encoding="utf-8") as fh:
            history = json.load(fh)

    # Drop the heavy 'model' object if accidentally included
    safe_result = {k: v for k, v in result.items() if k != "model"}
    history.append(safe_result)

    with open(_HISTORY_PATH, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2, default=str)


def load_prediction_history() -> List[Dict[str, Any]]:
    """
    Load all stored prediction results.

    Returns
    -------
    list[dict]
        Empty list if no history exists yet.
    """
    if not _HISTORY_PATH.exists():
        return []
    with open(_HISTORY_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def clear_prediction_history() -> None:
    """Delete the prediction history file."""
    if _HISTORY_PATH.exists():
        _HISTORY_PATH.unlink()
        logger.info("Prediction history cleared.")
