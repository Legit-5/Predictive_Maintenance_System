"""
============================================================
src/utils.py
Predictive Maintenance System — Core Utility Functions
============================================================

Provides:
  - Configuration loader
  - Logging setup (loguru)
  - Dataset auto-detection
  - File I/O helpers
  - Colour-coded console output
  - Timer decorator
  - Type-annotated helper functions
============================================================
"""

from __future__ import annotations

import os
import glob
import time
import shutil
import functools
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml
import joblib
import pandas as pd
import numpy as np
from loguru import logger


# ─────────────────────────────────────────────────────────────
# 1.  CONFIGURATION
# ─────────────────────────────────────────────────────────────

# Resolve the project root (one level above src/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load YAML configuration from *config_path*.

    Falls back to ``<project_root>/config.yaml`` if no path is given.

    Parameters
    ----------
    config_path : str, optional
        Absolute or relative path to the YAML config file.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as fh:
        config: Dict[str, Any] = yaml.safe_load(fh)

    logger.info(f"Configuration loaded from: {config_path}")
    return config


# ─────────────────────────────────────────────────────────────
# 2.  LOGGING
# ─────────────────────────────────────────────────────────────

def setup_logging(config: Optional[Dict[str, Any]] = None) -> None:
    """
    Configure loguru logger.

    Reads level / log_file / rotation / retention from the
    ``logging`` section of *config*. Adds both a console sink
    and a rotating file sink.

    Parameters
    ----------
    config : dict, optional
        Full project configuration dictionary.
    """
    cfg = (config or {}).get("logging", {})

    level     = cfg.get("level", "INFO")
    log_file  = PROJECT_ROOT / cfg.get("log_file", "reports/system.log")
    rotation  = cfg.get("rotation", "10 MB")
    retention = cfg.get("retention", "30 days")

    # Ensure the log directory exists
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # Remove default handler, then re-add customized sinks
    logger.remove()
    logger.add(
        sink=lambda msg: print(msg, end=""),
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
               "<level>{message}</level>",
        colorize=True,
    )
    logger.add(
        sink=str(log_file),
        level=level,
        rotation=rotation,
        retention=retention,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{line} — {message}",
        encoding="utf-8",
    )
    logger.info("Logging initialised  ✔")


# ─────────────────────────────────────────────────────────────
# 3.  DATASET AUTO-DETECTION
# ─────────────────────────────────────────────────────────────

# Keywords that appear in the AI4I 2020 dataset columns
_AI4I_KEYWORDS: List[str] = [
    "air temperature",
    "process temperature",
    "rotational speed",
    "torque",
    "tool wear",
    "machine failure",
]


def _score_csv(filepath: str) -> int:
    """
    Return a match score for a CSV file against known AI4I columns.

    Parameters
    ----------
    filepath : str
        Path to a CSV file.

    Returns
    -------
    int
        Number of expected column keywords found (0–6).
    """
    try:
        header = pd.read_csv(filepath, nrows=0)
        cols_lower = [c.lower() for c in header.columns]
        return sum(kw in " ".join(cols_lower) for kw in _AI4I_KEYWORDS)
    except Exception:
        return 0


def find_dataset(data_dir: str) -> str:
    """
    Auto-detect the AI4I 2020 dataset CSV inside *data_dir*.

    Searches recursively for ``*.csv`` files, scores each one
    against known column signatures, and returns the best match.

    Parameters
    ----------
    data_dir : str
        Root folder to search (e.g. ``D:/Predictive Maintenance Dataset``).

    Returns
    -------
    str
        Absolute path to the best-matching CSV file.

    Raises
    ------
    FileNotFoundError
        If *data_dir* does not exist or no CSV is found.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    csv_files = list(data_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {data_dir}")

    # Score each file; pick the one with the highest match
    scored = [(f, _score_csv(str(f))) for f in csv_files]
    scored.sort(key=lambda x: x[1], reverse=True)

    best_file, best_score = scored[0]
    logger.info(
        f"Dataset auto-detected: {best_file.name}  "
        f"(score={best_score}/{len(_AI4I_KEYWORDS)})"
    )

    if best_score == 0:
        logger.warning("Low confidence match — verify the dataset manually.")

    return str(best_file)


def load_dataset(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Load the dataset into a pandas DataFrame.

    First checks for a local cached copy; if absent, searches the
    configured ``data_dir``, loads it, and caches a copy locally.

    Parameters
    ----------
    config : dict
        Full project configuration dictionary.

    Returns
    -------
    pd.DataFrame
        Raw dataset.
    """
    ds_cfg     = config["dataset"]
    local_path = PROJECT_ROOT / ds_cfg["local_cache"]

    if local_path.exists():
        logger.info(f"Loading dataset from local cache: {local_path}")
        return pd.read_csv(local_path)

    # Auto-detect in the configured external directory
    raw_path = find_dataset(ds_cfg["data_dir"])
    df       = pd.read_csv(raw_path)

    # Cache locally
    local_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(local_path, index=False)
    logger.info(f"Dataset cached locally at: {local_path}")

    return df


# ─────────────────────────────────────────────────────────────
# 4.  FILE I/O HELPERS
# ─────────────────────────────────────────────────────────────

def save_artifact(obj: Any, filepath: str | Path) -> None:
    """
    Persist a Python object with joblib.

    Parameters
    ----------
    obj : any
        The object to serialise (model, pipeline, list, etc.).
    filepath : str | Path
        Destination path (directories are created automatically).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, filepath)
    logger.info(f"Artifact saved → {filepath}")


def load_artifact(filepath: str | Path) -> Any:
    """
    Load a joblib-serialised artifact.

    Parameters
    ----------
    filepath : str | Path
        Path to the ``.joblib`` file.

    Returns
    -------
    any
        The deserialised object.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Artifact not found: {filepath}")
    obj = joblib.load(filepath)
    logger.info(f"Artifact loaded ← {filepath}")
    return obj


def ensure_dir(path: str | Path) -> Path:
    """
    Create a directory (and parents) if it does not exist.

    Parameters
    ----------
    path : str | Path

    Returns
    -------
    Path
        The resolved directory path.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_dataframe(df: pd.DataFrame, filepath: str | Path, **kwargs) -> None:
    """
    Save a DataFrame to CSV with sensible defaults.

    Parameters
    ----------
    df : pd.DataFrame
    filepath : str | Path
    **kwargs
        Extra keyword arguments forwarded to ``pd.DataFrame.to_csv``.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False, **kwargs)
    logger.info(f"DataFrame saved → {filepath}  ({len(df):,} rows)")


# ─────────────────────────────────────────────────────────────
# 5.  TIMING DECORATOR
# ─────────────────────────────────────────────────────────────

def timer(func: Callable) -> Callable:
    """
    Decorator that logs the wall-clock execution time of *func*.

    Usage
    -----
    ::

        @timer
        def train_model(X, y):
            ...
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"⏱  {func.__qualname__} completed in {elapsed:.3f}s")
        return result
    return wrapper


# ─────────────────────────────────────────────────────────────
# 6.  STATISTICAL HELPERS
# ─────────────────────────────────────────────────────────────

def class_distribution(series: pd.Series) -> pd.DataFrame:
    """
    Return a tidy class-distribution table.

    Parameters
    ----------
    series : pd.Series
        Target / label column.

    Returns
    -------
    pd.DataFrame
        Columns: [Class, Count, Percentage].
    """
    counts = series.value_counts()
    pcts   = series.value_counts(normalize=True) * 100
    return pd.DataFrame({
        "Class":      counts.index,
        "Count":      counts.values,
        "Percentage": pcts.values.round(2),
    })


def detect_outliers_iqr(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Identify outliers in *column* using the IQR rule.

    Parameters
    ----------
    df : pd.DataFrame
    column : str

    Returns
    -------
    pd.Series
        Boolean mask — True where the value is an outlier.
    """
    q1, q3 = df[column].quantile([0.25, 0.75])
    iqr     = q3 - q1
    lower   = q1 - 1.5 * iqr
    upper   = q3 + 1.5 * iqr
    return (df[column] < lower) | (df[column] > upper)


def memory_usage(df: pd.DataFrame) -> str:
    """
    Return a human-readable string of the DataFrame memory footprint.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    str
        e.g. ``"12.34 MB"``
    """
    bytes_used = df.memory_usage(deep=True).sum()
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_used < 1024:
            return f"{bytes_used:.2f} {unit}"
        bytes_used /= 1024
    return f"{bytes_used:.2f} TB"


# ─────────────────────────────────────────────────────────────
# 7.  COLOUR / RISK HELPERS  (used by dashboard)
# ─────────────────────────────────────────────────────────────

def risk_level(probability: float) -> Tuple[str, str]:
    """
    Map a failure probability to a risk label and hex colour.

    Parameters
    ----------
    probability : float
        Predicted failure probability in [0, 1].

    Returns
    -------
    (label, colour) : Tuple[str, str]
        e.g. ``("HIGH RISK", "#FF4B4B")``.
    """
    if probability >= 0.75:
        return "🔴 CRITICAL RISK",  "#FF0000"
    elif probability >= 0.50:
        return "🟠 HIGH RISK",      "#FF6B35"
    elif probability >= 0.25:
        return "🟡 MODERATE RISK",  "#FFD700"
    else:
        return "🟢 LOW RISK",       "#00CC44"


def health_label(health_pct: float) -> Tuple[str, str]:
    """
    Map a health percentage to a label and hex colour.

    Parameters
    ----------
    health_pct : float
        Health score in [0, 100].

    Returns
    -------
    (label, colour) : Tuple[str, str]
    """
    if health_pct >= 75:
        return "✅ Healthy",         "#00CC44"
    elif health_pct >= 50:
        return "⚠️ Warning",         "#FFD700"
    elif health_pct >= 25:
        return "🔶 Critical",        "#FF6B35"
    else:
        return "🚨 Failure Imminent","#FF0000"


def maintenance_recommendation(probability: float, rul_days: float) -> str:
    """
    Generate a plain-text maintenance recommendation.

    Parameters
    ----------
    probability : float
        Failure probability in [0, 1].
    rul_days : float
        Estimated remaining useful life in days.

    Returns
    -------
    str
        Actionable recommendation string.
    """
    if probability >= 0.75 or rul_days <= 1:
        return "🚨 IMMEDIATE SHUTDOWN — Critical failure risk. Stop machine now and perform emergency maintenance."
    elif probability >= 0.50 or rul_days <= 7:
        return "🔴 URGENT — Schedule maintenance within 24–48 hours. Reduce load immediately."
    elif probability >= 0.25 or rul_days <= 14:
        return "⚠️ WARNING — Plan maintenance within 7 days. Monitor closely and inspect key components."
    elif probability >= 0.10 or rul_days <= 30:
        return "🟡 ADVISORY — Routine inspection recommended within 30 days. Continue normal operation."
    else:
        return "✅ HEALTHY — Machine operating normally. Continue operation. Next scheduled check as planned."


# ─────────────────────────────────────────────────────────────
# 8.  SAFE EXECUTION WRAPPER
# ─────────────────────────────────────────────────────────────

def safe_run(func: Callable, *args, default=None, **kwargs) -> Any:
    """
    Execute *func* and catch any exception, returning *default*.

    Logs the traceback at DEBUG level so it is always visible
    in the log file.

    Parameters
    ----------
    func : Callable
    *args, **kwargs
        Forwarded to *func*.
    default : any
        Value returned on failure.

    Returns
    -------
    any
        ``func(*args, **kwargs)`` or *default* on exception.
    """
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        logger.debug(traceback.format_exc())
        logger.warning(f"safe_run caught: {exc}")
        return default


# ─────────────────────────────────────────────────────────────
# 9.  QUICK SELF-TEST
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_config()
    setup_logging(cfg)
    logger.info("utils.py self-test passed ✔")
