"""
============================================================
src/train.py
Predictive Maintenance System — Model Training Module
============================================================

Trains 10 classification models, evaluates them, auto-selects
the best one, and persists it for inference.

Models
------
  LogisticRegression, DecisionTree, RandomForest,
  GradientBoosting, XGBoost, LightGBM, CatBoost,
  SVM, KNN, ExtraTrees

Metrics
-------
  Accuracy, Precision, Recall, F1, ROC-AUC,
  Cross-Val Score, Training Time, Prediction Time
============================================================
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

# ── scikit-learn ─────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.base import clone  # FIX Bug 11: needed to avoid CV data leakage
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
)

# ── Gradient-boosting frameworks ─────────────────────────────
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from src.utils import save_artifact, timer, PROJECT_ROOT  # FIX Bug 5: import PROJECT_ROOT

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# 1.  MODEL REGISTRY
# ─────────────────────────────────────────────────────────────

def get_model_registry(
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    """
    Return a dict of {name: unfitted_estimator}.

    All models are configured with sensible production defaults
    and share the same *random_state* for reproducibility.

    Parameters
    ----------
    random_state : int
    n_jobs : int

    Returns
    -------
    dict[str, estimator]
    """
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            n_jobs=n_jobs,
            class_weight="balanced",
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=10,
            random_state=random_state,
            class_weight="balanced",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            n_jobs=n_jobs,
            random_state=random_state,
            class_weight="balanced",
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=random_state,
        ),
        # FIX Bug 2: use_label_encoder was removed in XGBoost 2.0+; removed to prevent TypeError
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=n_jobs,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
            class_weight="balanced",
        ),
        "CatBoost": CatBoostClassifier(
            iterations=200,
            learning_rate=0.05,
            depth=6,
            random_seed=random_state,
            verbose=0,
            auto_class_weights="Balanced",
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            C=1.0,
            gamma="scale",
            random_state=random_state,
            class_weight="balanced",
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
            n_jobs=n_jobs,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            n_jobs=n_jobs,
            random_state=random_state,
            class_weight="balanced",
        ),
    }


# ─────────────────────────────────────────────────────────────
# 2.  SINGLE MODEL TRAINER
# ─────────────────────────────────────────────────────────────

def train_single_model(
    name: str,
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv: StratifiedKFold,
) -> Dict[str, Any]:
    """
    Fit a single model and compute all metrics.

    Parameters
    ----------
    name : str
        Human-readable model name.
    model : sklearn-compatible estimator
    X_train, y_train : training data
    X_test, y_test : held-out test data
    cv : StratifiedKFold
        Cross-validation splitter.

    Returns
    -------
    dict with keys:
        name, model, accuracy, precision, recall,
        f1, roc_auc, cv_mean, cv_std,
        train_time_s, predict_time_s
    """
    logger.info(f"  Training {name}…")

    # ── Training time ─────────────────────────────────────────
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    # ── Predict time ──────────────────────────────────────────
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0

    # ── Probability scores (for ROC-AUC) ─────────────────────
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)

    # ── Metrics ───────────────────────────────────────────────
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_proba)

    # ── Cross-val (on training folds, no data leakage) ────────
    # FIX Bug 11: clone(model) creates an unfitted copy so CV doesn't use the already-fitted model,
    # which would cause data leakage and inflated CV scores.
    cv_scores = cross_val_score(
        clone(model), X_train, y_train, cv=cv,
        scoring="f1", n_jobs=-1,
    )

    result = {
        "name":            name,
        "model":           model,
        "accuracy":        round(acc,  4),
        "precision":       round(prec, 4),
        "recall":          round(rec,  4),
        "f1":              round(f1,   4),
        "roc_auc":         round(auc,  4),
        "cv_mean":         round(cv_scores.mean(), 4),
        "cv_std":          round(cv_scores.std(),  4),
        "train_time_s":    round(train_time,    3),
        "predict_time_s":  round(predict_time,  3),
    }

    logger.info(
        f"    {name:20s}  F1={f1:.4f}  AUC={auc:.4f}  "
        f"Train={train_time:.2f}s"
    )
    return result


# ─────────────────────────────────────────────────────────────
# 3.  COMPARE ALL MODELS
# ─────────────────────────────────────────────────────────────

def compare_models(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Build a comparison DataFrame from a list of result dicts.

    Parameters
    ----------
    results : list[dict]
        Output of multiple ``train_single_model`` calls.

    Returns
    -------
    pd.DataFrame
        Sorted by F1 descending.
    """
    rows = [
        {
            "Model":        r["name"],
            "Accuracy":     r["accuracy"],
            "Precision":    r["precision"],
            "Recall":       r["recall"],
            "F1 Score":     r["f1"],
            "ROC AUC":      r["roc_auc"],
            "CV F1 Mean":   r["cv_mean"],
            "CV F1 Std":    r["cv_std"],
            "Train (s)":    r["train_time_s"],
            "Predict (s)":  r["predict_time_s"],
        }
        for r in results
    ]
    df_cmp = pd.DataFrame(rows).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    return df_cmp


# ─────────────────────────────────────────────────────────────
# 4.  BEST MODEL SELECTOR
# ─────────────────────────────────────────────────────────────

def select_best_model(
    results: List[Dict[str, Any]],
    scoring_metric: str = "f1",
) -> Dict[str, Any]:
    """
    Automatically select the best model.

    The metric key mapping:
      "f1"      → "f1"
      "accuracy"→ "accuracy"
      "roc_auc" → "roc_auc"

    Parameters
    ----------
    results : list[dict]
    scoring_metric : str
        Primary metric to rank by.

    Returns
    -------
    dict
        The result dict for the best model.
    """
    metric_map = {
        "f1":       "f1",
        "accuracy": "accuracy",
        "roc_auc":  "roc_auc",
    }
    key = metric_map.get(scoring_metric, "f1")
    best = max(results, key=lambda r: r[key])
    logger.info(
        f"Best model: {best['name']}  "
        f"({key.upper()}={best[key]:.4f})"
    )
    return best


# ─────────────────────────────────────────────────────────────
# 5.  FEATURE IMPORTANCE EXTRACTOR
# ─────────────────────────────────────────────────────────────

def get_feature_importance(
    model: Any,
    feature_names: List[str],
) -> Optional[pd.DataFrame]:
    """
    Extract feature importance from a fitted model.

    Supports tree-based ``feature_importances_`` and linear
    ``coef_`` attributes.

    Parameters
    ----------
    model : fitted estimator
    feature_names : list[str]

    Returns
    -------
    pd.DataFrame or None
        Columns: [Feature, Importance], sorted descending.
    """
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_[0])
    else:
        return None

    df_imp = pd.DataFrame({"Feature": feature_names, "Importance": imp})
    df_imp = df_imp.sort_values("Importance", ascending=False).reset_index(drop=True)
    return df_imp


# ─────────────────────────────────────────────────────────────
# 6.  MASTER TRAINING RUNNER
# ─────────────────────────────────────────────────────────────

@timer
def run_training(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    config: Dict[str, Any],
    save_models: bool = True,
) -> Dict[str, Any]:
    """
    Train all models, compare, select best, save.

    Parameters
    ----------
    X_train, y_train : training arrays (already preprocessed & balanced)
    X_test, y_test   : held-out test arrays
    feature_names     : list of feature names
    config            : project configuration dict
    save_models       : whether to persist artifacts

    Returns
    -------
    dict with keys:
        results         – list of per-model result dicts
        comparison_df   – ranked comparison DataFrame
        best_result     – dict for the winning model
        feature_importance – pd.DataFrame or None
    """
    tr_cfg = config["training"]
    mp     = config["model_paths"]

    random_state    = tr_cfg["random_state"]
    cv_folds        = tr_cfg["cv_folds"]
    scoring_metric  = tr_cfg["scoring_metric"]
    n_jobs          = tr_cfg["n_jobs"]
    model_names     = tr_cfg.get("models")          # subset or None = all

    registry = get_model_registry(random_state=random_state, n_jobs=n_jobs)
    if model_names:
        registry = {k: v for k, v in registry.items() if k in model_names}

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    logger.info(f"Training {len(registry)} models…")
    results: List[Dict[str, Any]] = []

    for name, model in registry.items():
        try:
            result = train_single_model(
                name, model, X_train, y_train, X_test, y_test, cv
            )
            results.append(result)
        except Exception as exc:
            logger.warning(f"  {name} failed: {exc}")

    if not results:
        raise RuntimeError("All models failed during training.")

    comparison_df = compare_models(results)
    best_result   = select_best_model(results, scoring_metric)

    fi_df = get_feature_importance(best_result["model"], feature_names)

    if save_models:
        # FIX Bug 5: Prefix save paths with PROJECT_ROOT so they resolve correctly
        # regardless of the current working directory when Streamlit runs.
        save_artifact(best_result["model"],  PROJECT_ROOT / mp["best_model"])
        save_artifact(results,               PROJECT_ROOT / mp["model_metrics"])
        logger.info("Best model and metrics saved ✔")

    return {
        "results":             results,
        "comparison_df":       comparison_df,
        "best_result":         best_result,
        "feature_importance":  fi_df,
    }
