"""
============================================================
src/evaluation.py
Predictive Maintenance System — Model Evaluation Module
============================================================

Provides:
  - Comprehensive classification report
  - Confusion matrix (raw + normalised)
  - ROC curve data
  - Precision-Recall curve data
  - SHAP explanation (global + local)
  - Cost-savings analysis
  - PDF report generation
============================================================
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # Non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from loguru import logger

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve, auc,
    precision_recall_curve,
    average_precision_score,
)

# Optional SHAP import (graceful fallback)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed — XAI features disabled.")

# PDF generation
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False
    logger.warning("fpdf2 not installed — PDF reports disabled.")

from src.utils import ensure_dir, PROJECT_ROOT

warnings.filterwarnings("ignore")

# ── Dark-theme matplotlib style ──────────────────────────────
plt.style.use("dark_background")
DARK_BG   = "#0E1117"
ACCENT    = "#00D4FF"
SUCCESS   = "#00CC44"
WARNING   = "#FFD700"
DANGER    = "#FF4B4B"


# ─────────────────────────────────────────────────────────────
# 1.  CLASSIFICATION REPORT
# ─────────────────────────────────────────────────────────────

def full_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """
    Generate a comprehensive classification report.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like

    Returns
    -------
    dict with keys:
        report_str (text), report_dict (nested dict),
        conf_matrix (np.ndarray), conf_matrix_norm (np.ndarray)
    """
    report_str  = classification_report(y_true, y_pred, target_names=["Normal", "Failure"])
    report_dict = classification_report(
        y_true, y_pred,
        target_names=["Normal", "Failure"],
        output_dict=True,
    )
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = confusion_matrix(y_true, y_pred, normalize="true")

    return {
        "report_str":       report_str,
        "report_dict":      report_dict,
        "conf_matrix":      cm,
        "conf_matrix_norm": cm_norm,
    }


# ─────────────────────────────────────────────────────────────
# 2.  ROC CURVE
# ─────────────────────────────────────────────────────────────

def compute_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute ROC curve coordinates and AUC.

    Parameters
    ----------
    y_true : array-like  (binary)
    y_proba : array-like (positive class probabilities)

    Returns
    -------
    dict with keys: fpr, tpr, thresholds, auc_score
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc_score = auc(fpr, tpr)
    return {
        "fpr":        fpr,
        "tpr":        tpr,
        "thresholds": thresholds,
        "auc_score":  round(float(auc_score), 4),
    }


# ─────────────────────────────────────────────────────────────
# 3.  PRECISION-RECALL CURVE
# ─────────────────────────────────────────────────────────────

def compute_pr_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute Precision-Recall curve coordinates and AP.

    Parameters
    ----------
    y_true : array-like
    y_proba : array-like

    Returns
    -------
    dict with keys: precision, recall, thresholds, average_precision
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    return {
        "precision":         precision,
        "recall":            recall,
        "thresholds":        thresholds,
        "average_precision": round(float(ap), 4),
    }


# ─────────────────────────────────────────────────────────────
# 4.  SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────────────

def compute_shap_values(
    model: Any,
    X_sample: np.ndarray,
    feature_names: List[str],
    max_samples: int = 200,
) -> Optional[Dict[str, Any]]:
    """
    Compute SHAP values for global and local explanations.

    Uses TreeExplainer for tree-based models, KernelExplainer
    as a fallback.

    Parameters
    ----------
    model : fitted estimator
    X_sample : np.ndarray
        Feature matrix (subset used for speed).
    feature_names : list[str]
    max_samples : int
        Cap to avoid slow KernelExplainer on large data.

    Returns
    -------
    dict with keys:
        shap_values, expected_value, explainer, X_sample
    or None if SHAP is unavailable.
    """
    if not SHAP_AVAILABLE:
        return None

    X = X_sample[:max_samples]

    try:
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        # For binary: shap_values is a list [class0, class1]
        if isinstance(shap_values, list):
            sv = shap_values[1]
        else:
            sv = shap_values
        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev = ev[1]
    except Exception:
        logger.info("Falling back to KernelExplainer for SHAP…")
        background  = shap.kmeans(X, min(50, len(X)))
        explainer   = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X[:50], nsamples=100)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values
        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev = ev[1]

    return {
        "shap_values":    sv,
        "expected_value": ev,
        "explainer":      explainer,
        "X_sample":       X,
        "feature_names":  feature_names,
    }


def shap_summary_figure(shap_data: Dict[str, Any]) -> plt.Figure:
    """
    Generate a SHAP summary beeswarm plot.

    Parameters
    ----------
    shap_data : dict
        Output of ``compute_shap_values``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(10, 7), facecolor=DARK_BG)
    shap.summary_plot(
        shap_data["shap_values"],
        shap_data["X_sample"],
        feature_names=shap_data["feature_names"],
        show=False,
        plot_type="dot",
    )
    fig.tight_layout()
    return fig


def shap_waterfall_figure(
    shap_data: Dict[str, Any],
    row_idx: int = 0,
) -> Optional[plt.Figure]:
    """
    Generate a SHAP waterfall plot for a single prediction.

    Parameters
    ----------
    shap_data : dict
    row_idx : int
        Which row of X_sample to explain.

    Returns
    -------
    matplotlib.figure.Figure or None
    """
    if not SHAP_AVAILABLE:
        return None
    try:
        ev      = shap_data["expected_value"]
        sv      = shap_data["shap_values"][row_idx]
        x_row   = shap_data["X_sample"][row_idx]
        names   = shap_data["feature_names"]

        expl = shap.Explanation(
            values=sv,
            base_values=ev,
            data=x_row,
            feature_names=names,
        )
        fig, ax = plt.subplots(figsize=(10, 6), facecolor=DARK_BG)
        shap.waterfall_plot(expl, show=False, max_display=15)
        fig.tight_layout()
        return fig
    except Exception as exc:
        logger.warning(f"Waterfall plot failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────
# 5.  COST-SAVINGS ANALYSIS
# ─────────────────────────────────────────────────────────────

def cost_savings_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Estimate financial impact of predictive maintenance.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    config : dict

    Returns
    -------
    dict with cost and saving figures.
    """
    ca = config["cost_analysis"]

    total_actual_failures  = int(y_true.sum())
    total_predictions      = len(y_true)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())   # correctly caught
    fp = int(((y_pred == 1) & (y_true == 0)).sum())   # false alarms
    fn = int(((y_pred == 0) & (y_true == 1)).sum())   # missed failures

    # Without PM: all failures occur
    cost_without_pm = (
        total_actual_failures * ca["cost_per_failure"] +
        total_actual_failures * ca["downtime_hours_per_failure"] *
        ca["hourly_production_loss"]
    )

    # With PM: only FN failures slip through + cost of true/false maintenance
    cost_with_pm = (
        fn * ca["cost_per_failure"] +
        fn * ca["downtime_hours_per_failure"] * ca["hourly_production_loss"] +
        tp * ca["cost_per_maintenance"] +          # correct preventive maint.
        fp * ca["false_positive_cost"]             # unnecessary maint.
    )

    annual_multiplier = 12  # scale monthly snapshot to annual
    annual_savings     = (cost_without_pm - cost_with_pm) * annual_multiplier
    savings_pct        = (
        (cost_without_pm - cost_with_pm) / cost_without_pm * 100
        if cost_without_pm else 0
    )
    downtime_reduction = tp / total_actual_failures * 100 if total_actual_failures else 0

    return {
        "total_actual_failures":  total_actual_failures,
        "failures_caught":        tp,
        "failures_missed":        fn,
        "false_alarms":           fp,
        "cost_without_pm":        round(cost_without_pm),
        "cost_with_pm":           round(cost_with_pm),
        "cost_savings":           round(cost_without_pm - cost_with_pm),
        "annual_savings":         round(annual_savings),
        "savings_pct":            round(savings_pct, 2),
        "downtime_reduction_pct": round(downtime_reduction, 2),
    }


# ─────────────────────────────────────────────────────────────
# 6.  PDF REPORT GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_pdf_report(
    model_name: str,
    metrics: Dict[str, float],
    cost_data: Dict[str, Any],
    output_path: str,
) -> str:
    """
    Generate a simple PDF summary report.

    Parameters
    ----------
    model_name : str
    metrics : dict
    cost_data : dict
    output_path : str

    Returns
    -------
    str
        Path to the generated PDF.
    """
    if not FPDF_AVAILABLE:
        logger.warning("fpdf2 not available — skipping PDF report.")
        return ""

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ── Header ────────────────────────────────────────────────
    pdf.set_fill_color(14, 17, 23)
    pdf.rect(0, 0, 210, 297, style="F")

    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(0, 212, 255)
    pdf.cell(0, 15, "Predictive Maintenance System", ln=True, align="C")

    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(200, 200, 200)
    pdf.cell(0, 10, "Model Evaluation & Cost Analysis Report", ln=True, align="C")
    pdf.ln(5)

    # ── Best Model ────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(0, 212, 255)
    pdf.cell(0, 10, f"Best Model: {model_name}", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(255, 255, 255)
    for k, v in metrics.items():
        pdf.cell(0, 8, f"  {k}: {v}", ln=True)
    pdf.ln(5)

    # ── Cost Analysis ─────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(0, 204, 68)
    pdf.cell(0, 10, "Cost-Savings Analysis", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(255, 255, 255)
    cost_lines = [
        f"  Failures detected:      {cost_data.get('failures_caught', 0)}",
        f"  Failures missed:        {cost_data.get('failures_missed', 0)}",
        f"  Cost without PM:        ${cost_data.get('cost_without_pm', 0):,}",
        f"  Cost with PM:           ${cost_data.get('cost_with_pm', 0):,}",
        f"  Total Savings:          ${cost_data.get('cost_savings', 0):,}",
        f"  Annual Savings:         ${cost_data.get('annual_savings', 0):,}",
        f"  Savings %:              {cost_data.get('savings_pct', 0):.2f}%",
        f"  Downtime reduction:     {cost_data.get('downtime_reduction_pct', 0):.2f}%",
    ]
    for line in cost_lines:
        pdf.cell(0, 8, line, ln=True)

    # ── Footer ────────────────────────────────────────────────
    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(0, 8, "Generated by Predictive Maintenance System v1.0.0", ln=True, align="C")

    ensure_dir(Path(output_path).parent)
    pdf.output(output_path)
    logger.info(f"PDF report saved → {output_path}")
    return output_path
