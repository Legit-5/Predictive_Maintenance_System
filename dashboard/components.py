"""
============================================================
dashboard/components.py
Predictive Maintenance System — Reusable UI Components
============================================================

All custom Streamlit/HTML/CSS components used across pages:
  - KPI metric cards
  - Gauge charts (Plotly)
  - Dark-mode themed charts
  - Alert banners
  - Data tables
  - Sidebar navigation helpers
============================================================
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st


# ─────────────────────────────────────────────────────────────
# 0.  GLOBAL STYLE TOKENS
# ─────────────────────────────────────────────────────────────

DARK_BG    = "#0E1117"
CARD_BG    = "rgba(30, 34, 45, 0.85)"
ACCENT     = "#00D4FF"
ACCENT2    = "#7B61FF"
SUCCESS    = "#00CC44"
WARNING    = "#FFD700"
DANGER     = "#FF4B4B"
MUTED      = "#8B9AB0"

PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": DARK_BG,
        "plot_bgcolor":  DARK_BG,
        "font":          {"color": "#E0E6F0", "family": "Inter, sans-serif"},
        "colorway":      [ACCENT, ACCENT2, SUCCESS, WARNING, DANGER, "#FF6B35", "#00E5FF"],
        "xaxis":         {"gridcolor": "#1E2A3A", "linecolor": "#2D3748"},
        "yaxis":         {"gridcolor": "#1E2A3A", "linecolor": "#2D3748"},
    }
}


# ─────────────────────────────────────────────────────────────
# 1.  INJECT GLOBAL CSS
# ─────────────────────────────────────────────────────────────

def inject_global_css() -> None:
    """Inject global CSS for glassmorphism dark theme."""
    st.markdown(
        """
        <style>
        /* ── Google Fonts ─── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Orbitron:wght@700;900&display=swap');

        /* ── Root Variables ── */
        :root {
            --bg:       #0E1117;
            --card-bg:  rgba(30, 34, 45, 0.85);
            --accent:   #00D4FF;
            --accent2:  #7B61FF;
            --success:  #00CC44;
            --warning:  #FFD700;
            --danger:   #FF4B4B;
            --text:     #E0E6F0;
            --muted:    #8B9AB0;
            --border:   rgba(0, 212, 255, 0.15);
        }

        /* ── Base ── */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif !important;
            background-color: var(--bg) !important;
            color: var(--text) !important;
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0A0D14 0%, #0E1117 100%) !important;
            border-right: 1px solid var(--border);
        }

        /* ── Cards / Metric boxes ── */
        .kpi-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 20px 24px;
            backdrop-filter: blur(12px);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 32px rgba(0, 212, 255, 0.15);
        }
        .kpi-label {
            font-size: 0.78rem;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 2rem;
            font-weight: 700;
            line-height: 1;
        }
        .kpi-delta {
            font-size: 0.82rem;
            margin-top: 6px;
            color: var(--muted);
        }

        /* ── Alert banners ── */
        .alert-critical {
            background: rgba(255, 75, 75, 0.12);
            border-left: 4px solid #FF4B4B;
            border-radius: 8px;
            padding: 14px 18px;
            margin: 8px 0;
        }
        .alert-warning {
            background: rgba(255, 215, 0, 0.10);
            border-left: 4px solid #FFD700;
            border-radius: 8px;
            padding: 14px 18px;
            margin: 8px 0;
        }
        .alert-success {
            background: rgba(0, 204, 68, 0.10);
            border-left: 4px solid #00CC44;
            border-radius: 8px;
            padding: 14px 18px;
            margin: 8px 0;
        }
        .alert-info {
            background: rgba(0, 212, 255, 0.10);
            border-left: 4px solid #00D4FF;
            border-radius: 8px;
            padding: 14px 18px;
            margin: 8px 0;
        }

        /* ── Section headers ── */
        .section-title {
            font-family: 'Orbitron', sans-serif;
            font-size: 1.4rem;
            font-weight: 700;
            background: linear-gradient(90deg, var(--accent), var(--accent2));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 1rem;
        }

        /* ── Gradient button ── */
        .stButton > button {
            background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
            color: #fff !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.5rem 1.5rem !important;
            font-weight: 600 !important;
            transition: opacity 0.2s ease !important;
        }
        .stButton > button:hover {
            opacity: 0.85 !important;
        }

        /* ── Progress bar ── */
        .stProgress > div > div { background: var(--accent) !important; }

        /* ── Divider ── */
        hr { border-color: var(--border) !important; }

        /* ── Tabs ── */
        .stTabs [data-baseweb="tab"] {
            color: var(--muted) !important;
            border-bottom: 2px solid transparent;
        }
        .stTabs [aria-selected="true"] {
            color: var(--accent) !important;
            border-bottom: 2px solid var(--accent) !important;
        }

        /* ── Selectbox / Input ── */
        .stSelectbox > div, .stNumberInput > div {
            background: var(--card-bg) !important;
            border-color: var(--border) !important;
            border-radius: 8px !important;
        }

        /* ── Scrollbar ── */
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: var(--bg); }
        ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# 2.  KPI METRIC CARD
# ─────────────────────────────────────────────────────────────

def kpi_card(
    label: str,
    value: Any,
    delta: str = "",
    colour: str = ACCENT,
    icon: str = "",
) -> None:
    """
    Render a glassmorphism KPI card in the current column.

    Parameters
    ----------
    label : str
    value : any
        Primary display value.
    delta : str
        Optional sub-text below value.
    colour : str
        Hex colour for the value text.
    icon : str
        Optional emoji / icon prefix.
    """
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{icon} {label}</div>
            <div class="kpi-value" style="color:{colour};">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# 3.  GAUGE CHART
# ─────────────────────────────────────────────────────────────

def gauge_chart(
    value: float,
    title: str = "Health",
    min_val: float = 0,
    max_val: float = 100,
    thresholds: Optional[List[Tuple[float, str]]] = None,
) -> go.Figure:
    """
    Create a Plotly gauge/indicator chart.

    Parameters
    ----------
    value : float
    title : str
    min_val, max_val : float
    thresholds : list of (threshold, colour) tuples
        Colour bands from low to high. Defaults to
        Red < 25, Orange < 50, Yellow < 75, Green ≥ 75.

    Returns
    -------
    plotly Figure
    """
    if thresholds is None:
        thresholds = [
            (25,  DANGER),
            (50,  "#FF6B35"),
            (75,  WARNING),
            (100, SUCCESS),
        ]

    steps = []
    prev = min_val
    for thresh, colour in thresholds:
        steps.append({"range": [prev, thresh], "color": colour + "44"})
        prev = thresh

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        title={"text": title, "font": {"size": 18, "color": "#E0E6F0"}},
        number={"suffix": "%", "font": {"size": 36, "color": ACCENT}},
        gauge={
            "axis":  {"range": [min_val, max_val], "tickcolor": "#E0E6F0"},
            "bar":   {"color": ACCENT, "thickness": 0.25},
            "steps": steps,
            "threshold": {
                "line":  {"color": DANGER, "width": 4},
                "thickness": 0.75,
                "value": 25,
            },
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "#2D3748",
        },
        delta={"reference": 75, "valueformat": ".1f"},
    ))
    fig.update_layout(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        height=300,
        margin={"t": 60, "b": 20, "l": 30, "r": 30},
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 4.  CONFUSION MATRIX HEATMAP
# ─────────────────────────────────────────────────────────────

def confusion_matrix_chart(
    cm: np.ndarray,
    normalised: bool = False,
) -> go.Figure:
    """
    Interactive Plotly confusion matrix heatmap.

    Parameters
    ----------
    cm : np.ndarray  (2×2)
    normalised : bool

    Returns
    -------
    plotly Figure
    """
    labels = ["Normal", "Failure"]
    fmt    = ".2%" if normalised else "d"
    text   = [[f"{v:{fmt}}" for v in row] for row in cm]

    fig = go.Figure(go.Heatmap(
        z=cm.tolist(),
        x=labels,
        y=labels,
        text=text,
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=True,
    ))
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=400,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 5.  ROC CURVE CHART
# ─────────────────────────────────────────────────────────────

def roc_curve_chart(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc_score: float,
) -> go.Figure:
    """
    Plot ROC curve.

    Parameters
    ----------
    fpr, tpr : np.ndarray
    auc_score : float

    Returns
    -------
    plotly Figure
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        name=f"ROC (AUC = {auc_score:.4f})",
        line={"color": ACCENT, "width": 3},
        fill="tozeroy",
        fillcolor="rgba(0,212,255,0.10)",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line={"color": MUTED, "dash": "dash"},
    ))
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title=f"ROC Curve  (AUC = {auc_score:.4f})",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend={"x": 0.6, "y": 0.1},
        height=450,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 6.  PRECISION-RECALL CURVE CHART
# ─────────────────────────────────────────────────────────────

def pr_curve_chart(
    precision: np.ndarray,
    recall: np.ndarray,
    ap: float,
) -> go.Figure:
    """
    Plot Precision-Recall curve.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recall, y=precision,
        mode="lines",
        name=f"PR (AP = {ap:.4f})",
        line={"color": ACCENT2, "width": 3},
        fill="tozeroy",
        fillcolor="rgba(123,97,255,0.10)",
    ))
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title=f"Precision-Recall Curve  (AP = {ap:.4f})",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=450,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 7.  FEATURE IMPORTANCE BAR
# ─────────────────────────────────────────────────────────────

def feature_importance_chart(
    df_imp: pd.DataFrame,
    top_n: int = 20,
) -> go.Figure:
    """
    Horizontal bar chart of top-N feature importances.

    Parameters
    ----------
    df_imp : pd.DataFrame   columns: [Feature, Importance]
    top_n : int

    Returns
    -------
    plotly Figure
    """
    df_plot = df_imp.head(top_n).sort_values("Importance")
    colours = [
        f"rgba(0,212,255,{0.4 + 0.6 * i / len(df_plot)})"
        for i in range(len(df_plot))
    ]
    fig = go.Figure(go.Bar(
        x=df_plot["Importance"],
        y=df_plot["Feature"],
        orientation="h",
        marker={"color": colours},
        text=df_plot["Importance"].round(4),
        textposition="outside",
    ))
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title=f"Top {top_n} Feature Importances",
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=max(400, top_n * 28),
        margin={"l": 200},
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 8.  MODEL COMPARISON RADAR
# ─────────────────────────────────────────────────────────────

def model_comparison_radar(df_cmp: pd.DataFrame) -> go.Figure:
    """
    Radar chart comparing top-5 models across 5 metrics.

    Parameters
    ----------
    df_cmp : pd.DataFrame
        Output of ``compare_models`` in train.py.

    Returns
    -------
    plotly Figure
    """
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    top5    = df_cmp.head(5)

    fig = go.Figure()
    colours = [ACCENT, ACCENT2, SUCCESS, WARNING, DANGER]

    for i, (_, row) in enumerate(top5.iterrows()):
        values = [row[m] for m in metrics] + [row[metrics[0]]]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=metrics + [metrics[0]],
            fill="toself",
            name=row["Model"],
            line={"color": colours[i % len(colours)]},
            opacity=0.75,
        ))

    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        polar={
            "radialaxis": {
                "visible": True,
                "range": [0, 1],
                "gridcolor": "#1E2A3A",
                "color": MUTED,
            },
            "angularaxis": {"color": MUTED},
            "bgcolor": DARK_BG,
        },
        title="Model Comparison (Radar)",
        height=500,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 9.  MAINTENANCE SCHEDULE TABLE
# ─────────────────────────────────────────────────────────────

def maintenance_schedule_table(df_pred: pd.DataFrame) -> pd.DataFrame:
    """
    Build a neat maintenance schedule from batch predictions.

    Parameters
    ----------
    df_pred : pd.DataFrame
        Output of ``predict_batch``.

    Returns
    -------
    pd.DataFrame
        Columns suitable for display.
    """
    keep = []
    for col in ["UDI", "Type", "Health_Pct", "RUL_Days",
                "Health_Status", "Maintenance_Priority",
                "Failure_Probability", "Risk_Level", "Recommendation"]:
        if col in df_pred.columns:
            keep.append(col)

    df_sched = df_pred[keep].copy()

    # FIX Bug 7: sort_values crashes with KeyError when Failure_Probability is absent.
    # The df passed in comes from df_eng (health data), NOT from batch prediction output,
    # so Failure_Probability may not exist. Only sort by columns that are present.
    sort_cols = [c for c in ["Maintenance_Priority", "Failure_Probability"]
                 if c in df_sched.columns]
    sort_asc  = [True, False][:len(sort_cols)]
    if sort_cols:
        df_sched = df_sched.sort_values(sort_cols, ascending=sort_asc)
    df_sched = df_sched.reset_index(drop=True)

    return df_sched


# ─────────────────────────────────────────────────────────────
# 10.  ALERT BANNER HELPER
# ─────────────────────────────────────────────────────────────

def alert_banner(message: str, level: str = "info") -> None:
    """
    Render a styled alert banner.

    Parameters
    ----------
    message : str
    level : str
        One of ``"info"``, ``"success"``, ``"warning"``, ``"critical"``.
    """
    css_class = f"alert-{level.lower()}"
    st.markdown(
        f'<div class="{css_class}">{message}</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# 11.  COST SAVINGS CHARTS
# ─────────────────────────────────────────────────────────────

def cost_savings_charts(cost_data: Dict[str, Any]) -> Tuple[go.Figure, go.Figure]:
    """
    Return a pie chart and a bar chart for cost savings.

    Parameters
    ----------
    cost_data : dict
        Output of ``cost_savings_analysis``.

    Returns
    -------
    (pie_fig, bar_fig) : Tuple[plotly.Figure, plotly.Figure]
    """
    # ── Pie ───────────────────────────────────────────────────
    pie = go.Figure(go.Pie(
        labels=["Cost With PM", "Savings"],
        values=[
            cost_data["cost_with_pm"],
            max(0, cost_data["cost_savings"]),
        ],
        hole=0.55,
        marker={"colors": [DANGER, SUCCESS]},
        textinfo="label+percent",
        textfont={"color": "#E0E6F0"},
    ))
    pie.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title="Cost Distribution",
        height=400,
    )

    # ── Bar ───────────────────────────────────────────────────
    bar = go.Figure(go.Bar(
        x=["Without PM", "With PM"],
        y=[cost_data["cost_without_pm"], cost_data["cost_with_pm"]],
        marker={"color": [DANGER, SUCCESS]},
        text=[f"${cost_data['cost_without_pm']:,}", f"${cost_data['cost_with_pm']:,}"],
        textposition="outside",
        textfont={"color": "#E0E6F0"},
    ))
    bar.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title="Cost Comparison (USD)",
        yaxis_title="Cost (USD)",
        height=400,
    )

    return pie, bar


# ─────────────────────────────────────────────────────────────
# 12.  SECTION TITLE HELPER
# ─────────────────────────────────────────────────────────────

def section_title(text: str) -> None:
    """Render a gradient section title."""
    st.markdown(
        f'<div class="section-title">{text}</div>',
        unsafe_allow_html=True,
    )
