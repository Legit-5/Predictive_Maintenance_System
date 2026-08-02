"""
============================================================
app.py
Predictive Maintenance System — Main Streamlit Application
============================================================

Run with:
    streamlit run app.py

Pages
-----
  🏠 Home              — KPIs, health overview, quick stats
  📊 Dataset Overview  — Schema, types, class distribution
  🔍 EDA               — Full exploratory data analysis
  ⚙️  Machine Health   — Gauge, RUL, health meter
  🔮 Failure Prediction — Interactive real-time inference
  📅 Maintenance Sched. — Priority-sorted schedule table
  💰 Cost Analysis     — ROI, savings, downtime charts
  🏆 Model Performance — Comparison, ROC, CM, features
  🧠 Explainable AI    — SHAP global + local explanations
  ℹ️  About            — Project info & tech stack
============================================================
"""

from __future__ import annotations

import os
import sys
import json
import warnings
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

# ── Path setup ────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ── Internal modules ─────────────────────────────────────────
from src.utils import (
    load_config, setup_logging, load_dataset,
    class_distribution, detect_outliers_iqr,
    risk_level, health_label, maintenance_recommendation,
    PROJECT_ROOT,
)
from src.feature_engineering import run_feature_engineering, estimate_rul
from src.preprocessing import run_preprocessing
from src.train import run_training, get_feature_importance
from src.predict import (
    predict_single, predict_batch,
    save_prediction, load_prediction_history,
    load_inference_artifacts,
)
from src.evaluation import (
    full_classification_report, compute_roc_curve,
    compute_pr_curve, compute_shap_values, cost_savings_analysis,
    generate_pdf_report,
)
from dashboard.components import (
    inject_global_css, kpi_card, gauge_chart,
    confusion_matrix_chart, roc_curve_chart, pr_curve_chart,
    feature_importance_chart, model_comparison_radar,
    maintenance_schedule_table, alert_banner,
    cost_savings_charts, section_title,
    DARK_BG, ACCENT, ACCENT2, SUCCESS, WARNING, DANGER, MUTED,
    PLOTLY_TEMPLATE,
)

# ─────────────────────────────────────────────────────────────
# 0.  PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="⚙️ Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_global_css()


# ─────────────────────────────────────────────────────────────
# 1.  GLOBAL STATE & CACHING
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_config() -> Dict[str, Any]:
    """Load and cache project configuration."""
    return load_config()


@st.cache_data(show_spinner=False)
def get_raw_data(_config: Dict[str, Any]) -> pd.DataFrame:
    """Load and cache the raw dataset."""
    return load_dataset(_config)


@st.cache_data(show_spinner=False)
def get_engineered_data(_df_raw: pd.DataFrame, _config: Dict[str, Any]) -> pd.DataFrame:
    """Apply feature engineering + RUL estimation."""
    df_eng = run_feature_engineering(_df_raw.copy(), _config)
    df_rul = estimate_rul(df_eng, _config)
    return df_rul


@st.cache_resource(show_spinner=False)
def get_trained_artifacts(_config: Dict[str, Any]):
    """
    Train (or load cached) models and preprocessing pipeline.
    Returns a dict of all training outputs.
    """
    mp = _config["model_paths"]
    model_path = PROJECT_ROOT / mp["best_model"]

    # If saved model exists, just load artifacts
    if model_path.exists():
        try:
            artifacts = load_inference_artifacts(_config)
            metrics_path = PROJECT_ROOT / mp["model_metrics"]
            results      = []
            if metrics_path.exists():
                import joblib
                results = joblib.load(metrics_path)
            return {
                "preprocessor":   artifacts["preprocessor"],
                "feature_names":  artifacts["feature_names"],
                "best_model":     artifacts["model"],
                "results":        results,
                "trained":        True,
            }
        except Exception:
            pass  # fall through to training

    # ── Fresh training ────────────────────────────────────────
    df_raw = load_dataset(_config)
    df_eng = run_feature_engineering(df_raw.copy(), _config)

    pp_out = run_preprocessing(df_eng, _config, save_pipeline=True)

    train_out = run_training(
        pp_out["X_train_proc"], pp_out["y_train"],
        pp_out["X_test_proc"],  pp_out["y_test"],
        pp_out["feature_names"], _config, save_models=True,
    )

    return {
        "preprocessor":       pp_out["preprocessor"],
        "feature_names":      pp_out["feature_names"],
        "X_test_proc":        pp_out["X_test_proc"],
        "y_test":             pp_out["y_test"],
        "best_model":         train_out["best_result"]["model"],
        "best_name":          train_out["best_result"]["name"],
        "results":            train_out["results"],
        "comparison_df":      train_out["comparison_df"],
        "feature_importance": train_out["feature_importance"],
        "trained":            True,
    }


# ─────────────────────────────────────────────────────────────
# 2.  SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────

def render_sidebar(config: Dict[str, Any]) -> str:
    """Render sidebar and return selected page name."""
    with st.sidebar:
        # ── Logo / Title ──────────────────────────────────────
        st.markdown(
            """
            <div style="text-align:center; padding: 16px 0 8px;">
                <div style="font-size:3rem;">⚙️</div>
                <div style="font-family:'Orbitron',sans-serif;
                            font-size:1.1rem; font-weight:900;
                            background:linear-gradient(90deg,#00D4FF,#7B61FF);
                            -webkit-background-clip:text;
                            -webkit-text-fill-color:transparent;">
                    PRED-MAINT AI
                </div>
                <div style="color:#8B9AB0; font-size:0.75rem; margin-top:4px;">
                    v1.0.0 · AI4I 2020 Dataset
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        pages = {
            "🏠 Home":                "home",
            "📊 Dataset Overview":    "dataset",
            "🔍 EDA":                 "eda",
            "⚙️  Machine Health":     "health",
            "🔮 Failure Prediction":  "prediction",
            "📅 Maintenance Schedule":"schedule",
            "💰 Cost Analysis":       "cost",
            "🏆 Model Performance":   "model",
            "🧠 Explainable AI":      "xai",
            "📜 Prediction History":  "history",
            "ℹ️  About":              "about",
        }

        choice = st.radio(
            "Navigation",
            list(pages.keys()),
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown(
            "<div style='color:#8B9AB0;font-size:0.72rem;text-align:center;'>"
            f"Last updated: {datetime.now().strftime('%d %b %Y %H:%M')}"
            "</div>",
            unsafe_allow_html=True,
        )

    return pages[choice]


# ─────────────────────────────────────────────────────────────
# 3.  PAGE: HOME
# ─────────────────────────────────────────────────────────────

def page_home(df_eng: pd.DataFrame, config: Dict[str, Any]) -> None:
    """Home dashboard with KPIs and system overview."""

    # ── Hero header ───────────────────────────────────────────
    st.markdown(
        """
        <div style="text-align:center; padding:32px 0 16px;">
            <h1 style="font-family:'Orbitron',sans-serif;
                       font-size:2.6rem; font-weight:900;
                       background:linear-gradient(135deg,#00D4FF,#7B61FF,#FF6B35);
                       -webkit-background-clip:text;
                       -webkit-text-fill-color:transparent;
                       animation:pulse 3s ease infinite;">
                ⚙️ PREDICTIVE MAINTENANCE SYSTEM
            </h1>
            <p style="color:#8B9AB0; font-size:1.05rem;">
                AI-Powered Machine Health Intelligence · Real-Time Failure Prevention
            </p>
        </div>
        <style>
        @keyframes pulse {
          0%,100% { opacity:1; }
          50%      { opacity:0.8; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── System-level KPIs ─────────────────────────────────────
    target      = config["dataset"]["target_column"]
    total       = len(df_eng)
    failures    = int(df_eng[target].sum()) if target in df_eng.columns else 0
    healthy     = total - failures
    failure_rate= failures / total * 100 if total else 0

    critical = (
        (df_eng["Health_Status"] == "Critical").sum() +
        (df_eng["Health_Status"] == "Failure Imminent").sum()
        if "Health_Status" in df_eng.columns else 0
    )
    avg_health = df_eng["Health_Pct"].mean() if "Health_Pct" in df_eng.columns else 75.0

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("Total Records",   f"{total:,}",            "Machine readings",    ACCENT,   "📋")
    with c2: kpi_card("Total Failures",  f"{failures:,}",         f"{failure_rate:.1f}% rate", DANGER, "💥")
    with c3: kpi_card("Healthy Machines",f"{healthy:,}",          f"{100-failure_rate:.1f}% healthy", SUCCESS, "✅")
    with c4: kpi_card("Critical Alerts", f"{critical:,}",         "Need attention",      WARNING,  "🚨")
    with c5: kpi_card("Avg Health",      f"{avg_health:.1f}%",    "System-wide",         ACCENT2,  "💗")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Layout: Gauge + Charts ────────────────────────────────
    col_gauge, col_chart = st.columns([1, 2])

    with col_gauge:
        section_title("🩺 System Health")
        fig_gauge = gauge_chart(avg_health, title="Overall Health Score")
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Quick status
        h_lbl, h_col = health_label(avg_health)
        alert_level  = "success" if avg_health >= 75 else ("warning" if avg_health >= 50 else "critical")
        alert_banner(f"System Status: {h_lbl}", alert_level)

    with col_chart:
        section_title("📈 Failure Distribution by Machine Type")
        if "Type" in df_eng.columns and target in df_eng.columns:
            df_type = df_eng.groupby(["Type", target]).size().reset_index(name="Count")
            df_type[target] = df_type[target].map({0: "Normal", 1: "Failure"})
            fig_bar = px.bar(
                df_type, x="Type", y="Count", color=target,
                barmode="group",
                color_discrete_map={"Normal": SUCCESS, "Failure": DANGER},
                template="plotly_dark",
            )
            fig_bar.update_layout(**PLOTLY_TEMPLATE["layout"], height=350)
            st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ── Health distribution ───────────────────────────────────
    col_pie, col_hist = st.columns(2)

    with col_pie:
        section_title("🥧 Health Status Breakdown")
        if "Health_Status" in df_eng.columns:
            status_counts = df_eng["Health_Status"].value_counts()
            colour_map = {
                "Healthy":          SUCCESS,
                "Warning":          WARNING,
                "Critical":         "#FF6B35",
                "Failure Imminent": DANGER,
            }
            fig_pie = go.Figure(go.Pie(
                labels=status_counts.index,
                values=status_counts.values,
                hole=0.50,
                marker={"colors": [colour_map.get(s, MUTED) for s in status_counts.index]},
            ))
            fig_pie.update_layout(**PLOTLY_TEMPLATE["layout"], height=350)
            st.plotly_chart(fig_pie, use_container_width=True)

    with col_hist:
        section_title("📊 Health Score Distribution")
        if "Health_Pct" in df_eng.columns:
            fig_hist = px.histogram(
                df_eng, x="Health_Pct", nbins=50,
                color_discrete_sequence=[ACCENT],
                template="plotly_dark",
                labels={"Health_Pct": "Health Percentage"},
            )
            fig_hist.update_layout(**PLOTLY_TEMPLATE["layout"], height=350)
            st.plotly_chart(fig_hist, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 4.  PAGE: DATASET OVERVIEW
# ─────────────────────────────────────────────────────────────

def page_dataset(df_raw: pd.DataFrame, config: Dict[str, Any]) -> None:
    """Dataset schema, dtypes, missing values, class distribution."""
    section_title("📊 Dataset Overview")

    tab_schema, tab_missing, tab_dist, tab_sample = st.tabs(
        ["Schema", "Missing Values", "Class Distribution", "Data Sample"]
    )

    with tab_schema:
        c1, c2, c3 = st.columns(3)
        with c1: kpi_card("Rows",    f"{df_raw.shape[0]:,}",  "", ACCENT,  "📏")
        with c2: kpi_card("Columns", f"{df_raw.shape[1]}",    "", ACCENT2, "📐")
        with c3: kpi_card("Memory",  f"{df_raw.memory_usage(deep=True).sum()/1e6:.2f} MB", "", SUCCESS, "💾")

        st.markdown("<br>", unsafe_allow_html=True)
        dtype_df = pd.DataFrame({
            "Column": df_raw.columns,
            "DType":  df_raw.dtypes.astype(str).values,
            "Non-Null Count": df_raw.notna().sum().values,
            "Null Count": df_raw.isna().sum().values,
            "Unique Values": df_raw.nunique().values,
        })
        st.dataframe(dtype_df, use_container_width=True)

    with tab_missing:
        null_counts = df_raw.isna().sum()
        null_pct    = (null_counts / len(df_raw) * 100).round(2)
        miss_df = pd.DataFrame({"Column": null_counts.index, "Missing": null_counts.values, "Missing%": null_pct.values})
        miss_df = miss_df[miss_df["Missing"] > 0]
        if miss_df.empty:
            alert_banner("✅ No missing values detected in the dataset!", "success")
        else:
            fig_miss = px.bar(miss_df, x="Column", y="Missing%", color_discrete_sequence=[DANGER])
            fig_miss.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig_miss, use_container_width=True)
            st.dataframe(miss_df, use_container_width=True)

    with tab_dist:
        target = config["dataset"]["target_column"]
        if target in df_raw.columns:
            dist_df = class_distribution(df_raw[target])
            dist_df["Class"] = dist_df["Class"].map({0: "Normal (0)", 1: "Failure (1)"})

            c1, c2 = st.columns(2)
            with c1:
                fig_cd = px.pie(
                    dist_df, values="Count", names="Class",
                    color_discrete_sequence=[SUCCESS, DANGER],
                    hole=0.45, title="Class Distribution",
                )
                fig_cd.update_layout(**PLOTLY_TEMPLATE["layout"])
                st.plotly_chart(fig_cd, use_container_width=True)
            with c2:
                st.dataframe(dist_df, use_container_width=True)
                imbalance_ratio = dist_df["Count"].max() / dist_df["Count"].min()
                alert_banner(
                    f"⚠️ Imbalance Ratio: {imbalance_ratio:.1f}:1  "
                    f"(SMOTE applied during training)",
                    "warning",
                )

    with tab_sample:
        n = st.slider("Rows to preview", 5, 100, 20)
        st.dataframe(df_raw.head(n), use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 5.  PAGE: EDA
# ─────────────────────────────────────────────────────────────

def page_eda(df_raw: pd.DataFrame, df_eng: pd.DataFrame, config: Dict[str, Any]) -> None:
    """Full EDA: distributions, correlations, outliers, pairplot proxy."""
    section_title("🔍 Exploratory Data Analysis")

    target = config["dataset"]["target_column"]
    num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()

    tab_corr, tab_dist, tab_box, tab_scatter, tab_outlier, tab_feat = st.tabs([
        "Correlation", "Distributions", "Boxplots",
        "Scatter", "Outliers", "Feature Analysis"
    ])

    with tab_corr:
        section_title("🌡️ Correlation Heatmap")
        corr = df_raw[num_cols].corr()
        fig_hm = px.imshow(
            corr, text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            template="plotly_dark",
        )
        fig_hm.update_layout(**PLOTLY_TEMPLATE["layout"], height=550)
        st.plotly_chart(fig_hm, use_container_width=True)

    with tab_dist:
        section_title("📊 Feature Distributions")
        sel_col = st.selectbox("Select feature", num_cols, key="dist_col")
        c1, c2  = st.columns(2)
        with c1:
            fig_hist = px.histogram(
                df_raw, x=sel_col, nbins=60,
                color=target if target in df_raw.columns else None,
                color_discrete_map={0: SUCCESS, 1: DANGER},
                marginal="box", template="plotly_dark",
            )
            fig_hist.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig_hist, use_container_width=True)
        with c2:
            fig_vio = px.violin(
                df_raw, y=sel_col,
                x=target if target in df_raw.columns else None,
                box=True, points="outliers",
                color=target if target in df_raw.columns else None,
                color_discrete_map={0: SUCCESS, 1: DANGER},
                template="plotly_dark",
            )
            fig_vio.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig_vio, use_container_width=True)

    with tab_box:
        section_title("📦 Boxplots — All Features")
        fig_box = go.Figure()
        colours = [ACCENT, ACCENT2, SUCCESS, WARNING, DANGER, "#FF6B35", "#00E5FF"]
        for i, col in enumerate(num_cols[:8]):
            fig_box.add_trace(go.Box(
                y=df_raw[col], name=col,
                marker={"color": colours[i % len(colours)]},
                boxmean=True,
            ))
        fig_box.update_layout(**PLOTLY_TEMPLATE["layout"], height=500)
        st.plotly_chart(fig_box, use_container_width=True)

    with tab_scatter:
        section_title("✳️ Scatter Plot")
        num_num = [c for c in num_cols if c != target]
        cx = st.selectbox("X axis", num_num, index=0, key="sx")
        cy = st.selectbox("Y axis", num_num, index=1, key="sy")
        fig_sc = px.scatter(
            df_raw, x=cx, y=cy,
            color=df_raw[target].map({0: "Normal", 1: "Failure"}) if target in df_raw.columns else None,
            color_discrete_map={"Normal": SUCCESS, "Failure": DANGER},
            opacity=0.6, template="plotly_dark",
        )
        fig_sc.update_layout(**PLOTLY_TEMPLATE["layout"])
        st.plotly_chart(fig_sc, use_container_width=True)

    with tab_outlier:
        section_title("🔴 Outlier Detection (IQR Method)")
        out_col = st.selectbox("Feature for outlier analysis", num_cols, key="oc")
        mask    = detect_outliers_iqr(df_raw, out_col)
        n_out   = mask.sum()
        alert_banner(
            f"Found {n_out} outliers ({n_out/len(df_raw)*100:.2f}%) in '{out_col}'",
            "warning" if n_out else "success",
        )
        fig_out = px.box(
            df_raw, y=out_col, points="all",
            color_discrete_sequence=[ACCENT],
            template="plotly_dark",
        )
        fig_out.update_layout(**PLOTLY_TEMPLATE["layout"])
        st.plotly_chart(fig_out, use_container_width=True)

    with tab_feat:
        section_title("🧬 Engineered Feature Distributions")
        eng_cols = [c for c in [
            "Machine_Health_Score", "Operational_Stress_Score",
            "Rotational_Stress_Index", "Wear_Index", "Temp_Difference",
            "Power_Usage_Score",
        ] if c in df_eng.columns]

        if eng_cols:
            sel_eng = st.selectbox("Engineered feature", eng_cols, key="eng_f")
            fig_eng = px.histogram(
                df_eng, x=sel_eng, nbins=60,
                color=target if target in df_eng.columns else None,
                color_discrete_map={0: SUCCESS, 1: DANGER},
                marginal="violin", template="plotly_dark",
            )
            fig_eng.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig_eng, use_container_width=True)
        else:
            st.info("Run feature engineering first.")


# ─────────────────────────────────────────────────────────────
# 6.  PAGE: MACHINE HEALTH
# ─────────────────────────────────────────────────────────────

def page_machine_health(df_eng: pd.DataFrame, config: Dict[str, Any]) -> None:
    """Per-machine health gauges, RUL, status table."""
    section_title("⚙️ Machine Health Monitor")

    if "Health_Pct" not in df_eng.columns:
        alert_banner("⚠️ Health data not available. Run feature engineering first.", "warning")
        return

    # ── Summary KPIs ─────────────────────────────────────────
    avg_health  = df_eng["Health_Pct"].mean()
    avg_rul     = df_eng["RUL_Days"].mean() if "RUL_Days" in df_eng.columns else 0
    n_critical  = (df_eng.get("Health_Status", pd.Series()) == "Critical").sum()
    n_failure   = (df_eng.get("Health_Status", pd.Series()) == "Failure Imminent").sum()

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Avg Health",       f"{avg_health:.1f}%",   "",  ACCENT,   "💗")
    with c2: kpi_card("Avg RUL",          f"{avg_rul:.1f} days",  "",  ACCENT2,  "⏳")
    with c3: kpi_card("Critical Machines",f"{n_critical}",         "",  WARNING,  "⚠️")
    with c4: kpi_card("Failure Imminent", f"{n_failure}",          "",  DANGER,   "🚨")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Gauge + RUL Timeline ──────────────────────────────────
    col_g, col_t = st.columns([1, 2])

    with col_g:
        fig_g = gauge_chart(avg_health, title="Fleet-Wide Health")
        st.plotly_chart(fig_g, use_container_width=True)

    with col_t:
        section_title("⏳ RUL Distribution")
        fig_rul = px.histogram(
            df_eng, x="RUL_Days", nbins=50,
            color_discrete_sequence=[ACCENT2],
            template="plotly_dark",
        )
        fig_rul.update_layout(**PLOTLY_TEMPLATE["layout"], height=300)
        st.plotly_chart(fig_rul, use_container_width=True)

    st.divider()

    # ── Health Status Breakdown by Machine Type ───────────────
    if "Type" in df_eng.columns and "Health_Status" in df_eng.columns:
        section_title("🏭 Health Status by Machine Type")
        pivot = df_eng.groupby(["Type", "Health_Status"]).size().reset_index(name="Count")
        fig_sb = px.bar(
            pivot, x="Type", y="Count", color="Health_Status",
            color_discrete_map={
                "Healthy":          SUCCESS,
                "Warning":          WARNING,
                "Critical":         "#FF6B35",
                "Failure Imminent": DANGER,
            },
            barmode="stack", template="plotly_dark",
        )
        fig_sb.update_layout(**PLOTLY_TEMPLATE["layout"], height=400)
        st.plotly_chart(fig_sb, use_container_width=True)

    # ── Health Score vs Tool Wear ─────────────────────────────
    st.divider()
    section_title("🔧 Health Score vs Tool Wear")
    fig_hw = px.scatter(
        df_eng.sample(min(2000, len(df_eng))),
        x="Tool wear [min]", y="Health_Pct",
        color="Health_Status" if "Health_Status" in df_eng.columns else None,
        color_discrete_map={
            "Healthy":          SUCCESS,
            "Warning":          WARNING,
            "Critical":         "#FF6B35",
            "Failure Imminent": DANGER,
        },
        opacity=0.6, template="plotly_dark",
    )
    fig_hw.update_layout(**PLOTLY_TEMPLATE["layout"])
    st.plotly_chart(fig_hw, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 7.  PAGE: FAILURE PREDICTION
# ─────────────────────────────────────────────────────────────

def page_prediction(config: Dict[str, Any]) -> None:
    """Interactive single-machine failure prediction form."""
    section_title("🔮 Real-Time Failure Prediction")

    alert_banner(
        "ℹ️ Enter machine sensor readings below to get an instant AI-powered failure prediction.",
        "info",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Input Form ────────────────────────────────────────────
    with st.form("prediction_form"):
        st.markdown("### 🛠️ Machine Parameters")
        c1, c2, c3 = st.columns(3)

        with c1:
            machine_type = st.selectbox(
                "Machine Type", ["L", "M", "H"],
                help="L=Low, M=Medium, H=High quality",
                key="pred_type",
            )
            air_temp = st.number_input(
                "Air Temperature [K]", min_value=290.0, max_value=320.0,
                value=300.0, step=0.5, key="pred_at",
            )
        with c2:
            proc_temp = st.number_input(
                "Process Temperature [K]", min_value=300.0, max_value=320.0,
                value=310.0, step=0.5, key="pred_pt",
            )
            rpm = st.number_input(
                "Rotational Speed [rpm]", min_value=1000, max_value=3000,
                value=1500, step=50, key="pred_rpm",
            )
        with c3:
            torque = st.number_input(
                "Torque [Nm]", min_value=1.0, max_value=100.0,
                value=40.0, step=1.0, key="pred_tq",
            )
            tool_wear = st.number_input(
                "Tool Wear [min]", min_value=0, max_value=300,
                value=0, step=5, key="pred_tw",
            )

        submitted = st.form_submit_button("🔮 Predict Now", use_container_width=True)

    if submitted:
        input_data = {
            "Type":                    machine_type,
            "Air temperature [K]":     air_temp,
            "Process temperature [K]": proc_temp,
            "Rotational speed [rpm]":  rpm,
            "Torque [Nm]":             torque,
            "Tool wear [min]":         tool_wear,
        }

        with st.spinner("🤖 Running AI inference…"):
            try:
                result = predict_single(input_data, config)
                save_prediction(result)

                # ── Results display ───────────────────────────
                st.markdown("---")
                st.markdown("### 📊 Prediction Results")

                rc1, rc2, rc3, rc4 = st.columns(4)
                with rc1:
                    verdict = "⚠️ FAILURE" if result["prediction"] == 1 else "✅ NORMAL"
                    col     = DANGER if result["prediction"] == 1 else SUCCESS
                    kpi_card("Prediction", verdict, "", col, "🔮")
                with rc2:
                    kpi_card("Failure Probability", f"{result['probability']*100:.1f}%", "", DANGER, "📊")
                with rc3:
                    kpi_card("Confidence", f"{result['confidence']*100:.1f}%", "", ACCENT, "🎯")
                with rc4:
                    kpi_card("Health Score", f"{result['health_pct']:.1f}%", "", ACCENT2, "💗")

                st.markdown("<br>", unsafe_allow_html=True)

                # Gauge + Risk Level
                cg1, cg2 = st.columns([1, 2])
                with cg1:
                    fig_g = gauge_chart(result["health_pct"], "Machine Health")
                    st.plotly_chart(fig_g, use_container_width=True)

                with cg2:
                    # Risk meter
                    st.markdown("### 🚦 Risk Assessment")
                    r_label, r_colour = result["risk_label"], result["risk_colour"]
                    st.markdown(
                        f"""
                        <div style="background:rgba(255,75,75,0.1);
                                    border:2px solid {r_colour};
                                    border-radius:12px; padding:20px;
                                    text-align:center; margin:8px 0;">
                            <div style="font-size:2.5rem; font-weight:900;
                                        color:{r_colour};">{r_label}</div>
                            <div style="color:#E0E6F0; margin-top:8px;">
                                Estimated RUL: <b>{result['rul_days']:.1f} days</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown("### 💡 Maintenance Recommendation")
                    alert_level = (
                        "critical" if result["probability"] >= 0.5
                        else "warning" if result["probability"] >= 0.25
                        else "success"
                    )
                    alert_banner(result["recommendation"], alert_level)

            except FileNotFoundError:
                alert_banner(
                    "⚠️ No trained model found. Please train the model first by running "
                    "`python -c \"from src.utils import load_config; from src.feature_engineering import run_feature_engineering; from src.preprocessing import run_preprocessing; from src.train import run_training; import pandas as pd; cfg=load_config(); from src.utils import load_dataset; df=load_dataset(cfg); df_eng=run_feature_engineering(df, cfg); pp=run_preprocessing(df_eng, cfg); run_training(pp['X_train_proc'], pp['y_train'], pp['X_test_proc'], pp['y_test'], pp['feature_names'], cfg)\"`",
                    "warning",
                )
            except Exception as exc:
                alert_banner(f"❌ Prediction error: {exc}", "critical")


# ─────────────────────────────────────────────────────────────
# 8.  PAGE: MAINTENANCE SCHEDULE
# ─────────────────────────────────────────────────────────────

def page_maintenance(df_eng: pd.DataFrame, config: Dict[str, Any]) -> None:
    """Maintenance schedule with priority sorting and filters."""
    section_title("📅 Maintenance Schedule")

    if "Health_Status" not in df_eng.columns:
        alert_banner("⚠️ Health data not available.", "warning")
        return

    # ── Filters ───────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        status_filter = st.multiselect(
            "Filter by Health Status",
            ["Healthy", "Warning", "Critical", "Failure Imminent"],
            default=["Critical", "Failure Imminent"],
        )
    with c2:
        type_filter = st.multiselect(
            "Filter by Machine Type",
            df_eng["Type"].unique().tolist() if "Type" in df_eng.columns else [],
        )
    with c3:
        max_rul = st.slider("Max RUL (days)", 0.0, 1.0, 0.5) if "RUL_Days" in df_eng.columns else None

    df_filt = df_eng.copy()
    if status_filter:
        df_filt = df_filt[df_filt["Health_Status"].isin(status_filter)]
    if type_filter and "Type" in df_filt.columns:
        df_filt = df_filt[df_filt["Type"].isin(type_filter)]
    if max_rul is not None and "RUL_Days" in df_filt.columns:
        df_filt = df_filt[df_filt["RUL_Days"] <= max_rul]

    # ── Summary KPIs ─────────────────────────────────────────
    cr1, cr2, cr3 = st.columns(3)
    with cr1: kpi_card("Machines Requiring Attention", len(df_filt), "", DANGER,  "🔧")
    with cr2:
        pct = len(df_filt)/len(df_eng)*100 if len(df_eng) else 0
        kpi_card("As % of Fleet", f"{pct:.1f}%", "", WARNING, "📊")
    with cr3:
        n_imm = (df_filt.get("Health_Status","") == "Failure Imminent").sum()
        kpi_card("Immediate Actions", n_imm, "", DANGER, "🚨")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Schedule Table ────────────────────────────────────────
    df_sched = maintenance_schedule_table(df_filt)
    st.dataframe(df_sched, use_container_width=True, height=400)

    # ── Download ──────────────────────────────────────────────
    csv = df_sched.to_csv(index=False)
    st.download_button(
        "⬇️ Download Maintenance Schedule (CSV)",
        data=csv,
        file_name=f"maintenance_schedule_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )

    # ── Timeline chart ────────────────────────────────────────
    if "RUL_Days" in df_filt.columns and len(df_filt):
        st.divider()
        section_title("📅 Maintenance Timeline")
        today = datetime.now()
        df_timeline = df_filt.head(50).copy()
        df_timeline["Maintenance_Date"] = df_timeline["RUL_Days"].apply(
            lambda d: (today + timedelta(days=d)).strftime("%Y-%m-%d")
        )
        colour_map = {"Healthy": SUCCESS, "Warning": WARNING, "Critical": "#FF6B35", "Failure Imminent": DANGER}
        fig_tl = px.scatter(
            df_timeline,
            x="Maintenance_Date",
            y=df_timeline.index,
            color="Health_Status",
            color_discrete_map=colour_map,
            size="Failure_Probability" if "Failure_Probability" in df_timeline.columns else None,
            template="plotly_dark",
            title="Scheduled Maintenance Dates (next 50 machines)",
        )
        fig_tl.update_layout(**PLOTLY_TEMPLATE["layout"], height=400)
        st.plotly_chart(fig_tl, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 9.  PAGE: COST ANALYSIS
# ─────────────────────────────────────────────────────────────

def page_cost(
    y_true: Optional[np.ndarray],
    y_pred: Optional[np.ndarray],
    config: Dict[str, Any],
) -> None:
    """Cost savings ROI analysis."""
    section_title("💰 Cost-Savings Analysis")

    if y_true is None or y_pred is None:
        alert_banner("⚠️ Model predictions not available. Train the model first.", "warning")
        return

    cost_data = cost_savings_analysis(y_true, y_pred, config)

    # ── KPIs ─────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Failures Caught",    cost_data["failures_caught"],              "", SUCCESS, "✅")
    with c2: kpi_card("Failures Missed",    cost_data["failures_missed"],              "", DANGER,  "❌")
    with c3: kpi_card("Total Savings",      f"${cost_data['cost_savings']:,}",         "", SUCCESS, "💵")
    with c4: kpi_card("Annual Savings",     f"${cost_data['annual_savings']:,}",       "", ACCENT,  "📈")

    st.markdown("<br>", unsafe_allow_html=True)

    c5, c6 = st.columns(2)
    with c5: kpi_card("Savings %",          f"{cost_data['savings_pct']:.1f}%",        "", ACCENT2, "💹")
    with c6: kpi_card("Downtime Reduction", f"{cost_data['downtime_reduction_pct']:.1f}%", "", SUCCESS, "⏱️")

    st.divider()

    # ── Charts ───────────────────────────────────────────────
    fig_pie, fig_bar = cost_savings_charts(cost_data)
    cc1, cc2 = st.columns(2)
    with cc1: st.plotly_chart(fig_pie, use_container_width=True)
    with cc2: st.plotly_chart(fig_bar, use_container_width=True)

    # ── Assumptions ──────────────────────────────────────────
    st.divider()
    section_title("📋 Cost Assumptions")
    ca = config["cost_analysis"]
    assumptions_df = pd.DataFrame({
        "Parameter": list(ca.keys()),
        "Value":     list(ca.values()),
    })
    st.dataframe(assumptions_df, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 10.  PAGE: MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────

def page_model_performance(artifacts: Dict[str, Any], config: Dict[str, Any]) -> None:
    """Model comparison, ROC, PR, confusion matrix, feature importance."""
    section_title("🏆 Model Performance")

    if not artifacts.get("trained"):
        alert_banner("⚠️ No trained model found. Training on first load…", "warning")
        return

    results       = artifacts.get("results", [])
    comparison_df = artifacts.get("comparison_df")
    best_model    = artifacts.get("best_model")
    best_name     = artifacts.get("best_name", "Best Model")
    feat_imp      = artifacts.get("feature_importance")
    X_test_proc   = artifacts.get("X_test_proc")
    y_test        = artifacts.get("y_test")
    feature_names = artifacts.get("feature_names", [])

    # ── Best model banner ─────────────────────────────────────
    alert_banner(f"🏆 Best Model: {best_name}", "success")
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Comparison table ──────────────────────────────────────
    if comparison_df is not None:
        section_title("📋 All Models Comparison")
        st.dataframe(comparison_df.style.background_gradient(
            subset=["F1 Score", "ROC AUC"], cmap="Blues"
        ), use_container_width=True)

    # ── Tabs for detailed charts ──────────────────────────────
    tab_roc, tab_pr, tab_cm, tab_fi, tab_radar = st.tabs([
        "ROC Curve", "PR Curve", "Confusion Matrix",
        "Feature Importance", "Model Radar",
    ])

    if best_model is not None and X_test_proc is not None and y_test is not None:
        y_pred  = best_model.predict(X_test_proc)
        y_proba = best_model.predict_proba(X_test_proc)[:, 1]

        # ROC
        roc_data = compute_roc_curve(y_test, y_proba)
        with tab_roc:
            st.plotly_chart(
                roc_curve_chart(roc_data["fpr"], roc_data["tpr"], roc_data["auc_score"]),
                use_container_width=True,
            )

        # PR
        pr_data = compute_pr_curve(y_test, y_proba)
        with tab_pr:
            st.plotly_chart(
                pr_curve_chart(pr_data["precision"], pr_data["recall"], pr_data["average_precision"]),
                use_container_width=True,
            )

        # CM
        eval_data = full_classification_report(y_test, y_pred)
        with tab_cm:
            col_raw, col_norm = st.columns(2)
            with col_raw:
                st.plotly_chart(
                    confusion_matrix_chart(eval_data["conf_matrix"], False),
                    use_container_width=True,
                )
            with col_norm:
                st.plotly_chart(
                    confusion_matrix_chart(eval_data["conf_matrix_norm"], True),
                    use_container_width=True,
                )
            st.text(eval_data["report_str"])

    with tab_fi:
        if feat_imp is not None:
            n_top = st.slider("Top N features", 5, min(30, len(feat_imp)), 20, key="fi_n")
            st.plotly_chart(
                feature_importance_chart(feat_imp, n_top),
                use_container_width=True,
            )
        else:
            alert_banner("Feature importance not available for this model.", "info")

    with tab_radar:
        if comparison_df is not None:
            st.plotly_chart(
                model_comparison_radar(comparison_df),
                use_container_width=True,
            )


# ─────────────────────────────────────────────────────────────
# 11.  PAGE: EXPLAINABLE AI
# ─────────────────────────────────────────────────────────────

def page_xai(artifacts: Dict[str, Any], config: Dict[str, Any]) -> None:
    """SHAP global + local explanations."""
    section_title("🧠 Explainable AI (SHAP)")

    try:
        import shap
        shap_available = True
    except ImportError:
        shap_available = False

    if not shap_available:
        alert_banner("⚠️ SHAP not installed. Run: pip install shap", "warning")
        return

    if not artifacts.get("trained"):
        alert_banner("⚠️ Train model first.", "warning")
        return

    best_model    = artifacts.get("best_model")
    X_test_proc   = artifacts.get("X_test_proc")
    feature_names = artifacts.get("feature_names", [])

    if best_model is None or X_test_proc is None:
        alert_banner("⚠️ Model or test data not loaded.", "warning")
        return

    with st.spinner("🔬 Computing SHAP values (this may take a moment)…"):
        shap_data = compute_shap_values(
            best_model, X_test_proc, feature_names, max_samples=100
        )

    if shap_data is None:
        alert_banner("⚠️ SHAP computation failed.", "critical")
        return

    alert_banner("✅ SHAP values computed successfully!", "success")
    st.markdown("<br>", unsafe_allow_html=True)

    tab_global, tab_local = st.tabs(["🌍 Global Importance", "🔍 Local Explanation"])

    with tab_global:
        section_title("🌍 Global Feature Importance (SHAP Beeswarm)")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 7))
        fig.patch.set_facecolor("#0E1117")
        shap.summary_plot(
            shap_data["shap_values"],
            shap_data["X_sample"],
            feature_names=shap_data["feature_names"],
            show=False,
            plot_type="dot",
        )
        st.pyplot(fig)
        plt.close()

    with tab_local:
        section_title("🔍 Local Explanation (Single Prediction)")
        row_idx = st.slider("Select sample row", 0, len(shap_data["X_sample"]) - 1, 0)

        from src.evaluation import shap_waterfall_figure
        fig_wf = shap_waterfall_figure(shap_data, row_idx)
        if fig_wf:
            st.pyplot(fig_wf)
        else:
            # Fallback: bar chart of SHAP values
            sv_row = shap_data["shap_values"][row_idx]
            df_shap = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Value": sv_row,
            }).sort_values("SHAP Value", key=abs, ascending=False).head(15)
            fig_bar = px.bar(
                df_shap, x="SHAP Value", y="Feature",
                orientation="h", color="SHAP Value",
                color_continuous_scale="RdBu_r",
                template="plotly_dark",
                title=f"SHAP Values for Sample {row_idx}",
            )
            fig_bar.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig_bar, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 12.  PAGE: PREDICTION HISTORY
# ─────────────────────────────────────────────────────────────

def page_history() -> None:
    """Browse and export past predictions."""
    section_title("📜 Prediction History")

    history = load_prediction_history()

    if not history:
        alert_banner("ℹ️ No predictions recorded yet. Use the Failure Prediction page.", "info")
        return

    df_hist = pd.DataFrame(history)

    kpi_card("Total Predictions", len(df_hist), "", ACCENT, "📋")
    st.markdown("<br>", unsafe_allow_html=True)

    # Display columns
    display_cols = [c for c in ["timestamp", "prediction", "probability",
                                "risk_label", "health_pct", "rul_days",
                                "recommendation"] if c in df_hist.columns]
    st.dataframe(df_hist[display_cols], use_container_width=True)

    csv = df_hist.to_csv(index=False)
    st.download_button(
        "⬇️ Download Prediction History (CSV)",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    if st.button("🗑️ Clear History"):
        from src.predict import clear_prediction_history
        clear_prediction_history()
        st.success("History cleared!")
        st.rerun()


# ─────────────────────────────────────────────────────────────
# 13.  PAGE: ABOUT
# ─────────────────────────────────────────────────────────────

def page_about() -> None:
    """Project info, tech stack, team."""
    section_title("ℹ️ About This Project")

    st.markdown(
        """
        <div style="background:rgba(30,34,45,0.85);border:1px solid rgba(0,212,255,0.15);
                    border-radius:16px;padding:32px;backdrop-filter:blur(12px);">

        <h2 style="color:#00D4FF;font-family:'Orbitron',sans-serif;">
            ⚙️ Predictive Maintenance System
        </h2>

        <p style="color:#E0E6F0;line-height:1.8;">
            An industry-grade, AI-powered predictive maintenance platform built on the
            <b>AI4I 2020 Predictive Maintenance Dataset</b>. The system uses advanced
            machine learning to predict machine failures before they occur, enabling
            proactive maintenance and significant cost savings.
        </p>

        <hr style="border-color:rgba(0,212,255,0.15);">

        <h3 style="color:#7B61FF;">🧠 ML Models</h3>
        <p style="color:#E0E6F0;">
            Logistic Regression · Decision Tree · Random Forest · Gradient Boosting ·
            XGBoost · LightGBM · CatBoost · SVM · KNN · Extra Trees
        </p>

        <h3 style="color:#7B61FF;">🔬 Features Engineered</h3>
        <p style="color:#E0E6F0;">
            Temp Difference · Rotational Stress Index · Power Usage Score · Wear Index ·
            Process Load · Thermal Efficiency · Mechanical Load · Normalized Torque ·
            Operational Stress Score · Machine Health Score · Rolling Averages ·
            Interaction Features · Polynomial Features
        </p>

        <h3 style="color:#7B61FF;">🛠️ Tech Stack</h3>
        <p style="color:#E0E6F0;">
            Python 3.11+ · Streamlit · scikit-learn · XGBoost · LightGBM · CatBoost ·
            SHAP · Plotly · Pandas · NumPy · imbalanced-learn · loguru · fpdf2
        </p>

        <h3 style="color:#7B61FF;">📁 Dataset</h3>
        <p style="color:#E0E6F0;">
            AI4I 2020 Predictive Maintenance Dataset<br>
            Source: UCI Machine Learning Repository<br>
            Records: 10,000 · Features: 14 · Target: Machine failure (binary)
        </p>

        <hr style="border-color:rgba(0,212,255,0.15);">
        <p style="color:#8B9AB0;font-size:0.85rem;text-align:center;">
            Built with ❤️ by the ML Engineering Team · v1.0.0
        </p>

        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# 14.  MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main() -> None:
    """Main application entry point."""

    # ── Load config ───────────────────────────────────────────
    config = get_config()
    setup_logging(config)

    # ── Sidebar ───────────────────────────────────────────────
    page = render_sidebar(config)

    # ── Load data (cached) ────────────────────────────────────
    with st.spinner("📂 Loading dataset…"):
        try:
            df_raw = get_raw_data(config)
        except Exception as exc:
            st.error(f"❌ Could not load dataset: {exc}")
            st.info(
                "Please ensure the dataset is in the configured directory:\n\n"
                f"`{config['dataset']['data_dir']}`"
            )
            st.stop()

    # ── Feature engineering (cached) ─────────────────────────
    with st.spinner("🧬 Running feature engineering…"):
        df_eng = get_engineered_data(df_raw, config)

    # ── Train / load model (cached) ──────────────────────────
    artifacts: Dict[str, Any] = {}
    if page in ("model", "xai", "cost", "prediction"):
        with st.spinner("🤖 Loading / training model…"):
            try:
                artifacts = get_trained_artifacts(config)
            except Exception as exc:
                alert_banner(f"⚠️ Training skipped: {exc}", "warning")

    # ── Route to page ─────────────────────────────────────────
    if page == "home":
        page_home(df_eng, config)

    elif page == "dataset":
        page_dataset(df_raw, config)

    elif page == "eda":
        page_eda(df_raw, df_eng, config)

    elif page == "health":
        page_machine_health(df_eng, config)

    elif page == "prediction":
        page_prediction(config)

    elif page == "schedule":
        page_maintenance(df_eng, config)

    elif page == "cost":
        y_true = artifacts.get("y_test")
        y_pred = None
        if artifacts.get("best_model") is not None and artifacts.get("X_test_proc") is not None:
            y_pred = artifacts["best_model"].predict(artifacts["X_test_proc"])
        page_cost(y_true, y_pred, config)

    elif page == "model":
        page_model_performance(artifacts, config)

    elif page == "xai":
        page_xai(artifacts, config)

    elif page == "history":
        page_history()

    elif page == "about":
        page_about()


if __name__ == "__main__":
    main()
