"""
============================================================
app.py  ─  OPTIMIZED for fast startup & deployment
Predictive Maintenance System — Main Streamlit Application
============================================================

PERFORMANCE FIXES vs v1:
  ✅ NO auto-training on startup (was blocking 5-10 min)
  ✅ ML imports are lazy (only loaded when needed)
  ✅ Dataset loaded with spinner, not blocking render
  ✅ Model training triggered by user button click
  ✅ SHAP computed on-demand, not at page load
  ✅ Heavy models (CatBoost, XGBoost) skipped if not trained
  ✅ st.cache_data / st.cache_resource used correctly
  ✅ Startup shows dashboard immediately with dummy KPIs

Run with:
    streamlit run app.py
============================================================
"""

from __future__ import annotations

import sys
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
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 0.  PAGE CONFIG  (must be FIRST Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚙️ Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# 1.  LAZY IMPORTS  (heavy ML libs loaded only when needed)
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _import_src():
    """Import all heavy src modules once and cache."""
    from src.utils import (
        load_config, setup_logging, load_dataset,
        class_distribution, detect_outliers_iqr,
        risk_level, health_label, maintenance_recommendation,
        PROJECT_ROOT,
    )
    from src.feature_engineering import run_feature_engineering, estimate_rul
    from src.preprocessing import run_preprocessing
    from src.train import run_training
    from src.predict import (
        predict_single, save_prediction,
        load_prediction_history, clear_prediction_history,
        load_inference_artifacts,
    )
    from src.evaluation import (
        full_classification_report, compute_roc_curve,
        compute_pr_curve, compute_shap_values,
        cost_savings_analysis, generate_pdf_report,
    )
    return dict(
        load_config=load_config, setup_logging=setup_logging,
        load_dataset=load_dataset, class_distribution=class_distribution,
        detect_outliers_iqr=detect_outliers_iqr, risk_level=risk_level,
        health_label=health_label,
        maintenance_recommendation=maintenance_recommendation,
        PROJECT_ROOT=PROJECT_ROOT, run_feature_engineering=run_feature_engineering,
        estimate_rul=estimate_rul, run_preprocessing=run_preprocessing,
        run_training=run_training, predict_single=predict_single,
        save_prediction=save_prediction,
        load_prediction_history=load_prediction_history,
        clear_prediction_history=clear_prediction_history,
        load_inference_artifacts=load_inference_artifacts,
        full_classification_report=full_classification_report,
        compute_roc_curve=compute_roc_curve, compute_pr_curve=compute_pr_curve,
        compute_shap_values=compute_shap_values,
        cost_savings_analysis=cost_savings_analysis,
        generate_pdf_report=generate_pdf_report,
    )


@st.cache_resource(show_spinner=False)
def _import_components():
    from dashboard.components import (
        inject_global_css, kpi_card, gauge_chart,
        confusion_matrix_chart, roc_curve_chart, pr_curve_chart,
        feature_importance_chart, model_comparison_radar,
        maintenance_schedule_table, alert_banner,
        cost_savings_charts, section_title,
        DARK_BG, ACCENT, ACCENT2, SUCCESS, WARNING, DANGER, MUTED,
        PLOTLY_TEMPLATE,
    )
    return dict(
        inject_global_css=inject_global_css, kpi_card=kpi_card,
        gauge_chart=gauge_chart, confusion_matrix_chart=confusion_matrix_chart,
        roc_curve_chart=roc_curve_chart, pr_curve_chart=pr_curve_chart,
        feature_importance_chart=feature_importance_chart,
        model_comparison_radar=model_comparison_radar,
        maintenance_schedule_table=maintenance_schedule_table,
        alert_banner=alert_banner, cost_savings_charts=cost_savings_charts,
        section_title=section_title,
        DARK_BG=DARK_BG, ACCENT=ACCENT, ACCENT2=ACCENT2,
        SUCCESS=SUCCESS, WARNING=WARNING, DANGER=DANGER,
        MUTED=MUTED, PLOTLY_TEMPLATE=PLOTLY_TEMPLATE,
    )


# Load components immediately (lightweight CSS/Plotly — fast)
_C = _import_components()
_C["inject_global_css"]()

# Colour constants (needed everywhere)
ACCENT   = _C["ACCENT"]
ACCENT2  = _C["ACCENT2"]
SUCCESS  = _C["SUCCESS"]
WARNING  = _C["WARNING"]
DANGER   = _C["DANGER"]
DARK_BG  = _C["DARK_BG"]
MUTED    = _C["MUTED"]
PLOTLY_TEMPLATE = _C["PLOTLY_TEMPLATE"]


# ─────────────────────────────────────────────────────────────
# 2.  CONFIG & DATA  (cached, fast-fail with user message)
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_config() -> Dict[str, Any]:
    src = _import_src()
    return src["load_config"]()


@st.cache_data(show_spinner=False)
def get_raw_data(_config: Dict[str, Any]) -> Optional[pd.DataFrame]:
    """Load raw dataset — returns None on failure (no crash)."""
    try:
        src = _import_src()
        return src["load_dataset"](_config)
    except Exception as exc:
        return None


@st.cache_data(show_spinner=False)
def get_engineered_data(
    _df_raw: pd.DataFrame,
    _config: Dict[str, Any],
) -> pd.DataFrame:
    """Feature engineering + RUL — cached after first run."""
    src = _import_src()
    df_eng = src["run_feature_engineering"](_df_raw.copy(), _config)
    df_rul = src["estimate_rul"](df_eng, _config)
    return df_rul


# ─────────────────────────────────────────────────────────────
# 3.  MODEL STATE  (stored in session so training persists)
# ─────────────────────────────────────────────────────────────

def _init_session() -> None:
    """Initialise session-state keys on first load."""
    defaults = {
        "model_trained":    False,
        "training_results": None,
        "X_test_proc":      None,
        "y_test":           None,
        "feature_names":    [],
        "best_model":       None,
        "best_name":        "",
        "comparison_df":    None,
        "feature_importance": None,
        "preprocessor":     None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _load_or_train(config: Dict[str, Any], df_eng: pd.DataFrame) -> bool:
    """
    Attempt to load pre-trained model from disk.
    Returns True if a model was found, False if training is needed.
    """
    src = _import_src()
    mp  = config["model_paths"]
    model_path = src["PROJECT_ROOT"] / mp["best_model"]

    if model_path.exists():
        try:
            arts = src["load_inference_artifacts"](config)
            st.session_state["best_model"]    = arts["model"]
            st.session_state["preprocessor"]  = arts["preprocessor"]
            st.session_state["feature_names"] = arts["feature_names"]

            import joblib
            mp_metrics = src["PROJECT_ROOT"] / mp["model_metrics"]
            if mp_metrics.exists():
                results = joblib.load(mp_metrics)
                st.session_state["training_results"] = results

                rows = [{
                    "Model": r["name"], "Accuracy": r["accuracy"],
                    "Precision": r["precision"], "Recall": r["recall"],
                    "F1 Score": r["f1"], "ROC AUC": r["roc_auc"],
                    "CV F1 Mean": r["cv_mean"], "Train (s)": r["train_time_s"],
                } for r in results]
                # FIX Bug 1: _pd was never defined; the correct alias is pd (imported at top)
                st.session_state["comparison_df"] = pd.DataFrame(rows).sort_values(
                    "F1 Score", ascending=False
                ).reset_index(drop=True)
                best = max(results, key=lambda r: r["f1"])
                st.session_state["best_name"] = best["name"]

                from src.train import get_feature_importance
                fi = get_feature_importance(
                    st.session_state["best_model"],
                    st.session_state["feature_names"],
                )
                st.session_state["feature_importance"] = fi

            st.session_state["model_trained"] = True
            return True
        except Exception:
            pass
    return False


# ─────────────────────────────────────────────────────────────
# 4.  SIDEBAR
# ─────────────────────────────────────────────────────────────

def render_sidebar(config: Dict[str, Any], data_ok: bool) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center;padding:16px 0 8px;">
                <div style="font-size:3rem;">⚙️</div>
                <div style="font-family:'Orbitron',sans-serif;font-size:1.05rem;
                            font-weight:900;
                            background:linear-gradient(90deg,#00D4FF,#7B61FF);
                            -webkit-background-clip:text;
                            -webkit-text-fill-color:transparent;">
                    PRED-MAINT AI
                </div>
                <div style="color:#8B9AB0;font-size:0.72rem;margin-top:4px;">
                    v1.0.0 · AI4I 2020
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Status pills
        data_pill  = "🟢 Data Loaded" if data_ok else "🔴 No Data"
        model_pill = "🟢 Model Ready" if st.session_state["model_trained"] else "🟡 Not Trained"
        st.markdown(
            f"<div style='font-size:0.75rem;color:#8B9AB0;text-align:center;'>"
            f"{data_pill} &nbsp;|&nbsp; {model_pill}</div>",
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
        choice = st.radio("Navigation", list(pages.keys()), label_visibility="collapsed")

        st.divider()
        st.markdown(
            f"<div style='color:#8B9AB0;font-size:0.70rem;text-align:center;'>"
            f"Updated: {datetime.now().strftime('%d %b %Y %H:%M')}</div>",
            unsafe_allow_html=True,
        )

    return pages[choice]


# ─────────────────────────────────────────────────────────────
# 5.  TRAINING PANEL  (shown only when model is not trained)
# ─────────────────────────────────────────────────────────────

def _training_panel(config: Dict[str, Any], df_eng: pd.DataFrame) -> None:
    """Render training trigger card."""
    _C["alert_banner"](
        "🤖 No trained model detected. Click **Train Model** below to start. "
        "This runs once and saves the model — next load will be instant.",
        "warning",
    )
    st.markdown("<br>", unsafe_allow_html=True)

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        quick_mode = st.checkbox(
            "⚡ Quick Mode (3 models only, ~1 min)",
            value=True,
            help="Uses RandomForest, XGBoost, LightGBM for fast training.",
        )
        if st.button("🚀 Train Model Now", use_container_width=True):
            _run_training(config, df_eng, quick_mode)
    with col_info:
        st.markdown(
            """
            <div style="background:rgba(0,212,255,0.07);border:1px solid rgba(0,212,255,0.2);
                        border-radius:12px;padding:16px;">
            <b style="color:#00D4FF;">Training Details</b><br><br>
            <span style="color:#E0E6F0;">
            • Full Mode: 10 models · ~5-10 min<br>
            • Quick Mode: 3 models · ~60-90 sec<br>
            • Model auto-saved after training<br>
            • Next app load will skip training<br>
            </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _run_training(
    config: Dict[str, Any],
    df_eng: pd.DataFrame,
    quick_mode: bool,
) -> None:
    """Execute training with live progress updates."""
    src = _import_src()

    if quick_mode:
        config = dict(config)
        config["training"] = dict(config["training"])
        config["training"]["models"] = ["RandomForest", "XGBoost", "LightGBM"]

    progress_bar = st.progress(0, text="🔄 Preprocessing data…")

    try:
        # Step 1: Preprocess
        pp_out = src["run_preprocessing"](df_eng, config, save_pipeline=True)
        progress_bar.progress(30, text="✅ Preprocessing done · Training models…")

        # Step 2: Train
        train_out = src["run_training"](
            pp_out["X_train_proc"], pp_out["y_train"],
            pp_out["X_test_proc"],  pp_out["y_test"],
            pp_out["feature_names"], config, save_models=True,
        )
        progress_bar.progress(90, text="✅ Training done · Saving artifacts…")

        # Save to session state
        from src.train import get_feature_importance
        fi = get_feature_importance(
            train_out["best_result"]["model"],
            pp_out["feature_names"],
        )

        st.session_state["model_trained"]      = True
        st.session_state["training_results"]   = train_out["results"]
        st.session_state["X_test_proc"]        = pp_out["X_test_proc"]
        st.session_state["y_test"]             = pp_out["y_test"]
        st.session_state["feature_names"]      = pp_out["feature_names"]
        st.session_state["best_model"]         = train_out["best_result"]["model"]
        st.session_state["best_name"]          = train_out["best_result"]["name"]
        st.session_state["comparison_df"]      = train_out["comparison_df"]
        st.session_state["feature_importance"] = fi
        st.session_state["preprocessor"]       = pp_out["preprocessor"]

        progress_bar.progress(100, text="🎉 Training complete!")
        st.success(
            f"✅ **Best Model: {train_out['best_result']['name']}** — "
            f"F1={train_out['best_result']['f1']:.4f}  "
            f"AUC={train_out['best_result']['roc_auc']:.4f}"
        )
        st.balloons()
        st.rerun()

    except Exception as exc:
        progress_bar.empty()
        st.error(f"❌ Training failed: {exc}")


# ─────────────────────────────────────────────────────────────
# 6.  PAGE: HOME
# ─────────────────────────────────────────────────────────────

def page_home(df_eng: pd.DataFrame, config: Dict[str, Any]) -> None:
    st.markdown(
        """
        <div style="text-align:center;padding:28px 0 12px;">
            <h1 style="font-family:'Orbitron',sans-serif;font-size:2.4rem;
                       font-weight:900;
                       background:linear-gradient(135deg,#00D4FF,#7B61FF,#FF6B35);
                       -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                ⚙️ PREDICTIVE MAINTENANCE SYSTEM
            </h1>
            <p style="color:#8B9AB0;font-size:1rem;">
                AI-Powered Machine Health Intelligence · Real-Time Failure Prevention
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    target   = config["dataset"]["target_column"]
    total    = len(df_eng)
    failures = int(df_eng[target].sum()) if target in df_eng.columns else 0
    healthy  = total - failures
    fail_pct = failures / total * 100 if total else 0
    critical = int(
        (df_eng.get("Health_Status", pd.Series()) == "Critical").sum() +
        (df_eng.get("Health_Status", pd.Series()) == "Failure Imminent").sum()
    )
    avg_h = float(df_eng["Health_Pct"].mean()) if "Health_Pct" in df_eng.columns else 75.0

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: _C["kpi_card"]("Total Records",    f"{total:,}",        "Machine readings",          ACCENT,  "📋")
    with c2: _C["kpi_card"]("Total Failures",   f"{failures:,}",     f"{fail_pct:.1f}% rate",     DANGER,  "💥")
    with c3: _C["kpi_card"]("Healthy Machines", f"{healthy:,}",      f"{100-fail_pct:.1f}% safe", SUCCESS, "✅")
    with c4: _C["kpi_card"]("Critical Alerts",  f"{critical:,}",     "Need attention",            WARNING, "🚨")
    with c5: _C["kpi_card"]("Avg Health",       f"{avg_h:.1f}%",     "System-wide",               ACCENT2, "💗")

    st.markdown("<br>", unsafe_allow_html=True)

    col_g, col_c = st.columns([1, 2])
    with col_g:
        _C["section_title"]("🩺 System Health")
        st.plotly_chart(_C["gauge_chart"](avg_h, "Overall Health"), use_container_width=True)
        lvl = "success" if avg_h >= 75 else ("warning" if avg_h >= 50 else "critical")
        h_lbl, _ = _import_src()["health_label"](avg_h)
        _C["alert_banner"](f"System Status: {h_lbl}", lvl)

    with col_c:
        _C["section_title"]("📈 Failures by Machine Type")
        if "Type" in df_eng.columns and target in df_eng.columns:
            df_t = df_eng.groupby(["Type", target]).size().reset_index(name="Count")
            df_t[target] = df_t[target].map({0: "Normal", 1: "Failure"})
            fig = px.bar(df_t, x="Type", y="Count", color=target, barmode="group",
                         color_discrete_map={"Normal": SUCCESS, "Failure": DANGER},
                         template="plotly_dark")
            fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=350)
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    c_pie, c_hist = st.columns(2)

    with c_pie:
        _C["section_title"]("🥧 Health Status Breakdown")
        if "Health_Status" in df_eng.columns:
            sc = df_eng["Health_Status"].value_counts()
            cmap = {"Healthy": SUCCESS, "Warning": WARNING,
                    "Critical": "#FF6B35", "Failure Imminent": DANGER}
            fig_p = go.Figure(go.Pie(
                labels=sc.index, values=sc.values, hole=0.5,
                marker={"colors": [cmap.get(s, MUTED) for s in sc.index]},
            ))
            fig_p.update_layout(**PLOTLY_TEMPLATE["layout"], height=340)
            st.plotly_chart(fig_p, use_container_width=True)

    with c_hist:
        _C["section_title"]("📊 Health Score Distribution")
        if "Health_Pct" in df_eng.columns:
            fig_h = px.histogram(df_eng, x="Health_Pct", nbins=50,
                                 color_discrete_sequence=[ACCENT],
                                 template="plotly_dark")
            fig_h.update_layout(**PLOTLY_TEMPLATE["layout"], height=340)
            st.plotly_chart(fig_h, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 7.  PAGE: DATASET OVERVIEW
# ─────────────────────────────────────────────────────────────

def page_dataset(df_raw: pd.DataFrame, config: Dict[str, Any]) -> None:
    _C["section_title"]("📊 Dataset Overview")
    src = _import_src()

    t1, t2, t3, t4 = st.tabs(["Schema", "Missing Values", "Class Distribution", "Sample"])

    with t1:
        c1, c2, c3 = st.columns(3)
        with c1: _C["kpi_card"]("Rows",    f"{df_raw.shape[0]:,}", "", ACCENT,  "📏")
        with c2: _C["kpi_card"]("Columns", f"{df_raw.shape[1]}",   "", ACCENT2, "📐")
        with c3: _C["kpi_card"]("Memory",  f"{df_raw.memory_usage(deep=True).sum()/1e6:.2f} MB", "", SUCCESS, "💾")
        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "Column":      df_raw.columns,
            "DType":       df_raw.dtypes.astype(str).values,
            "Non-Null":    df_raw.notna().sum().values,
            "Null Count":  df_raw.isna().sum().values,
            "Unique":      df_raw.nunique().values,
        }), use_container_width=True)

    with t2:
        nc = df_raw.isna().sum()
        np_ = (nc / len(df_raw) * 100).round(2)
        miss = pd.DataFrame({"Column": nc.index, "Missing": nc.values, "Pct": np_.values})
        miss = miss[miss["Missing"] > 0]
        if miss.empty:
            _C["alert_banner"]("✅ No missing values!", "success")
        else:
            fig = px.bar(miss, x="Column", y="Pct", color_discrete_sequence=[DANGER])
            fig.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig, use_container_width=True)

    with t3:
        tgt = config["dataset"]["target_column"]
        if tgt in df_raw.columns:
            dist = src["class_distribution"](df_raw[tgt])
            dist["Class"] = dist["Class"].map({0: "Normal (0)", 1: "Failure (1)"})
            c1, c2 = st.columns(2)
            with c1:
                fig = px.pie(dist, values="Count", names="Class", hole=0.45,
                             color_discrete_sequence=[SUCCESS, DANGER], title="Class Distribution")
                fig.update_layout(**PLOTLY_TEMPLATE["layout"])
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.dataframe(dist, use_container_width=True)
                ratio = dist["Count"].max() / dist["Count"].min()
                _C["alert_banner"](f"⚠️ Imbalance Ratio: {ratio:.1f}:1 (SMOTE applied)", "warning")

    with t4:
        n = st.slider("Rows to preview", 5, 100, 20)
        st.dataframe(df_raw.head(n), use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 8.  PAGE: EDA
# ─────────────────────────────────────────────────────────────

def page_eda(df_raw: pd.DataFrame, df_eng: pd.DataFrame, config: Dict[str, Any]) -> None:
    _C["section_title"]("🔍 Exploratory Data Analysis")
    src     = _import_src()
    target  = config["dataset"]["target_column"]
    num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()

    t_corr, t_dist, t_box, t_scat, t_out, t_feat = st.tabs([
        "Correlation", "Distributions", "Boxplots",
        "Scatter", "Outliers", "Engineered Features",
    ])

    with t_corr:
        corr = df_raw[num_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, template="plotly_dark")
        fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=520)
        st.plotly_chart(fig, use_container_width=True)

    with t_dist:
        col = st.selectbox("Feature", num_cols, key="d_col")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df_raw, x=col, nbins=60, marginal="box",
                               color=target if target in df_raw.columns else None,
                               color_discrete_map={0: SUCCESS, 1: DANGER},
                               template="plotly_dark")
            fig.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.violin(df_raw, y=col, box=True, points="outliers",
                            x=target if target in df_raw.columns else None,
                            color=target if target in df_raw.columns else None,
                            color_discrete_map={0: SUCCESS, 1: DANGER},
                            template="plotly_dark")
            fig.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig, use_container_width=True)

    with t_box:
        colours = [ACCENT, ACCENT2, SUCCESS, WARNING, DANGER, "#FF6B35", "#00E5FF", "#FF9F43"]
        fig = go.Figure()
        for i, c in enumerate(num_cols[:8]):
            fig.add_trace(go.Box(y=df_raw[c], name=c,
                                 marker={"color": colours[i % len(colours)]}, boxmean=True))
        fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=480)
        st.plotly_chart(fig, use_container_width=True)

    with t_scat:
        nn = [c for c in num_cols if c != target]
        cx = st.selectbox("X", nn, 0, key="sx")
        cy = st.selectbox("Y", nn, 1, key="sy")
        fig = px.scatter(df_raw, x=cx, y=cy, opacity=0.6,
                         color=df_raw[target].map({0: "Normal", 1: "Failure"}) if target in df_raw.columns else None,
                         color_discrete_map={"Normal": SUCCESS, "Failure": DANGER},
                         template="plotly_dark")
        fig.update_layout(**PLOTLY_TEMPLATE["layout"])
        st.plotly_chart(fig, use_container_width=True)

    with t_out:
        oc = st.selectbox("Feature", num_cols, key="oc")
        mask = src["detect_outliers_iqr"](df_raw, oc)
        n_out = mask.sum()
        lvl = "warning" if n_out else "success"
        _C["alert_banner"](f"Found {n_out} outliers ({n_out/len(df_raw)*100:.2f}%) in '{oc}'", lvl)
        fig = px.box(df_raw, y=oc, points="all", color_discrete_sequence=[ACCENT],
                     template="plotly_dark")
        fig.update_layout(**PLOTLY_TEMPLATE["layout"])
        st.plotly_chart(fig, use_container_width=True)

    with t_feat:
        eng_cols = [c for c in ["Machine_Health_Score", "Operational_Stress_Score",
                                  "Rotational_Stress_Index", "Wear_Index",
                                  "Temp_Difference", "Power_Usage_Score"] if c in df_eng.columns]
        if eng_cols:
            sel = st.selectbox("Engineered feature", eng_cols, key="ef")
            fig = px.histogram(df_eng, x=sel, nbins=60, marginal="violin",
                               color=target if target in df_eng.columns else None,
                               color_discrete_map={0: SUCCESS, 1: DANGER},
                               template="plotly_dark")
            fig.update_layout(**PLOTLY_TEMPLATE["layout"])
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No engineered features found.")


# ─────────────────────────────────────────────────────────────
# 9.  PAGE: MACHINE HEALTH
# ─────────────────────────────────────────────────────────────

def page_machine_health(df_eng: pd.DataFrame, config: Dict[str, Any]) -> None:
    _C["section_title"]("⚙️ Machine Health Monitor")

    if "Health_Pct" not in df_eng.columns:
        _C["alert_banner"]("⚠️ Health data not available.", "warning")
        return

    avg_h  = df_eng["Health_Pct"].mean()
    avg_r  = df_eng["RUL_Days"].mean() if "RUL_Days" in df_eng.columns else 0
    n_crit = int((df_eng.get("Health_Status", pd.Series()) == "Critical").sum())
    n_fail = int((df_eng.get("Health_Status", pd.Series()) == "Failure Imminent").sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1: _C["kpi_card"]("Avg Health",       f"{avg_h:.1f}%",     "", ACCENT,  "💗")
    with c2: _C["kpi_card"]("Avg RUL",          f"{avg_r:.1f} days", "", ACCENT2, "⏳")
    with c3: _C["kpi_card"]("Critical",         f"{n_crit}",          "", WARNING, "⚠️")
    with c4: _C["kpi_card"]("Failure Imminent", f"{n_fail}",          "", DANGER,  "🚨")
    st.markdown("<br>", unsafe_allow_html=True)

    cg, ct = st.columns([1, 2])
    with cg:
        st.plotly_chart(_C["gauge_chart"](avg_h, "Fleet Health"), use_container_width=True)
    with ct:
        _C["section_title"]("⏳ RUL Distribution")
        fig = px.histogram(df_eng, x="RUL_Days", nbins=50,
                           color_discrete_sequence=[ACCENT2], template="plotly_dark")
        fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=290)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    if "Type" in df_eng.columns and "Health_Status" in df_eng.columns:
        _C["section_title"]("🏭 Health by Machine Type")
        pv = df_eng.groupby(["Type", "Health_Status"]).size().reset_index(name="Count")
        fig = px.bar(pv, x="Type", y="Count", color="Health_Status", barmode="stack",
                     color_discrete_map={"Healthy": SUCCESS, "Warning": WARNING,
                                          "Critical": "#FF6B35", "Failure Imminent": DANGER},
                     template="plotly_dark")
        fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    _C["section_title"]("🔧 Health vs Tool Wear")
    samp = df_eng.sample(min(2000, len(df_eng)))
    fig = px.scatter(samp, x="Tool wear [min]", y="Health_Pct",
                     color="Health_Status" if "Health_Status" in samp.columns else None,
                     color_discrete_map={"Healthy": SUCCESS, "Warning": WARNING,
                                          "Critical": "#FF6B35", "Failure Imminent": DANGER},
                     opacity=0.6, template="plotly_dark")
    fig.update_layout(**PLOTLY_TEMPLATE["layout"])
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 10.  PAGE: FAILURE PREDICTION
# ─────────────────────────────────────────────────────────────

def page_prediction(config: Dict[str, Any]) -> None:
    _C["section_title"]("🔮 Real-Time Failure Prediction")

    if not st.session_state["model_trained"]:
        _C["alert_banner"](
            "⚠️ No model trained yet. Go to **🏆 Model Performance** page and click **Train Model**.",
            "warning",
        )
        return

    _C["alert_banner"]("ℹ️ Enter sensor readings below for instant AI-powered failure prediction.", "info")
    st.markdown("<br>", unsafe_allow_html=True)

    with st.form("pred_form"):
        st.markdown("### 🛠️ Machine Parameters")
        c1, c2, c3 = st.columns(3)
        with c1:
            mtype    = st.selectbox("Machine Type", ["L", "M", "H"], help="L/M/H quality", key="pt")
            air_temp = st.number_input("Air Temp [K]", 290.0, 320.0, 300.0, 0.5)
        with c2:
            proc_temp = st.number_input("Process Temp [K]", 300.0, 320.0, 310.0, 0.5)
            rpm       = st.number_input("Rotational Speed [rpm]", 1000, 3000, 1500, 50)
        with c3:
            torque   = st.number_input("Torque [Nm]", 1.0, 100.0, 40.0, 1.0)
            tool_wear= st.number_input("Tool Wear [min]", 0, 300, 0, 5)
        submitted = st.form_submit_button("🔮 Predict Now", use_container_width=True)

    if submitted:
        inp = {
            "Type": mtype,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": proc_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }
        src = _import_src()
        with st.spinner("🤖 Running inference…"):
            try:
                result = src["predict_single"](inp, config)
                src["save_prediction"](result)

                st.divider()
                st.markdown("### 📊 Prediction Results")
                rc1, rc2, rc3, rc4 = st.columns(4)
                verdict = "⚠️ FAILURE" if result["prediction"] == 1 else "✅ NORMAL"
                vc = DANGER if result["prediction"] == 1 else SUCCESS
                with rc1: _C["kpi_card"]("Prediction",   verdict,                        "", vc,    "🔮")
                with rc2: _C["kpi_card"]("Failure Prob", f"{result['probability']*100:.1f}%", "", DANGER, "📊")
                with rc3: _C["kpi_card"]("Confidence",   f"{result['confidence']*100:.1f}%",  "", ACCENT, "🎯")
                with rc4: _C["kpi_card"]("Health Score", f"{result['health_pct']:.1f}%",       "", ACCENT2,"💗")
                st.markdown("<br>", unsafe_allow_html=True)

                cg, cr = st.columns([1, 2])
                with cg:
                    st.plotly_chart(_C["gauge_chart"](result["health_pct"], "Machine Health"),
                                    use_container_width=True)
                with cr:
                    st.markdown("### 🚦 Risk Assessment")
                    r_lbl, r_col = result["risk_label"], result["risk_colour"]
                    st.markdown(
                        f"""<div style="background:rgba(255,75,75,0.1);border:2px solid {r_col};
                        border-radius:12px;padding:20px;text-align:center;">
                        <div style="font-size:2.2rem;font-weight:900;color:{r_col};">{r_lbl}</div>
                        <div style="color:#E0E6F0;margin-top:8px;">
                        Estimated RUL: <b>{result['rul_days']:.1f} days</b></div></div>""",
                        unsafe_allow_html=True,
                    )
                    st.markdown("### 💡 Recommendation")
                    lvl = "critical" if result["probability"]>=0.5 else ("warning" if result["probability"]>=0.25 else "success")
                    _C["alert_banner"](result["recommendation"], lvl)
            except Exception as exc:
                _C["alert_banner"](f"❌ Prediction error: {exc}", "critical")


# ─────────────────────────────────────────────────────────────
# 11.  PAGE: MAINTENANCE SCHEDULE
# ─────────────────────────────────────────────────────────────

def page_maintenance(df_eng: pd.DataFrame, config: Dict[str, Any]) -> None:
    _C["section_title"]("📅 Maintenance Schedule")

    if "Health_Status" not in df_eng.columns:
        _C["alert_banner"]("⚠️ Health data not available.", "warning")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        sf = st.multiselect("Health Status",
                             ["Healthy", "Warning", "Critical", "Failure Imminent"],
                             default=["Critical", "Failure Imminent"])
    with c2:
        tf = st.multiselect("Machine Type",
                             sorted(df_eng["Type"].unique()) if "Type" in df_eng.columns else [])
    with c3:
        max_rul = st.slider("Max RUL (days)", 0.0, 1.0, 0.5) if "RUL_Days" in df_eng.columns else None

    df_f = df_eng.copy()
    if sf:             df_f = df_f[df_f["Health_Status"].isin(sf)]
    if tf and "Type" in df_f.columns: df_f = df_f[df_f["Type"].isin(tf)]
    if max_rul is not None and "RUL_Days" in df_f.columns:
        df_f = df_f[df_f["RUL_Days"] <= max_rul]

    cr1, cr2, cr3 = st.columns(3)
    with cr1: _C["kpi_card"]("Machines Needing Attention", len(df_f), "", DANGER,  "🔧")
    with cr2: _C["kpi_card"]("% of Fleet",f"{len(df_f)/len(df_eng)*100:.1f}%","", WARNING, "📊")
    with cr3:
        n_imm = int((df_f.get("Health_Status","") == "Failure Imminent").sum())
        _C["kpi_card"]("Immediate Actions", n_imm, "", DANGER, "🚨")
    st.markdown("<br>", unsafe_allow_html=True)

    df_sch = _C["maintenance_schedule_table"](df_f)
    st.dataframe(df_sch, use_container_width=True, height=380)
    st.download_button(
        "⬇️ Download CSV",
        df_sch.to_csv(index=False),
        f"maint_sched_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )


# ─────────────────────────────────────────────────────────────
# 12.  PAGE: COST ANALYSIS
# ─────────────────────────────────────────────────────────────

def page_cost(config: Dict[str, Any]) -> None:
    _C["section_title"]("💰 Cost-Savings Analysis")
    src = _import_src()

    y_test = st.session_state.get("y_test")
    model  = st.session_state.get("best_model")
    X_test = st.session_state.get("X_test_proc")

    if y_test is None or model is None or X_test is None:
        _C["alert_banner"]("⚠️ Train the model first to see cost analysis.", "warning")
        return

    y_pred    = model.predict(X_test)
    cost_data = src["cost_savings_analysis"](y_test, y_pred, config)

    c1, c2, c3, c4 = st.columns(4)
    with c1: _C["kpi_card"]("Failures Caught",  cost_data["failures_caught"],          "", SUCCESS, "✅")
    with c2: _C["kpi_card"]("Failures Missed",  cost_data["failures_missed"],           "", DANGER,  "❌")
    with c3: _C["kpi_card"]("Total Savings",    f"${cost_data['cost_savings']:,}",      "", SUCCESS, "💵")
    with c4: _C["kpi_card"]("Annual Savings",   f"${cost_data['annual_savings']:,}",    "", ACCENT,  "📈")
    st.markdown("<br>", unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    with c5: _C["kpi_card"]("Savings %",          f"{cost_data['savings_pct']:.1f}%",           "", ACCENT2, "💹")
    with c6: _C["kpi_card"]("Downtime Reduction", f"{cost_data['downtime_reduction_pct']:.1f}%", "", SUCCESS, "⏱️")
    st.divider()

    fig_p, fig_b = _C["cost_savings_charts"](cost_data)
    cc1, cc2 = st.columns(2)
    with cc1: st.plotly_chart(fig_p, use_container_width=True)
    with cc2: st.plotly_chart(fig_b, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 13.  PAGE: MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────

def page_model_performance(config: Dict[str, Any], df_eng: pd.DataFrame) -> None:
    _C["section_title"]("🏆 Model Performance")
    src = _import_src()

    if not st.session_state["model_trained"]:
        _training_panel(config, df_eng)
        return

    best_name   = st.session_state.get("best_name", "Model")
    comp_df     = st.session_state.get("comparison_df")
    feat_imp    = st.session_state.get("feature_importance")
    model       = st.session_state.get("best_model")
    X_test      = st.session_state.get("X_test_proc")
    y_test      = st.session_state.get("y_test")
    feat_names  = st.session_state.get("feature_names", [])

    _C["alert_banner"](f"🏆 Best Model: **{best_name}**", "success")
    st.markdown("<br>", unsafe_allow_html=True)

    if comp_df is not None:
        _C["section_title"]("📋 All Models Comparison")
        st.dataframe(comp_df, use_container_width=True)

    t_roc, t_pr, t_cm, t_fi, t_rad = st.tabs(
        ["ROC Curve", "PR Curve", "Confusion Matrix", "Feature Importance", "Radar"]
    )

    if model is not None and X_test is not None and y_test is not None:
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        roc = src["compute_roc_curve"](y_test, y_proba)
        with t_roc:
            st.plotly_chart(_C["roc_curve_chart"](roc["fpr"], roc["tpr"], roc["auc_score"]),
                            use_container_width=True)

        pr = src["compute_pr_curve"](y_test, y_proba)
        with t_pr:
            st.plotly_chart(_C["pr_curve_chart"](pr["precision"], pr["recall"], pr["average_precision"]),
                            use_container_width=True)

        ev = src["full_classification_report"](y_test, y_pred)
        with t_cm:
            cc1, cc2 = st.columns(2)
            with cc1: st.plotly_chart(_C["confusion_matrix_chart"](ev["conf_matrix"], False),
                                      use_container_width=True)
            with cc2: st.plotly_chart(_C["confusion_matrix_chart"](ev["conf_matrix_norm"], True),
                                      use_container_width=True)
            st.text(ev["report_str"])

    with t_fi:
        if feat_imp is not None:
            n = st.slider("Top N features", 5, min(30, len(feat_imp)), 20)
            st.plotly_chart(_C["feature_importance_chart"](feat_imp, n), use_container_width=True)
        else:
            _C["alert_banner"]("Feature importance not available.", "info")

    with t_rad:
        if comp_df is not None:
            st.plotly_chart(_C["model_comparison_radar"](comp_df), use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 14.  PAGE: EXPLAINABLE AI
# ─────────────────────────────────────────────────────────────

def page_xai() -> None:
    _C["section_title"]("🧠 Explainable AI — SHAP")

    try:
        import shap
    except ImportError:
        _C["alert_banner"]("⚠️ SHAP not installed. Run: `pip install shap`", "warning")
        return

    if not st.session_state["model_trained"]:
        _C["alert_banner"]("⚠️ Train the model first.", "warning")
        return

    model      = st.session_state.get("best_model")
    X_test     = st.session_state.get("X_test_proc")
    feat_names = st.session_state.get("feature_names", [])

    if model is None or X_test is None:
        _C["alert_banner"]("⚠️ Model not loaded.", "warning")
        return

    n_samples = st.slider("Samples for SHAP (more = slower)", 50, 300, 100)

    if st.button("🔬 Compute SHAP Values"):
        src = _import_src()
        with st.spinner("🔬 Computing SHAP values…"):
            shap_data = src["compute_shap_values"](model, X_test, feat_names, n_samples)

        if shap_data is None:
            _C["alert_banner"]("❌ SHAP failed.", "critical")
            return

        st.session_state["shap_data"] = shap_data
        _C["alert_banner"]("✅ SHAP values computed!", "success")

    shap_data = st.session_state.get("shap_data")
    if shap_data is None:
        st.info("Click **Compute SHAP Values** above to generate explanations.")
        return

    t_glob, t_local = st.tabs(["🌍 Global", "🔍 Local"])

    with t_glob:
        import matplotlib.pyplot as plt
        fig, _ = plt.subplots(figsize=(10, 7))
        fig.patch.set_facecolor("#0E1117")
        shap.summary_plot(shap_data["shap_values"], shap_data["X_sample"],
                          feature_names=shap_data["feature_names"], show=False)
        st.pyplot(fig)
        plt.close()

    with t_local:
        row_idx = st.slider("Sample row", 0, len(shap_data["X_sample"]) - 1, 0)
        sv_row  = shap_data["shap_values"][row_idx]
        df_s = pd.DataFrame({"Feature": feat_names, "SHAP": sv_row}).sort_values(
            "SHAP", key=abs, ascending=False).head(15)
        fig = px.bar(df_s, x="SHAP", y="Feature", orientation="h",
                     color="SHAP", color_continuous_scale="RdBu_r",
                     template="plotly_dark", title=f"SHAP Values — Sample {row_idx}")
        fig.update_layout(**PLOTLY_TEMPLATE["layout"])
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# 15.  PAGE: PREDICTION HISTORY
# ─────────────────────────────────────────────────────────────

def page_history() -> None:
    _C["section_title"]("📜 Prediction History")
    src     = _import_src()
    history = src["load_prediction_history"]()

    if not history:
        _C["alert_banner"]("ℹ️ No predictions yet. Use the Failure Prediction page.", "info")
        return

    df_h = pd.DataFrame(history)
    _C["kpi_card"]("Total Predictions", len(df_h), "", ACCENT, "📋")
    st.markdown("<br>", unsafe_allow_html=True)

    show_cols = [c for c in ["timestamp", "prediction", "probability",
                              "risk_label", "health_pct", "rul_days"] if c in df_h.columns]
    st.dataframe(df_h[show_cols], use_container_width=True)

    st.download_button("⬇️ Download CSV", df_h.to_csv(index=False),
                       "prediction_history.csv", "text/csv")

    if st.button("🗑️ Clear History"):
        src["clear_prediction_history"]()
        st.success("Cleared!")
        st.rerun()


# ─────────────────────────────────────────────────────────────
# 16.  PAGE: ABOUT
# ─────────────────────────────────────────────────────────────

def page_about() -> None:
    _C["section_title"]("ℹ️ About This Project")
    st.markdown(
        """
        <div style="background:rgba(30,34,45,0.85);border:1px solid rgba(0,212,255,0.15);
                    border-radius:16px;padding:32px;backdrop-filter:blur(12px);">
        <h2 style="color:#00D4FF;font-family:'Orbitron',sans-serif;">⚙️ Predictive Maintenance System</h2>
        <p style="color:#E0E6F0;line-height:1.8;">
            Industry-grade AI predictive maintenance on the <b>AI4I 2020 dataset</b>.
            Predicts machine failures before they happen, enabling proactive maintenance
            and significant cost savings.
        </p>
        <hr style="border-color:rgba(0,212,255,0.15);">
        <h3 style="color:#7B61FF;">🧠 ML Models</h3>
        <p style="color:#E0E6F0;">Logistic Regression · Decision Tree · Random Forest · Gradient Boosting ·
        XGBoost · LightGBM · CatBoost · SVM · KNN · Extra Trees</p>
        <h3 style="color:#7B61FF;">🛠️ Tech Stack</h3>
        <p style="color:#E0E6F0;">Python · Streamlit · scikit-learn · XGBoost · LightGBM · CatBoost ·
        SHAP · Plotly · Pandas · imbalanced-learn · loguru</p>
        <h3 style="color:#7B61FF;">📁 Dataset</h3>
        <p style="color:#E0E6F0;">AI4I 2020 · UCI ML Repository · 10,000 records · 14 features · Binary target</p>
        <hr style="border-color:rgba(0,212,255,0.15);">
        <p style="color:#8B9AB0;font-size:0.85rem;text-align:center;">
            Built with ❤️ by ML Engineering Team · v1.0.0
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# 17.  MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main() -> None:
    _init_session()

    # ── Config (fast, cached) ─────────────────────────────────
    config = get_config()

    # ── Load data (fast — csv read, cached) ───────────────────
    with st.spinner("📂 Loading dataset…"):
        df_raw = get_raw_data(config)

    if df_raw is None:
        st.error("❌ Could not load dataset.")
        st.info(
            f"Please ensure the dataset CSV is inside:\n\n"
            f"`{config['dataset']['data_dir']}`\n\n"
            "Then refresh the page."
        )
        st.stop()

    # ── Feature engineering (cached after first run) ──────────
    with st.spinner("🧬 Building features…"):
        df_eng = get_engineered_data(df_raw, config)

    # ── Try loading saved model silently (no training) ────────
    if not st.session_state["model_trained"]:
        _load_or_train(config, df_eng)

    # ── Sidebar ───────────────────────────────────────────────
    page = render_sidebar(config, df_raw is not None)

    # ── Route ─────────────────────────────────────────────────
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
        page_cost(config)
    elif page == "model":
        page_model_performance(config, df_eng)
    elif page == "xai":
        page_xai()
    elif page == "history":
        page_history()
    elif page == "about":
        page_about()


if __name__ == "__main__":
    main()
