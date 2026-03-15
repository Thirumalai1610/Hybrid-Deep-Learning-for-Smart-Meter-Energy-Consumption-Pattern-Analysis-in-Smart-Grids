"""
dashboard/app.py
-----------------
Interactive Streamlit Dashboard for Electricity Theft Detection.

Sections
--------
  1. 🏠 Overview         – project KPIs and dataset summary
  2. 📈 Consumer Explorer – select a consumer, view daily consumption
  3. 🔍 Anomaly Analysis  – transformer + isolation forest score gauges
  4. 🎯 Theft Prediction  – probability gauge, verdict, confidence
  5. 📊 Model Performance – accuracy, F1, ROC-AUC, confusion matrix, ROC curve
  6. 🔎 SHAP Explanations – global importance + per-consumer waterfall

To launch the dashboard:
    # First, train the models:
    python src/training/train_hybrid.py --demo

    # Then start the dashboard:
    streamlit run dashboard/app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Path setup (allows importing project modules) ──────────────────────────
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.dirname(DASHBOARD_DIR)
sys.path.insert(0, PROJECT_ROOT)

import config
from src.models.xgboost_classifier import HybridXGBClassifier
from src.evaluation.shap_explainer  import SHAPExplainer

# ──────────────────────────────────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="⚡ Electricity Theft Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
        color: #e6edf3;
    }

    /* Sidebar styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #21262d 100%);
        border-right: 1px solid #30363d;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1c2128, #21262d);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.3);
    }

    [data-testid="metric-container"] label {
        color: #7d8590 !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #e6edf3 !important;
        font-size: 1.7rem !important;
        font-weight: 700 !important;
    }

    /* Cards */
    .card {
        background: linear-gradient(135deg, #1c2128, #21262d);
        border: 1px solid #30363d;
        border-radius: 14px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 6px 24px rgba(0,0,0,0.35);
    }

    /* Section headers */
    .section-header {
        font-size: 1.35rem;
        font-weight: 700;
        color: #58a6ff;
        margin-bottom: 0.5rem;
        letter-spacing: -0.01em;
    }

    /* Theft badge */
    .badge-theft {
        background: linear-gradient(135deg, #da3633, #c0392b);
        color: white;
        font-weight: 700;
        font-size: 1.1rem;
        padding: 8px 20px;
        border-radius: 24px;
        display: inline-block;
        box-shadow: 0 4px 12px rgba(218,54,51,0.4);
        letter-spacing: 0.04em;
    }
    .badge-normal {
        background: linear-gradient(135deg, #2ea043, #27a244);
        color: white;
        font-weight: 700;
        font-size: 1.1rem;
        padding: 8px 20px;
        border-radius: 24px;
        display: inline-block;
        box-shadow: 0 4px 12px rgba(46,160,67,0.4);
        letter-spacing: 0.04em;
    }

    /* Divider */
    hr { border-color: #30363d; }

    /* Plotly chart background */
    .js-plotly-plot { border-radius: 10px; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #161b22;
        border-radius: 10px;
        gap: 4px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #7d8590;
        font-weight: 500;
        border-radius: 8px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #21262d !important;
        color: #58a6ff !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Helper: Plotly theme defaults
# ──────────────────────────────────────────────────────────────────────────────

# Base layout shared by all Plotly charts (no margin – each chart sets its own)
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#e6edf3"),
)
# Default margin used by most charts
_M_DEFAULT = dict(l=40, r=20, t=40, b=40)


# ──────────────────────────────────────────────────────────────────────────────
# Data Loading (cached)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_cache():
    """Load pre-computed dashboard cache from train_hybrid.py."""
    if not os.path.exists(config.DEMO_CACHED_DATA):
        return None
    return joblib.load(config.DEMO_CACHED_DATA)


@st.cache_resource(show_spinner=False)
def load_xgb_model():
    """Load trained XGBoost model (cached as resource)."""
    if not os.path.exists(config.XGB_MODEL_PATH):
        return None
    return HybridXGBClassifier.load()


@st.cache_resource(show_spinner=False)
def get_shap_explainer(_xgb_model):
    """Initialize SHAP explainer (cached). Leading underscore = skip hashing."""
    return SHAPExplainer(_xgb_model)


# ──────────────────────────────────────────────────────────────────────────────
# Gauge Chart Helper
# ──────────────────────────────────────────────────────────────────────────────

def make_gauge(value: float, title: str, color_range: list = None) -> go.Figure:
    """
    Create a Plotly gauge chart for a normalized [0,1] score.

    Parameters
    ----------
    value       : float  [0, 1]
    title       : str
    color_range : list   – [low_color, mid_color, high_color]
    """
    if color_range is None:
        color_range = ["#2ea043", "#e3b341", "#f85149"]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value * 100, 1),
        number={"suffix": "%", "font": {"size": 28, "color": "#e6edf3"}},
        title={"text": title, "font": {"size": 13, "color": "#7d8590"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#30363d",
                     "tickfont": {"color": "#7d8590", "size": 10}},
            "bar": {"color": "#58a6ff", "thickness": 0.25},
            "bgcolor": "#21262d",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  40], "color": "#162720"},
                {"range": [40, 70], "color": "#1f2a17"},
                {"range": [70, 100], "color": "#2d1417"},
            ],
            "threshold": {
                "line": {"color": "#f85149", "width": 3},
                "thickness": 0.75,
                "value": 65,
            },
        },
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=240,
        margin=dict(l=20, r=20, t=30, b=10),
    )
    return fig



# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar(cache: dict) -> int:
    """Render sidebar controls and return selected consumer index."""
    with st.sidebar:
        st.markdown("## ⚡ E-Theft Detector")
        st.markdown("---")
        st.markdown("### 📂 Data Status")

        if cache is not None:
            n_total  = len(cache["labels"])
            n_theft  = int(cache["labels"].sum())
            n_normal = n_total - n_theft
            st.success(f"✅ Model loaded: **{n_total}** consumers")
            st.metric("👤 Total",   n_total)
            st.metric("🔴 Theft",   n_theft,  delta=f"{n_theft/n_total*100:.1f}%")
            st.metric("🟢 Normal",  n_normal, delta=f"{n_normal/n_total*100:.1f}%")
        else:
            st.error("❌ No trained model found.\nRun:\n```\npython src/training/train_hybrid.py --demo\n```")
            st.stop()

        st.markdown("---")
        st.markdown("### 🔍 Consumer Select")
        consumer_idx = st.slider(
            "Consumer ID", min_value=0, max_value=len(cache["labels"]) - 1,
            value=0, step=1, key="consumer_slider"
        )

        true_label = cache["labels"].iloc[consumer_idx]
        pred_label = cache["y_pred"][consumer_idx]
        proba      = cache["y_proba"][consumer_idx]

        st.markdown("---")
        st.markdown("**True Label:**")
        if true_label == 1:
            st.markdown('<span class="badge-theft">🔴 THEFT</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge-normal">🟢 NORMAL</span>', unsafe_allow_html=True)

        st.markdown("**Prediction:**")
        if pred_label == 1:
            st.markdown('<span class="badge-theft">🔴 THEFT</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge-normal">🟢 NORMAL</span>', unsafe_allow_html=True)

        st.markdown("---")
        st.caption("📘 Final Year Project – Hybrid Deep Learning Framework for Electricity Theft Detection")

    return consumer_idx


# ──────────────────────────────────────────────────────────────────────────────
# Tab 1: Overview
# ──────────────────────────────────────────────────────────────────────────────

def render_overview(cache: dict):
    """KPI metrics and dataset distribution."""
    m = cache["metrics"]

    st.markdown('<p class="section-header">📊 Model Performance Overview</p>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy",  f"{m['accuracy']*100:.2f}%")
    c2.metric("Precision", f"{m['precision']*100:.2f}%")
    c3.metric("Recall",    f"{m['recall']*100:.2f}%")
    c4.metric("F1 Score",  f"{m['f1']*100:.2f}%")
    c5.metric("ROC-AUC",   f"{m['roc_auc']:.4f}")

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<p class="section-header">🍰 Class Distribution</p>', unsafe_allow_html=True)
        labels     = cache["labels"]
        n_theft    = int(labels.sum())
        n_normal   = len(labels) - n_theft
        fig_pie = go.Figure(go.Pie(
            labels=["Normal", "Theft"],
            values=[n_normal, n_theft],
            hole=0.55,
            marker_colors=["#2ea043", "#f85149"],
            textinfo="label+percent",
            textfont={"size": 13},
        ))
        fig_pie.update_layout(
            **PLOTLY_LAYOUT,
            height=320,
            margin=_M_DEFAULT,
            showlegend=False,
            annotations=[dict(text=f"<b>{len(labels)}</b><br>Users", x=0.5, y=0.5,
                              font_size=15, showarrow=False, font_color="#e6edf3")],
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.markdown('<p class="section-header">📈 Theft Probability Distribution</p>', unsafe_allow_html=True)
        probas = cache["y_proba"]
        labels_arr = cache["labels"].values
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=probas[labels_arr == 0], name="Normal",
            marker_color="#2ea043", opacity=0.75, nbinsx=40,
        ))
        fig_hist.add_trace(go.Histogram(
            x=probas[labels_arr == 1], name="Theft",
            marker_color="#f85149", opacity=0.75, nbinsx=40,
        ))
        fig_hist.add_vline(x=config.THRESHOLD, line_dash="dash",
                           line_color="#e3b341", annotation_text="Threshold")
        fig_hist.update_layout(
            **PLOTLY_LAYOUT, barmode="overlay", height=320,
            margin=_M_DEFAULT,
            xaxis_title="Theft Probability", yaxis_title="Count",
        )
        st.plotly_chart(fig_hist, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 2: Consumer Explorer
# ──────────────────────────────────────────────────────────────────────────────

def render_consumer_explorer(cache: dict, consumer_idx: int):
    """Daily consumption line chart for the selected consumer."""
    st.markdown('<p class="section-header">📈 Daily Electricity Consumption</p>', unsafe_allow_html=True)

    consumption = cache["consumption_df"].iloc[consumer_idx].values
    n_days = len(consumption)
    days   = np.arange(1, n_days + 1)

    true_label = cache["labels"].iloc[consumer_idx]
    color      = "#f85149" if true_label == 1 else "#58a6ff"
    label_text = "Theft Consumer" if true_label == 1 else "Normal Consumer"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=days, y=consumption,
        mode="lines",
        name=label_text,
        line=dict(color=color, width=1.5),
        fill="tonexty" if True else None,
        fillcolor=f"rgba({','.join(str(int(c, 16)) for c in [color[1:3], color[3:5], color[5:]])},0.1)" if False else None,
    ))
    # Add moving average
    window = max(1, n_days // 20)
    rolling = pd.Series(consumption).rolling(window, min_periods=1).mean().values
    fig.add_trace(go.Scatter(
        x=days, y=rolling,
        mode="lines",
        name=f"{window}-day Moving Avg",
        line=dict(color="#e3b341", width=2, dash="dot"),
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=380,
        margin=_M_DEFAULT,
        xaxis_title="Day",
        yaxis_title="Consumption (kWh)",
        title=f"Consumer #{consumer_idx} - {label_text}",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Stats row
    st.markdown('<p class="section-header">📋 Consumption Statistics</p>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Mean",   f"{consumption.mean():.3f} kWh")
    c2.metric("Std",    f"{consumption.std():.3f} kWh")
    c3.metric("Peak",   f"{consumption.max():.3f} kWh")
    c4.metric("Min",    f"{consumption.min():.3f} kWh")
    c5.metric("Zero Days", f"{int((consumption == 0).sum())}")


# ──────────────────────────────────────────────────────────────────────────────
# Tab 3: Anomaly Analysis
# ──────────────────────────────────────────────────────────────────────────────

def render_anomaly_analysis(cache: dict, consumer_idx: int):
    """Transformer and Isolation Forest anomaly score gauges."""
    st.markdown('<p class="section-header">🔍 Anomaly Score Analysis</p>', unsafe_allow_html=True)

    ae_score = float(cache["ae_score"][consumer_idx])
    if_score = float(cache["if_score"][consumer_idx])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 🤖 Transformer Autoencoder Score")
        st.markdown("""
        Measures **reconstruction error**: how well the Transformer can reproduce 
        this consumer's pattern from the 'normal usage' distribution it learned.  
        A high score (>65%) means the pattern is **unusual** and deviates from normal behavior.
        """)
        st.plotly_chart(make_gauge(ae_score, "Deep Anomaly Score"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 🌲 Isolation Forest Score")
        st.markdown("""
        Measures **isolation depth**: how easily this consumer can be isolated 
        from the normal consumer cluster.  
        Anomalous consumers (theft) require fewer splits → receive **higher scores**.
        """)
        st.plotly_chart(make_gauge(if_score, "Classical Anomaly Score"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Score scatter across all consumers
    st.markdown('<p class="section-header">🗺️ All Consumers – Anomaly Score Map</p>', unsafe_allow_html=True)
    labels = cache["labels"].values

    fig = go.Figure()
    for lbl, name, color in [(0, "Normal", "#2ea043"), (1, "Theft", "#f85149")]:
        mask = labels == lbl
        fig.add_trace(go.Scatter(
            x=cache["ae_score"][mask],
            y=cache["if_score"][mask],
            mode="markers",
            name=name,
            marker=dict(color=color, size=6, opacity=0.6),
        ))
    # Highlight selected
    fig.add_trace(go.Scatter(
        x=[ae_score], y=[if_score],
        mode="markers",
        name=f"Consumer #{consumer_idx}",
        marker=dict(color="#e3b341", size=14, symbol="star",
                    line=dict(color="white", width=2)),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=400,
        margin=_M_DEFAULT,
        xaxis_title="Transformer Anomaly Score",
        yaxis_title="Isolation Forest Score",
        title="Anomaly Score Space (all consumers)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 4: Theft Prediction
# ──────────────────────────────────────────────────────────────────────────────

def render_prediction(cache: dict, consumer_idx: int):
    """Theft probability gauge, verdict, and confidence breakdown."""
    st.markdown('<p class="section-header">🎯 Theft Prediction</p>', unsafe_allow_html=True)

    proba      = float(cache["y_proba"][consumer_idx])
    pred       = int(cache["y_pred"][consumer_idx])
    true_label = int(cache["labels"].iloc[consumer_idx])

    col_gauge, col_verdict = st.columns([1, 1])

    with col_gauge:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(proba * 100, 2),
            number={"suffix": "%", "font": {"size": 44, "color": "#e6edf3"}},
            title={"text": "Electricity Theft Probability", "font": {"size": 15, "color": "#7d8590"}},
            delta={"reference": 50, "relative": False,
                   "font": {"size": 14},
                   "increasing": {"color": "#f85149"},
                   "decreasing": {"color": "#2ea043"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#30363d", "dtick": 25},
                "bar": {"color": "#f85149" if proba > 0.5 else "#2ea043", "thickness": 0.28},
                "bgcolor": "#21262d",
                "borderwidth": 0,
                "steps": [
                    {"range": [0,  50],  "color": "#182220"},
                    {"range": [50, 100], "color": "#2d1417"},
                ],
                "threshold": {
                    "line": {"color": "#e3b341", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            }
        ))
        fig_gauge.update_layout(
            **PLOTLY_LAYOUT,
            height=320,
            margin=dict(l=30, r=30, t=50, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_verdict:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("#### 🏷️ Verdict")
        if pred == 1:
            st.markdown('<span class="badge-theft">🔴 ELECTRICITY THEFT DETECTED</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge-normal">🟢 NORMAL USAGE DETECTED</span>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        correct = (pred == true_label)
        if correct:
            st.success(f"✅ **Correct** – True label is {'Theft' if true_label else 'Normal'}")
        else:
            st.error(f"❌ **Incorrect** – True label is {'Theft' if true_label else 'Normal'}")

        # Confidence bars
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 📊 Probability Breakdown")
        normal_p = 1.0 - proba
        theft_p  = proba

        fig_bar = go.Figure(go.Bar(
            x=[normal_p * 100, theft_p * 100],
            y=["Normal", "Theft"],
            orientation="h",
            marker_color=["#2ea043", "#f85149"],
            text=[f"{normal_p*100:.1f}%", f"{theft_p*100:.1f}%"],
            textposition="auto",
        ))
        fig_bar.update_layout(
            **PLOTLY_LAYOUT,
            height=160,
            xaxis=dict(range=[0, 100], title="Probability (%)"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_bar, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 5: Model Performance
# ──────────────────────────────────────────────────────────────────────────────

def render_performance(cache: dict):
    """Confusion matrix and ROC curve plots."""
    st.markdown('<p class="section-header">📊 Detailed Model Performance</p>', unsafe_allow_html=True)

    m = cache["metrics"]
    cols = st.columns(5)
    for col, (name, val) in zip(cols, [
        ("Accuracy",  m["accuracy"]),
        ("Precision", m["precision"]),
        ("Recall",    m["recall"]),
        ("F1 Score",  m["f1"]),
        ("ROC-AUC",   m["roc_auc"]),
    ]):
        col.metric(name, f"{val*100:.2f}%" if name != "ROC-AUC" else f"{val:.4f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Load saved plots if they exist, else generate on the fly
    col_cm, col_roc = st.columns(2)

    with col_cm:
        st.markdown("#### 🔢 Confusion Matrix")
        cm_path = os.path.join(config.PLOTS_DIR, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)
        else:
            from sklearn.metrics import confusion_matrix
            import seaborn as sns
            fig, ax = plt.subplots(figsize=(5, 4))
            cm = confusion_matrix(cache["labels"].values, cache["y_pred"])
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Normal", "Theft"],
                        yticklabels=["Normal", "Theft"], ax=ax)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            ax.set_title("Confusion Matrix")
            plt.tight_layout()
            st.pyplot(fig)

    with col_roc:
        st.markdown("#### 📈 ROC Curve")
        roc_path = os.path.join(config.PLOTS_DIR, "roc_curve.png")
        if os.path.exists(roc_path):
            st.image(roc_path, use_container_width=True)
        else:
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(cache["labels"].values, cache["y_proba"])
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name="ROC", line=dict(color="#4f86f7", width=2)))
            fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                         line=dict(dash="dash", color="gray"), name="Random"))
            fig_roc.update_layout(
                **PLOTLY_LAYOUT,
                height=380,
                margin=_M_DEFAULT,
                xaxis_title="FPR", yaxis_title="TPR",
                title=f"ROC-AUC = {m['roc_auc']:.4f}"
            )
            st.plotly_chart(fig_roc, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 6: SHAP Explanations
# ──────────────────────────────────────────────────────────────────────────────

def render_shap(cache: dict, consumer_idx: int):
    """SHAP global importance bar chart and per-consumer waterfall."""
    st.markdown('<p class="section-header">🔎 SHAP Feature Explanations</p>', unsafe_allow_html=True)

    xgb = load_xgb_model()
    if xgb is None:
        st.warning("XGBoost model not found. Run `train_hybrid.py --demo` first.")
        return

    features = cache["features"]
    explainer = get_shap_explainer(xgb)

    col_global, col_local = st.columns(2)

    with col_global:
        st.markdown("#### 🌍 Global Feature Importance")
        st.markdown("""
        Mean absolute SHAP values across all test consumers.  
        Larger bars = stronger influence on theft detection.
        """)

        # Check for pre-saved plot
        shap_bar_path = os.path.join(config.PLOTS_DIR, "shap_importance.png")
        if os.path.exists(shap_bar_path):
            st.image(shap_bar_path, use_container_width=True)
        else:
            with st.spinner("Computing SHAP values…"):
                saved = explainer.plot_summary_bar(features, top_n=14)
            st.image(saved, use_container_width=True)

    with col_local:
        st.markdown(f"#### 🔬 Consumer #{consumer_idx} – Local Explanation")
        st.markdown("""
        Red bars push prediction toward **theft**.  
        Blue bars push prediction toward **normal**.
        """)

        waterfall_path = os.path.join(config.PLOTS_DIR, f"shap_waterfall_{consumer_idx}.png")
        if not os.path.exists(waterfall_path):
            with st.spinner("Computing waterfall…"):
                waterfall_path = explainer.plot_waterfall(features, sample_idx=consumer_idx)
        st.image(waterfall_path, use_container_width=True)

    # Re-generate if consumer changes
    if st.button("🔄 Regenerate Waterfall for This Consumer"):
        with st.spinner("Recomputing…"):
            wf = explainer.plot_waterfall(features, sample_idx=consumer_idx)
        st.image(wf, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown(
        """
        <div style='text-align:center; padding: 10px 0 4px 0;'>
            <h1 style='color:#58a6ff; font-size:2.2rem; font-weight:700; margin-bottom:4px;'>
                ⚡ Electricity Theft Detection Dashboard
            </h1>
            <p style='color:#7d8590; font-size:1.0rem; margin:0;'>
                Hybrid Deep Learning Framework · Transformer AE + Isolation Forest + XGBoost + SHAP
            </p>
        </div>
        <hr style='margin: 12px 0 20px 0;'>
        """,
        unsafe_allow_html=True,
    )

    # Load data
    with st.spinner("Loading models and data…"):
        cache = load_cache()

    if cache is None:
        st.error(
            "### ⚠️ No trained model found!\n\n"
            "Please run the training pipeline first:\n\n"
            "```bash\npython src/training/train_hybrid.py --demo\n```\n\n"
            "Then refresh this page."
        )
        st.stop()

    # Sidebar → consumer selection
    consumer_idx = render_sidebar(cache)

    # Tabs
    tabs = st.tabs([
        "🏠 Overview",
        "📈 Consumer Explorer",
        "🔍 Anomaly Analysis",
        "🎯 Theft Prediction",
        "📊 Model Performance",
        "🔎 SHAP Explanations",
    ])

    with tabs[0]:
        render_overview(cache)
    with tabs[1]:
        render_consumer_explorer(cache, consumer_idx)
    with tabs[2]:
        render_anomaly_analysis(cache, consumer_idx)
    with tabs[3]:
        render_prediction(cache, consumer_idx)
    with tabs[4]:
        render_performance(cache)
    with tabs[5]:
        render_shap(cache, consumer_idx)


if __name__ == "__main__":
    main()
