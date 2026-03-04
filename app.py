import streamlit as st
st.set_page_config(
    page_title="Alzheimers Disease Classification",
    page_icon="https://em-content.zobj.net/source/twitter/376/brain_1f9e0.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from keras_wrapper import KerasMLPWrapper  # noqa: F401 — needed for joblib unpickling
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
PLOTS = os.path.join(BASE, "plots")
MODELS_D2 = os.path.join(BASE, "models_d2")
PLOTS_D2 = os.path.join(BASE, "plots_d2")

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
:root {
    --bg: #ffffff; --card: #ffffff; --border: #e5e7eb;
    --text-primary: #1a1a1a; --text-secondary: #374151; --text-muted: #6b7280;
    --accent: #7c3aed; --accent-light: #faf5ff; --accent-dark: #6d28d9;
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.03); --shadow-md: 0 4px 12px rgba(0,0,0,0.05);
    --radius: 12px;
}
html, body, p, h1, h2, h3, h4, h5, h6, label, input, button, select, textarea,
.stMarkdown, .stText, .stMetric, .stDataFrame, .stTabs, [data-testid="stExpander"] summary span[data-testid="stMarkdownContainer"] { font-family: 'Inter', -apple-system, sans-serif !important; }
.stApp { background: var(--bg) !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.stDeployButton, #MainMenu, footer, div[data-testid="stDecoration"] { display: none !important; visibility: hidden; }
button[title="View fullscreen"] { display: none !important; }
.hero { background: #1a1a1a; border-radius: 12px; padding: 2.5rem; margin-bottom: 1rem; position: relative; overflow: hidden; border: 1px solid #374151; }
.hero::before { content: ''; position: absolute; top: -50%; right: -20%; width: 400px; height: 400px; background: radial-gradient(circle, rgba(124,58,237,0.12) 0%, transparent 70%); border-radius: 50%; }
.hero h1 { color: white; font-size: 2.2rem; font-weight: 800; margin: 0 0 0.5rem 0; letter-spacing: -0.02em; position: relative; z-index: 1; }
.hero p { color: rgba(255,255,255,0.85); font-size: 1.05rem; font-weight: 400; margin: 0; max-width: 650px; line-height: 1.6; position: relative; z-index: 1; }
.hero-badge { display: inline-flex; align-items: center; gap: 6px; background: rgba(124,58,237,0.2); border: 1px solid rgba(124,58,237,0.3); border-radius: 100px; padding: 6px 16px; color: #c4b5fd; font-size: 0.72rem; font-weight: 600; margin-bottom: 1rem; text-transform: uppercase; letter-spacing: 0.05em; position: relative; z-index: 1; }
.section-header { display: flex; align-items: center; gap: 12px; margin: 1.75rem 0 0.75rem 0; padding-bottom: 0.6rem; border-bottom: 1px solid var(--border); }
.section-icon { width: 36px; height: 36px; background: var(--accent-light); border-radius: 8px; display: flex; align-items: center; justify-content: center; color: var(--accent); flex-shrink: 0; border: 1px solid #ede9fe; }
.section-title { font-size: 1.4rem; font-weight: 700; color: var(--text-primary); margin: 0; }
.section-sub { font-size: 0.85rem; color: var(--text-secondary); margin: 0; }
.bento { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.5rem; }
.metric-card { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.25rem 1.5rem; }
.metric-icon { width: 42px; height: 42px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 1.2rem; margin-bottom: 0.75rem; }
.metric-label { font-size: 0.72rem; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.2rem; }
.metric-value { font-size: 1.8rem; font-weight: 800; color: var(--text-primary); letter-spacing: -0.02em; line-height: 1; margin-bottom: 0.15rem; }
.metric-sub { font-size: 0.78rem; color: var(--text-secondary); }
.metric-bar { width: 100%; height: 4px; background: #f3f4f6; border-radius: 2px; margin-top: 0.75rem; overflow: hidden; }
.metric-bar-fill { height: 100%; border-radius: 2px; }
.progress-wrap { margin: 0.4rem 0; }
.progress-top { display: flex; justify-content: space-between; font-size: 0.78rem; margin-bottom: 4px; }
.progress-name { color: var(--text-secondary); font-weight: 500; }
.progress-val { color: var(--text-primary); font-weight: 700; }
.progress-track { width: 100%; height: 8px; background: #f3f4f6; border-radius: 4px; overflow: hidden; }
.progress-fill { height: 100%; border-radius: 4px; background: linear-gradient(90deg, #7c3aed, #a78bfa); }
.model-card { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.25rem; box-shadow: var(--shadow-sm); }
.model-card.best { border-color: var(--accent); border-width: 2px; }
.model-name { font-size: 0.95rem; font-weight: 600; color: var(--text-primary); margin-bottom: 0.75rem; display: flex; align-items: center; gap: 8px; }
.badge-best { font-size: 0.6rem; font-weight: 700; background: var(--accent); color: white; padding: 2px 8px; border-radius: 100px; text-transform: uppercase; }
.model-metric-row { display: flex; justify-content: space-between; align-items: center; padding: 0.35rem 0; border-bottom: 1px solid #f9fafb; }
.model-metric-row:last-child { border-bottom: none; }
.mmr-label { font-size: 0.76rem; color: var(--text-muted); font-weight: 500; }
.mmr-val { font-size: 0.82rem; font-weight: 700; color: var(--text-primary); }
.divider { height: 1px; background: linear-gradient(90deg, transparent, var(--border), transparent); margin: 1rem 0; }
.app-footer { text-align: center; padding: 2rem 0 1rem 0; color: var(--text-muted); font-size: 0.78rem; border-top: 1px solid var(--border); margin-top: 3rem; }
.insight-box { background: #faf5ff; border-left: 4px solid #7c3aed; border-radius: 0 8px 8px 0; padding: 0.75rem 1.25rem; margin: 0.75rem 0; }
.insight-box p { margin: 0; font-size: 0.88rem; color: #374151; line-height: 1.6; }
.insight-box strong { color: #1a1a1a; }
.narrative { font-size: 0.95rem; color: var(--text-secondary); line-height: 1.7; margin-bottom: 1rem; }
.narrative strong { color: var(--text-primary); }
.stTabs [data-baseweb="tab-list"] { gap: 8px; background: #f9fafb; padding: 4px; border-radius: 12px; border: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 20px; font-weight: 600; font-size: 0.88rem; color: var(--text-muted); }
.stTabs [aria-selected="true"] { background: white !important; color: var(--accent) !important; box-shadow: var(--shadow-sm); }
/* st.pills styling */
div[data-testid="stPills"] button {
    font-weight: 600 !important; font-size: 0.82rem !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)

# ── SVG Icons ──────────────────────────────────────────────────────────────────
ICONS = {
    "overview": '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>',
    "data": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "chart": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    "model": '<path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
    "brain": '<path d="M9.5 2a5.5 5.5 0 0 0-4 9.5V22h4V2z"/><path d="M14.5 2a5.5 5.5 0 0 1 4 9.5V22h-4V2z"/>',
    "predict": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "approach": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "findings": '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
}

def svg_icon(name, size=20):
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS.get(name, "")}</svg>'

# Small metric-card icons (inline SVG strings)
IC_ROWS    = svg_icon("data", 22)
IC_FEAT    = svg_icon("approach", 22)
IC_TARGET  = svg_icon("predict", 22)
IC_BALANCE = svg_icon("chart", 22)
IC_TROPHY  = svg_icon("findings", 22)
IC_TREND   = svg_icon("chart", 22)
IC_BRAIN   = svg_icon("brain", 22)

def section_header(icon_name, title, subtitle=""):
    sub_html = f'<p class="section-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f'<div class="section-header"><div class="section-icon">{svg_icon(icon_name)}</div><div><h2 class="section-title">{title}</h2>{sub_html}</div></div>', unsafe_allow_html=True)

def metric_card(icon_bg, icon_color, icon_svg, label, value, sub="", bar_pct=None, bar_color="#7c3aed"):
    bar_html = ""
    if bar_pct is not None:
        bar_html = f'<div class="metric-bar"><div class="metric-bar-fill" style="width:{bar_pct}%;background:{bar_color};"></div></div>'
    return f'<div class="metric-card"><div class="metric-icon" style="background:{icon_bg};color:{icon_color};">{icon_svg}</div><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-sub">{sub}</div>{bar_html}</div>'

def progress_bar(name, value, max_val=100, fmt="{:.1f}%"):
    pct = (value / max_val) * 100 if max_val else 0
    return f'<div class="progress-wrap"><div class="progress-top"><span class="progress-name">{name}</span><span class="progress-val">{fmt.format(value)}</span></div><div class="progress-track"><div class="progress-fill" style="width:{pct}%;"></div></div></div>'

def insight_box(text):
    st.markdown(f'<div class="insight-box"><p>{text}</p></div>', unsafe_allow_html=True)

def divider():
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

_DS_OPTIONS = ["Dataset 1 — Clinical (2,149)", "Dataset 2 — Prediction (74,283)"]

def dataset_switcher(key):
    """Render a native pills dataset picker. Returns True if D1 selected."""
    choice = st.pills("Dataset", _DS_OPTIONS, default=_DS_OPTIONS[0],
                       key=key, label_visibility="collapsed")
    return choice is None or "Dataset 1" in str(choice)

def safe_image(path, caption=None):
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)

def plotly_config():
    return dict(displayModeBar=False)

def plotly_layout(**kwargs):
    defaults = dict(font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=50, b=30, l=40, r=20))
    defaults.update(kwargs)
    return defaults

def show_code(code, label="View Python Code"):
    """Always show the code snippet in a collapsed expander."""
    with st.expander(f"Code: {label}", expanded=False):
        st.code(code.strip(), language="python")

# ── Data Loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_datasets():
    return pd.read_csv(os.path.join(BASE, "alzheimers_data.csv")), pd.read_csv(os.path.join(BASE, "alzheimers_prediction_dataset.csv"))

@st.cache_data
def load_json(path):
    if os.path.exists(path):
        with open(path) as f: return json.load(f)
    return None

@st.cache_data
def load_csv(path):
    if os.path.exists(path): return pd.read_csv(path)
    return None

@st.cache_resource
def load_model(name):
    p = os.path.join(MODELS, name)
    if os.path.exists(p): return joblib.load(p)
    return None

df1, df2 = load_datasets()
all_metrics    = load_json(os.path.join(MODELS, "all_metrics.json"))
best_params    = load_json(os.path.join(MODELS, "best_params.json"))
train_defaults = load_json(os.path.join(MODELS, "train_defaults.json"))
data_info      = load_json(os.path.join(MODELS, "data_info.json"))
shap_meta      = load_json(os.path.join(MODELS, "shap_meta.json"))
mlp_history    = load_json(os.path.join(MODELS, "mlp_history.json"))
dataset_info   = load_json(os.path.join(PLOTS, "dataset_info.json"))
corr_info      = load_json(os.path.join(PLOTS, "correlation_info.json"))
model_comp_df  = load_csv(os.path.join(PLOTS, "model_comparison.csv"))
shap_imp_df    = load_csv(os.path.join(PLOTS, "shap_importance.csv"))
mlp_tuning_df  = load_csv(os.path.join(PLOTS, "mlp_tuning_results.csv"))

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree":       "decision_tree.joblib",
    "Random Forest":       "random_forest.joblib",
    "XGBoost":             "boosted_tree.joblib",
    "MLP Neural Network":  "mlp_model.joblib",
}

# ── Dataset 2 artifacts ──
all_metrics_d2    = load_json(os.path.join(MODELS_D2, "all_metrics.json"))
best_params_d2    = load_json(os.path.join(MODELS_D2, "best_params.json"))
train_defaults_d2 = load_json(os.path.join(MODELS_D2, "train_defaults.json"))
data_info_d2      = load_json(os.path.join(MODELS_D2, "data_info.json"))
shap_meta_d2      = load_json(os.path.join(MODELS_D2, "shap_meta.json"))
model_comp_df_d2  = load_csv(os.path.join(PLOTS_D2, "model_comparison_f1.png").replace("_f1.png", ".csv"))  # reuse pattern
# Build D2 model_comp_df from all_metrics_d2 if CSV doesn't exist
if model_comp_df_d2 is None and all_metrics_d2:
    model_comp_df_d2 = pd.DataFrame(all_metrics_d2)

@st.cache_resource
def load_model_d2(name):
    p = os.path.join(MODELS_D2, name)
    if os.path.exists(p): return joblib.load(p)
    return None

# ==============================================================================
# HERO
# ==============================================================================
st.markdown("""
<div class="hero">
<div class="hero-badge">MSIS 522 \u2014 Machine Learning</div>
<h1>Alzheimer\u2019s Disease Classification</h1>
<p>Dual-dataset ML pipeline comparing five classifiers on clinical and demographic
data, with SHAP explainability and interactive risk prediction.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "Executive Summary",
    "Descriptive Analytics",
    "Model Performance",
    "Explainability & Prediction",
])

# ==============================================================================
# TAB 1 — EXECUTIVE SUMMARY  (4 pts)
# ==============================================================================
with tab1:
    section_header("overview", "Executive Summary",
                   "A non-technical overview of the project, approach, and key findings")

    st.markdown("""
<div class="narrative">
<strong>Alzheimer's disease</strong> affects over 55 million people worldwide and is the 7th leading
cause of death globally. Early and accurate diagnosis is critical for timely intervention,
care planning, and resource allocation. This project applies machine learning to predict
Alzheimer's diagnosis from clinical, demographic, and lifestyle features — turning
routinely collected patient data into an actionable screening tool.
</div>
""", unsafe_allow_html=True)

    # ── At a Glance metrics ──
    section_header("data", "Datasets at a Glance")
    st.markdown("**Dataset 1 — Clinical (Primary)**")
    d1 = dataset_info["dataset1"] if dataset_info else {}
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("#faf5ff", "#7c3aed", IC_ROWS, "TOTAL SAMPLES",
                    f'{d1.get("rows", 2149):,}', "Clinical patient records",
                    bar_pct=100), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("#f0fdf4", "#16a34a", IC_FEAT, "FEATURES",
                    str(d1.get("features", 32)), f'{d1.get("numerical_features", 32)} num, {d1.get("categorical_features", 0)} cat'),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("#eff6ff", "#2563eb", IC_TARGET, "TARGET",
                    "Binary", "Diagnosis (0=No, 1=Yes)"), unsafe_allow_html=True)
    with c4:
        pos_rate = d1.get("class_1", 760) / d1.get("rows", 2149) * 100 if d1 else 35.4
        st.markdown(metric_card("#fefce8", "#ca8a04", IC_BALANCE, "POSITIVE RATE",
                    f"{pos_rate:.1f}%", f'{d1.get("class_1",760):,} pos / {d1.get("class_0",1389):,} neg',
                    bar_pct=pos_rate, bar_color="#ca8a04"), unsafe_allow_html=True)

    st.markdown("**Dataset 2 — Prediction (Cross-Comparison)**")
    d2 = dataset_info["dataset2"] if dataset_info else {}
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.markdown(metric_card("#eff6ff", "#2563eb", IC_ROWS, "TOTAL SAMPLES",
                    f'{d2.get("rows", 74283):,}', "Demographic & lifestyle records",
                    bar_pct=100, bar_color="#2563eb"), unsafe_allow_html=True)
    with c6:
        st.markdown(metric_card("#f0fdf4", "#16a34a", IC_FEAT, "FEATURES",
                    str(d2.get("features", 24)), f'{d2.get("numerical_features", 4)} num, {d2.get("categorical_features", 20)} cat'),
                    unsafe_allow_html=True)
    with c7:
        st.markdown(metric_card("#eff6ff", "#2563eb", IC_TARGET, "TARGET",
                    "Binary", "Diagnosis (No/Yes)"), unsafe_allow_html=True)
    with c8:
        pos_rate_d2 = d2.get("class_1", 30713) / d2.get("rows", 74283) * 100 if d2 else 41.3
        st.markdown(metric_card("#fefce8", "#ca8a04", IC_BALANCE, "POSITIVE RATE",
                    f"{pos_rate_d2:.1f}%", f'{d2.get("class_1",30713):,} pos / {d2.get("class_0",43570):,} neg',
                    bar_pct=pos_rate_d2, bar_color="#ca8a04"), unsafe_allow_html=True)

    # ── Why this matters ──
    section_header("brain", "Why This Matters")
    st.markdown("""
<div class="narrative">
Predicting Alzheimer's from clinical indicators matters for three key reasons:
<br><br>
<strong>1. Early Detection Saves Lives.</strong> Cognitive decline is often detected too late for effective
intervention. A reliable classifier can flag at-risk patients during routine checkups, enabling
earlier treatment and better outcomes.
<br><br>
<strong>2. Interpretable AI Builds Trust.</strong> Clinicians will not adopt a black-box model. By using
SHAP explainability, we show <em>which features drive each prediction</em>, making the model
transparent and auditable.
<br><br>
<strong>3. Resource Optimization.</strong> Healthcare systems can prioritize specialist referrals and
diagnostic testing for patients the model identifies as high-risk, reducing unnecessary
procedures for low-risk individuals.
</div>
""", unsafe_allow_html=True)

    # ── Approach ──
    section_header("approach", "Our Approach")
    st.markdown("""
<div class="narrative">
We ran the <strong>complete data science workflow on two datasets</strong> to test whether our
models generalize and to understand how feature quality affects performance:
<br><br>
<strong>Step 1 — Exploratory Data Analysis:</strong> Visualized distributions, correlations, and
feature-target relationships for both datasets (32 clinical features in D1; 24
demographic/lifestyle features in D2).
<br><br>
<strong>Step 2 — Data Preparation:</strong> 70/30 stratified splits on both datasets.
D1 required StandardScaler + OneHotEncoder (1 categorical feature). D2 required a
4-branch ColumnTransformer (numerical, binary, ordinal, and nominal encoders for 20
categorical features), producing 51 processed features.
<br><br>
<strong>Step 3 — Model Training:</strong> Built and tuned the same five classifiers on both
datasets — Logistic Regression, Decision Tree, Random Forest, XGBoost, and a Keras MLP
— using 5-fold cross-validation with GridSearchCV.
<br><br>
<strong>Step 4 — Evaluation:</strong> Compared all models on Accuracy, Precision, Recall, F1-macro,
and AUC-ROC. Cross-dataset comparison reveals how feature quality bounds performance.
<br><br>
<strong>Step 5 — Explainability:</strong> Applied SHAP analysis to XGBoost on both datasets,
revealing dramatically different feature importance profiles.
</div>
""", unsafe_allow_html=True)

    # ── Key Findings ──
    section_header("findings", "Key Findings")
    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        best_row = metrics_df.loc[metrics_df["F1-macro"].idxmax()]
        kc1, kc2, kc3 = st.columns(3)
        with kc1:
            st.markdown(metric_card("#f0fdf4", "#16a34a", IC_TROPHY, "BEST MODEL",
                        best_row["Model"], f'F1-macro: {best_row["F1-macro"]:.4f}',
                        bar_pct=best_row["F1-macro"]*100, bar_color="#16a34a"), unsafe_allow_html=True)
        with kc2:
            st.markdown(metric_card("#eff6ff", "#2563eb", IC_TREND, "BEST AUC-ROC",
                        f'{best_row["AUC-ROC"]:.4f}', "Area under ROC curve",
                        bar_pct=best_row["AUC-ROC"]*100, bar_color="#2563eb"), unsafe_allow_html=True)
        with kc3:
            top_feat = shap_meta.get("top_features", ["FunctionalAssessment"])[0] if shap_meta else "FunctionalAssessment"
            st.markdown(metric_card("#faf5ff", "#7c3aed", IC_BRAIN, "TOP SHAP FEATURE",
                        top_feat, "Strongest predictor of diagnosis"), unsafe_allow_html=True)

    st.markdown("""
<div class="narrative">
<strong>Dataset 1 (Clinical):</strong> XGBoost and Random Forest both achieved ~95% accuracy and
F1-macro above 0.94. SHAP analysis revealed that <strong>FunctionalAssessment</strong>,
<strong>ADL</strong>, <strong>MemoryComplaints</strong>, and <strong>MMSE</strong> are the top predictors — all
clinically validated indicators that support the model's trustworthiness.
<br><br>
<strong>Dataset 2 (Prediction):</strong> All five models clustered tightly at ~72% accuracy and
~0.80 AUC-ROC — a 23-point F1 drop from Dataset 1. SHAP showed that <strong>Age alone</strong>
accounts for ~60% of the model's decision, with Genetic Risk Factor and Family History
as distant second and third. All other features contributed near-zero signal.
<br><br>
<strong>The cross-dataset comparison</strong> is the key insight: model performance is bounded by
<strong>feature quality, not model complexity</strong>. Dataset 1's purpose-built clinical
assessments enable excellent predictions; Dataset 2's demographic features do not.
This has direct implications for healthcare AI — investing in better data collection
(cognitive tests, biomarkers) matters more than choosing between XGBoost and Random Forest.
</div>
""", unsafe_allow_html=True)

    # ── Top SHAP features table ──
    if shap_imp_df is not None:
        section_header("chart", "Feature Importance Rankings (SHAP)")
        top8 = shap_imp_df.head(8).copy()
        top8.columns = ["Feature", "Mean |SHAP|"]
        top8["Mean |SHAP|"] = top8["Mean |SHAP|"].round(4)
        st.dataframe(top8, use_container_width=True, hide_index=True)
        show_code("top8 = shap_imp_df.head(8).copy()\ntop8.columns = ['Feature', 'Mean |SHAP|']\nst.dataframe(top8, hide_index=True)", 'SHAP Feature Table')
        insight_box("The top 5 features are all <strong>cognitive and functional assessments</strong>, "
                    "confirming that the model relies on clinically validated indicators rather than "
                    "spurious correlations. Demographic features like Age and Gender have minimal impact.")


# ==============================================================================
# TAB 2 — DESCRIPTIVE ANALYTICS  (4 pts)
# ==============================================================================
with tab2:
    section_header("data", "Descriptive Analytics",
                   "Deep exploration of both datasets before modeling")

    # ── Dataset selector ──
    is_d1 = dataset_switcher("ds_tab2")
    active_df = df1.copy() if is_d1 else df2.copy()

    # Clean columns for analysis
    if is_d1:
        active_df = active_df.drop(columns=["PatientID", "DoctorInCharge"], errors="ignore")
    else:
        active_df = active_df.drop(columns=["Unnamed: 0"], errors="ignore")
        target2_col = [c for c in active_df.columns if "Diagnosis" in c and c != "Diagnosis"]
        if target2_col:
            active_df["Diagnosis"] = (active_df[target2_col[0]] == "Yes").astype(int)
            active_df = active_df.drop(columns=target2_col, errors="ignore")
        elif "Alzheimer's Diagnosis" in active_df.columns:
            active_df["Diagnosis"] = (active_df["Alzheimer's Diagnosis"] == "Yes").astype(int)
            active_df = active_df.drop(columns=["Alzheimer's Diagnosis"], errors="ignore")

    divider()

    # ── 1.1 Dataset Introduction ──
    section_header("overview", "Dataset Overview")
    if is_d1:
        st.markdown("""
<div class="narrative">
The primary dataset is the <strong>Alzheimer's Disease Dataset</strong> by Rabie El Kharoua (2024),
sourced from <a href="https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset" target="_blank">Kaggle</a>
(DOI: 10.34740/kaggle/dsv/8668279). It contains <strong>2,149 patient records</strong> with
<strong>32 clinical features</strong> spanning demographics (age, gender, ethnicity, education),
lifestyle factors (BMI, smoking, alcohol, physical activity, diet quality, sleep),
medical history (family history, cardiovascular disease, diabetes, hypertension, head injury),
clinical measurements (blood pressure, cholesterol panels), cognitive assessments
(MMSE, FunctionalAssessment, ADL), and behavioral symptoms (memory complaints,
confusion, disorientation, personality changes).
The <strong>prediction target</strong> is <strong>Diagnosis</strong> (binary: 0=No, 1=Yes).
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="narrative">
The secondary dataset is the <strong>Alzheimer's Prediction Dataset</strong> containing
<strong>74,283 patient records</strong> across <strong>24 features</strong> including demographics,
lifestyle, medical history, and cognitive scores. It spans <strong>20 countries</strong> and includes
rich categorical variables such as Smoking Status, Dietary Habits, Employment Status,
Marital Status, Genetic Risk Factor (APOE-\u03b54 allele), Social Engagement Level,
and Urban vs Rural Living. The target is <strong>Alzheimer's Diagnosis</strong> (Yes/No).
</div>
""", unsafe_allow_html=True)

    # Basic stats row
    num_cols = active_df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = active_df.select_dtypes(include=["object"]).columns.tolist()
    if "Diagnosis" in num_cols:
        num_cols.remove("Diagnosis")
    bc1, bc2, bc3, bc4 = st.columns(4)
    bc1.metric("Rows", f"{len(active_df):,}")
    bc2.metric("Features", len(num_cols) + len(cat_cols))
    bc3.metric("Numerical", len(num_cols))
    bc4.metric("Categorical", len(cat_cols))

    # Preview
    st.markdown("**Raw Data Preview**")
    st.dataframe(active_df.head(20), use_container_width=True, hide_index=True)

    divider()

    # ── 1.2 Target Distribution ──
    section_header("chart", "Target Variable Distribution")
    if dataset_info:
        d_info = dataset_info["dataset1"] if is_d1 else dataset_info["dataset2"]
        tc1, tc2 = st.columns([1, 1])
        with tc1:
            fig_target = go.Figure(data=[go.Pie(
                labels=["No Alzheimer's (0)", "Alzheimer's (1)"],
                values=[d_info["class_0"], d_info["class_1"]],
                hole=0.55,
                marker_colors=["#a78bfa", "#7c3aed"] if is_d1 else ["#93c5fd", "#2563eb"],
                textinfo="label+percent", textfont_size=13,
            )])
            fig_target.update_layout(**plotly_layout(
                title="Diagnosis Distribution (Donut Chart)",
                height=380, showlegend=False,
            ))
            st.plotly_chart(fig_target, use_container_width=True, config=plotly_config())
        with tc2:
            fig_bar_target = go.Figure(data=[go.Bar(
                x=["No Alzheimer's (0)", "Alzheimer's (1)"],
                y=[d_info["class_0"], d_info["class_1"]],
                marker_color=["#a78bfa", "#7c3aed"] if is_d1 else ["#93c5fd", "#2563eb"],
                text=[d_info["class_0"], d_info["class_1"]],
                textposition="outside",
            )])
            fig_bar_target.update_layout(**plotly_layout(
                title="Diagnosis Counts (Bar Chart)",
                height=380, yaxis_title="Count", xaxis_title="",
            ))
            st.plotly_chart(fig_bar_target, use_container_width=True, config=plotly_config())

        pos_rate = d_info["class_1"] / (d_info["class_0"] + d_info["class_1"]) * 100
        show_code("fig = go.Figure(data=[go.Pie(\n    labels=['No Alzheimers', 'Alzheimers'],\n    values=[class_0, class_1], hole=0.55)])\nst.plotly_chart(fig)", 'Target Distribution (Donut + Bar)')
        insight_box(
            f"<strong>Class imbalance is present but moderate.</strong> "
            f"The positive (Alzheimer's) rate is <strong>{pos_rate:.1f}%</strong> "
            f"({d_info['class_1']:,} positive vs {d_info['class_0']:,} negative). "
            "We address this using <strong>stratified splits</strong>, "
            "<strong>class_weight='balanced'</strong>, and <strong>scale_pos_weight</strong> "
            "to prevent models from being biased toward the majority class."
        )

    divider()

    # ── 1.3 Feature Distributions & Relationships ──
    section_header("chart", "Feature Distributions & Relationships",
                   "Interactive visualizations for both datasets")

    # ── Correlation with Diagnosis (bar chart) ──
    st.markdown("#### Correlation with Diagnosis")
    corr_key = "dataset1_top_corr" if is_d1 else "dataset2_top_corr"
    if corr_info and corr_key in corr_info:
        corr_data = corr_info[corr_key]
        corr_df = pd.DataFrame(list(corr_data.items()), columns=["Feature", "Abs Correlation"])
        corr_df = corr_df.sort_values("Abs Correlation", ascending=True)
        fig_corr_bar = go.Figure(go.Bar(
            x=corr_df["Abs Correlation"], y=corr_df["Feature"],
            orientation="h", marker_color="#7c3aed",
            text=corr_df["Abs Correlation"].round(3), textposition="outside",
        ))
        fig_corr_bar.update_layout(**plotly_layout(
            title=f"Top Features Correlated with Diagnosis ({'Dataset 1' if is_d1 else 'Dataset 2'})",
            height=max(350, len(corr_df) * 35), xaxis_title="|Correlation|", yaxis_title="",
            margin=dict(l=180, t=50, b=30, r=60),
        ))
        st.plotly_chart(fig_corr_bar, use_container_width=True, config=plotly_config())
        top_feat = corr_df.iloc[-1]
        show_code("corr_df = pd.DataFrame(\n    corr_info[key].items(),\n    columns=['Feature', '|r|'])\nfig = go.Figure(go.Bar(\n    x=corr_df['|r|'], y=corr_df['Feature'],\n    orientation='h'))\nst.plotly_chart(fig)", 'Correlation with Diagnosis')
        insight_box(
            f"<strong>{top_feat['Feature']}</strong> has the strongest linear correlation with Diagnosis "
            f"(|r| = {top_feat['Abs Correlation']:.3f}). Features with higher absolute correlation are "
            "more likely to be useful predictors in linear models, though tree-based models can also "
            "capture non-linear relationships invisible to correlation analysis."
        )

    divider()

    # ── Interactive Feature Explorer ──
    st.markdown("#### Interactive Feature Explorer")
    if num_cols:
        selected_feat = st.selectbox("Select a numerical feature to explore:",
                                     num_cols, key="feat_explorer")
        fe1, fe2 = st.columns(2)
        with fe1:
            fig_hist = px.histogram(
                active_df, x=selected_feat, color=active_df["Diagnosis"].map({0: "No", 1: "Yes"}),
                barmode="overlay", opacity=0.7,
                color_discrete_map={"No": "#a78bfa", "Yes": "#7c3aed"},
                title=f"Distribution of {selected_feat} by Diagnosis",
            )
            fig_hist.update_layout(**plotly_layout(height=400, xaxis_title=selected_feat, yaxis_title="Count"))
            st.plotly_chart(fig_hist, use_container_width=True, config=plotly_config())
        with fe2:
            fig_violin = go.Figure()
            for diag_val, name, color in [(0, "No Alzheimer's", "#a78bfa"), (1, "Alzheimer's", "#7c3aed")]:
                subset = active_df[active_df["Diagnosis"] == diag_val][selected_feat].dropna()
                fig_violin.add_trace(go.Violin(
                    y=subset, name=name, box_visible=True, meanline_visible=True,
                    fillcolor=color, line_color=color, opacity=0.7,
                ))
            fig_violin.update_layout(**plotly_layout(
                title=f"{selected_feat} — Violin Plot by Diagnosis",
                height=400, yaxis_title=selected_feat, showlegend=True,
            ))
            st.plotly_chart(fig_violin, use_container_width=True, config=plotly_config())
        show_code("fig_hist = px.histogram(df, x=feat,\n    color=df['Diagnosis'].map({0:'No',1:'Yes'}),\n    barmode='overlay')\nfig_violin = go.Figure()\nfor diag, name in [(0,'No'),(1,'Yes')]:\n    fig_violin.add_trace(go.Violin(\n        y=df[df['Diagnosis']==diag][feat],\n        box_visible=True))\nst.plotly_chart(fig_hist)\nst.plotly_chart(fig_violin)", 'Feature Explorer (Histogram + Violin)')
        insight_box(
            f"The histogram shows how <strong>{selected_feat}</strong> is distributed across both "
            "diagnosis groups, while the violin plot reveals the full density shape. Look for "
            "separation between the two groups — features where the distributions barely overlap "
            "are the strongest predictors."
        )

    divider()

    # ── Box Plots — Key Features by Diagnosis ──
    st.markdown("#### Box Plots — Key Features by Diagnosis")
    if is_d1:
        box_feats = ["MMSE", "FunctionalAssessment", "ADL", "Age", "BMI", "SleepQuality"]
    else:
        box_feats = [c for c in ["Age", "Cognitive Test Score", "BMI", "Education Level"] if c in num_cols]

    if box_feats:
        n_box = len(box_feats)
        ncols_box = min(3, n_box)
        nrows_box = (n_box + ncols_box - 1) // ncols_box
        fig_box = make_subplots(rows=nrows_box, cols=ncols_box,
                                subplot_titles=box_feats[:n_box])
        for i, feat in enumerate(box_feats[:n_box]):
            row = i // ncols_box + 1
            col = i % ncols_box + 1
            for diag_val, name, color in [(0, "No", "#a78bfa"), (1, "Yes", "#7c3aed")]:
                subset = active_df[active_df["Diagnosis"] == diag_val][feat].dropna()
                fig_box.add_trace(go.Box(
                    y=subset, name=name, marker_color=color,
                    showlegend=(i == 0),
                ), row=row, col=col)
        fig_box.update_layout(**plotly_layout(
            title=f"Key Feature Distributions by Diagnosis ({'Dataset 1' if is_d1 else 'Dataset 2'})",
            height=350 * nrows_box, showlegend=True,
        ))
        st.plotly_chart(fig_box, use_container_width=True, config=plotly_config())
        if is_d1:
            show_code("fig = make_subplots(rows=nrows, cols=ncols,\n    subplot_titles=box_feats)\nfor i, feat in enumerate(box_feats):\n    for diag, color in [(0,'#a78bfa'),(1,'#7c3aed')]:\n        fig.add_trace(go.Box(\n            y=df[df['Diagnosis']==diag][feat]))\nst.plotly_chart(fig)", 'Box Plots (Key Features)')
            insight_box(
                "<strong>FunctionalAssessment and ADL show the clearest separation</strong> between "
                "diagnosed and non-diagnosed groups. Patients with Alzheimer's have notably lower "
                "Functional Assessment scores (median ~4 vs ~7) and lower ADL scores. "
                "MMSE also trends lower for positive cases, consistent with cognitive decline."
            )
        else:
            insight_box(
                "<strong>Age shows the strongest separation</strong> in Dataset 2 — older patients "
                "have higher Alzheimer's rates. Cognitive Test Score, BMI, and Education Level "
                "show less visual separation, suggesting non-linear or interaction effects."
            )

    divider()

    # ── Categorical Features — Diagnosis Rate ──
    st.markdown("#### Categorical Features — Diagnosis Rate")
    if is_d1:
        cat_map = {
            "Gender": {0: "Male", 1: "Female"},
            "Ethnicity": {0: "Caucasian", 1: "African Am.", 2: "Asian", 3: "Other"},
            "EducationLevel": {0: "None", 1: "High School", 2: "Bachelor's", 3: "Higher"},
            "Smoking": {0: "No", 1: "Yes"},
            "FamilyHistoryAlzheimers": {0: "No", 1: "Yes"},
            "Depression": {0: "No", 1: "Yes"},
        }
        cat_feats = [c for c in cat_map.keys() if c in active_df.columns]
    else:
        cat_feats = [c for c in cat_cols if c not in ["Country"] and active_df[c].nunique() <= 5][:6]
        cat_map = {}

    if cat_feats:
        cat_sel = st.selectbox("Select categorical feature:", cat_feats, key="cat_explorer")
        temp = active_df.copy()
        if cat_sel in cat_map:
            temp[cat_sel] = temp[cat_sel].map(cat_map[cat_sel]).fillna(temp[cat_sel])
        cat_rates = temp.groupby(cat_sel)["Diagnosis"].agg(["mean", "count"]).reset_index()
        cat_rates.columns = [cat_sel, "Alzheimer's Rate", "Count"]
        cat_rates["Alzheimer's Rate"] = cat_rates["Alzheimer's Rate"] * 100

        cr1, cr2 = st.columns(2)
        with cr1:
            fig_cat = px.bar(
                cat_rates, x=cat_sel, y="Alzheimer's Rate",
                color="Alzheimer's Rate",
                color_continuous_scale=["#a78bfa", "#7c3aed"],
                text=cat_rates["Alzheimer's Rate"].round(1).astype(str) + "%",
                title=f"Alzheimer's Rate by {cat_sel}",
            )
            fig_cat.update_layout(**plotly_layout(height=400, yaxis_title="Diagnosis Rate (%)", xaxis_title=""))
            fig_cat.update_traces(textposition="outside")
            st.plotly_chart(fig_cat, use_container_width=True, config=plotly_config())
        with cr2:
            fig_count = px.bar(
                cat_rates, x=cat_sel, y="Count",
                color=cat_sel, title=f"Sample Count by {cat_sel}",
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            fig_count.update_layout(**plotly_layout(height=400, yaxis_title="Count", xaxis_title="", showlegend=False))
            st.plotly_chart(fig_count, use_container_width=True, config=plotly_config())
        show_code("rates = df.groupby(cat_sel)['Diagnosis']\\\n    .mean().reset_index()\nrates['Rate'] = rates['Diagnosis'] * 100\nfig = px.bar(rates, x=cat_sel, y='Rate')\nst.plotly_chart(fig)", 'Categorical Diagnosis Rate')
        insight_box(
            f"The bar chart shows the Alzheimer's diagnosis rate across <strong>{cat_sel}</strong> "
            "categories, alongside sample counts. Relatively uniform rates across categories "
            "suggest the feature has limited standalone predictive power, while large differences "
            "indicate a strong association with diagnosis."
        )

    divider()

    # ── Symptom Prevalence Dumbbell Chart (Dataset 1 only) ──
    if is_d1:
        st.markdown("#### Symptom Prevalence — Dumbbell Chart")
        symptom_feats = ["MemoryComplaints", "BehavioralProblems", "Confusion",
                         "Disorientation", "PersonalityChanges", "DifficultyCompletingTasks", "Forgetfulness"]
        symptom_feats = [f for f in symptom_feats if f in active_df.columns]
        if symptom_feats:
            symp_df = pd.DataFrame({
                "Symptom": symptom_feats,
                "No Alzheimer's": [active_df[active_df["Diagnosis"] == 0][f].mean() * 100 for f in symptom_feats],
                "Alzheimer's": [active_df[active_df["Diagnosis"] == 1][f].mean() * 100 for f in symptom_feats],
            }).sort_values("Alzheimer's", ascending=True)

            fig_dumbbell = go.Figure()
            for _, row in symp_df.iterrows():
                fig_dumbbell.add_trace(go.Scatter(
                    x=[row["No Alzheimer's"], row["Alzheimer's"]], y=[row["Symptom"], row["Symptom"]],
                    mode="lines", line=dict(color="#d1d5db", width=2), showlegend=False,
                ))
            fig_dumbbell.add_trace(go.Scatter(
                x=symp_df["No Alzheimer's"], y=symp_df["Symptom"], mode="markers",
                marker=dict(size=12, color="#a78bfa"), name="No Alzheimer's",
            ))
            fig_dumbbell.add_trace(go.Scatter(
                x=symp_df["Alzheimer's"], y=symp_df["Symptom"], mode="markers",
                marker=dict(size=12, color="#7c3aed"), name="Alzheimer's",
            ))
            fig_dumbbell.update_layout(**plotly_layout(
                title="Symptom Prevalence by Diagnosis Group",
                height=400, xaxis_title="Prevalence (%)", yaxis_title="",
                margin=dict(l=200, t=50, b=30, r=40),
            ))
            st.plotly_chart(fig_dumbbell, use_container_width=True, config=plotly_config())
            show_code("symp_df = pd.DataFrame({\n    'Symptom': symptom_feats,\n    'No Alz': [df[df['Dx']==0][f].mean()*100\n               for f in symptom_feats],\n    'Alz': [df[df['Dx']==1][f].mean()*100\n            for f in symptom_feats],\n})\nfig = go.Figure()  # lines + scatter\nst.plotly_chart(fig)", 'Symptom Dumbbell Chart')
            insight_box(
                "<strong>MemoryComplaints and BehavioralProblems show the largest gap</strong> between "
                "diagnosed and non-diagnosed groups. The dumbbell chart makes it easy to see which "
                "symptoms are most differentiating — the wider the gap between the two dots, the "
                "more predictive that symptom is for Alzheimer's diagnosis."
            )

    # ── Country Choropleth Map (Dataset 2 only) ──
    if not is_d1:
        st.markdown("#### Country-Level Diagnosis Rates — Choropleth Map")
        if "Country" in active_df.columns:
            country_stats = active_df.groupby("Country")["Diagnosis"].agg(["mean", "count"]).reset_index()
            country_stats.columns = ["Country", "AlzRate", "Count"]
            country_stats["AlzRate"] = country_stats["AlzRate"] * 100
            country_stats = country_stats[country_stats["Count"] >= 50]

            iso_map = {
                "Argentina": "ARG", "Australia": "AUS", "Brazil": "BRA", "Canada": "CAN",
                "China": "CHN", "Colombia": "COL", "Egypt": "EGY", "France": "FRA",
                "Germany": "DEU", "India": "IND", "Indonesia": "IDN", "Italy": "ITA",
                "Japan": "JPN", "Mexico": "MEX", "Nigeria": "NGA", "South Africa": "ZAF",
                "South Korea": "KOR", "Spain": "ESP", "Sweden": "SWE", "UK": "GBR",
                "United Kingdom": "GBR", "United States": "USA", "US": "USA", "USA": "USA",
                "Norway": "NOR", "Saudi Arabia": "SAU",
                "Russia": "RUS", "Turkey": "TUR", "Thailand": "THA",
            }
            country_stats["ISO"] = country_stats["Country"].map(iso_map)
            country_stats = country_stats.dropna(subset=["ISO"])

            fig_map = px.choropleth(
                country_stats, locations="ISO", color="AlzRate",
                hover_name="Country",
                hover_data={"AlzRate": ":.1f", "Count": True, "ISO": False},
                color_continuous_scale="RdYlGn_r",
                title="Alzheimer's Diagnosis Rate by Country",
                labels={"AlzRate": "Diagnosis Rate (%)"},
            )
            fig_map.update_layout(**plotly_layout(height=500, geo=dict(showframe=False, showcoastlines=True)))
            st.plotly_chart(fig_map, use_container_width=True, config=plotly_config())
            show_code("stats = df.groupby('Country')['Diagnosis']\\\n    .agg(['mean','count'])\nfig = px.choropleth(stats,\n    locations='ISO', color='AlzRate',\n    color_continuous_scale='RdYlGn_r')\nst.plotly_chart(fig)", 'Country Choropleth Map')
            insight_box(
                "<strong>Geographic variation in diagnosis rates is visible but modest.</strong> "
                "The choropleth map shows Alzheimer's prevalence across 20 countries. No single "
                "country is a dramatic outlier, suggesting the underlying risk factors are "
                "consistent across populations and supporting model generalizability."
            )

    divider()

    # ── 1.4 Correlation Heatmap (interactive Plotly) ──
    section_header("chart", "Correlation Heatmap")
    num_for_corr = active_df.select_dtypes(include=["number"])
    if len(num_for_corr.columns) > 1:
        corr_matrix = num_for_corr.corr()
        # Mask upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        corr_masked = corr_matrix.where(~mask)

        fig_heatmap = go.Figure(data=go.Heatmap(
            z=corr_masked.values, x=corr_matrix.columns.tolist(),
            y=corr_matrix.columns.tolist(),
            colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
            text=corr_masked.round(2).values, texttemplate="%{text}",
            textfont={"size": 8 if len(corr_matrix) > 15 else 10},
            hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
        ))
        fig_heatmap.update_layout(**plotly_layout(
            title=f"Correlation Heatmap ({'Dataset 1' if is_d1 else 'Dataset 2'})",
            height=max(500, len(corr_matrix) * 22),
            xaxis=dict(tickangle=-45, tickfont=dict(size=8 if len(corr_matrix) > 15 else 10)),
            yaxis=dict(tickfont=dict(size=8 if len(corr_matrix) > 15 else 10)),
            margin=dict(l=120, b=120, t=50, r=20),
        ))
        st.plotly_chart(fig_heatmap, use_container_width=True, config=plotly_config())

        if is_d1:
            show_code("corr = df.select_dtypes('number').corr()\nmask = np.triu(np.ones_like(corr, dtype=bool), k=1)\nfig = go.Figure(data=go.Heatmap(\n    z=corr.where(~mask).values,\n    x=corr.columns, y=corr.columns,\n    colorscale='RdBu_r', zmid=0))\nst.plotly_chart(fig)", 'Correlation Heatmap')
            insight_box(
                "FunctionalAssessment (r=0.365), ADL (r=0.332), and MemoryComplaints (r=0.307) "
                "show the strongest linear correlations with Diagnosis. Lifestyle factors like BMI, "
                "smoking, and alcohol show near-zero correlation, suggesting their predictive value "
                "is limited in a linear context — though tree-based models may capture non-linear interactions."
            )
        else:
            insight_box(
                "<strong>Age (r=0.42) dominates the correlation structure</strong> in Dataset 2, "
                "while Education Level and BMI show near-zero linear correlation. This contrast "
                "with Dataset 1 highlights how feature importance varies across data sources "
                "and underscores the value of the clinically richer primary dataset."
            )


# ==============================================================================
# TAB 3 — MODEL PERFORMANCE  (4 pts)
# ==============================================================================
with tab3:
    section_header("model", "Model Performance",
                   "Comparison of all five classifiers on the held-out test set")

    # ── Dataset selector ──
    t3_is_d1 = dataset_switcher("ds_tab3")
    t3_metrics   = all_metrics    if t3_is_d1 else all_metrics_d2
    t3_params    = best_params    if t3_is_d1 else best_params_d2
    t3_comp_df   = model_comp_df  if t3_is_d1 else model_comp_df_d2
    t3_plots     = PLOTS          if t3_is_d1 else PLOTS_D2

    divider()

    # ── Data Preparation Summary ──
    section_header("data", "Data Preparation")
    if t3_is_d1:
        st.markdown("""
<div class="narrative">
<strong>Train/Test Split:</strong> 70/30 stratified split with <code>random_state=42</code>
(1,504 training / 645 test samples). Stratification ensures both sets preserve the
original class distribution (~35% positive).
<br><br>
<strong>Preprocessing:</strong> All numerical features were standardized using <code>StandardScaler</code>
(zero mean, unit variance) via a <code>ColumnTransformer</code> pipeline. Missing values were
imputed with the median strategy. The preprocessor was fitted on training data only to
prevent data leakage.
<br><br>
<strong>Class Imbalance Handling:</strong> <code>class_weight='balanced'</code> for Logistic Regression
and Decision Tree; <code>scale_pos_weight</code> for XGBoost; stratified splits for all models.
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="narrative">
<strong>Train/Test Split:</strong> 70/30 stratified split with <code>random_state=42</code>
(51,998 training / 22,285 test samples). Stratification preserves the class distribution
(~41% positive — more balanced than Dataset 1).
<br><br>
<strong>Preprocessing:</strong> Dataset 2 is heavily categorical (20 of 24 features). We applied a
<code>ColumnTransformer</code> with four branches: <code>StandardScaler</code> for 4 numerical features,
<code>OrdinalEncoder</code> for 7 binary and 8 ordinal features (with explicit category ordering
like Low &lt; Medium &lt; High), and <code>OneHotEncoder</code> for 5 nominal features (Country, Smoking
Status, etc.). This produced 51 processed features.
<br><br>
<strong>Class Imbalance Handling:</strong> Same strategy as Dataset 1 — <code>class_weight='balanced'</code>
and <code>scale_pos_weight</code>. The imbalance is milder here (58.7% / 41.3% vs 65% / 35%).
</div>
""", unsafe_allow_html=True)

    divider()

    # ── Model Comparison Table ──
    section_header("chart", "Model Comparison Summary")
    if t3_comp_df is not None:
        styled_df = t3_comp_df.copy()
        st.dataframe(
            styled_df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1-macro", "AUC-ROC"],
                color="#ede9fe"
            ).format({
                "Accuracy": "{:.4f}", "Precision": "{:.4f}",
                "Recall": "{:.4f}", "F1-macro": "{:.4f}", "AUC-ROC": "{:.4f}",
            }),
            use_container_width=True, hide_index=True,
        )
        show_code("styled = model_comp_df.style.highlight_max(\n    subset=metrics, color='#ede9fe'\n).format(lambda x: f'{x:.4f}')\nst.dataframe(styled, hide_index=True)", 'Model Comparison Table')
        if t3_is_d1:
            insight_box(
                "<strong>XGBoost achieves the highest F1-macro (0.9456) and AUC-ROC (0.9472)</strong>, "
                "narrowly edging out Random Forest (F1=0.9454, AUC=0.9434). Both tree ensembles "
                "dramatically outperform the Logistic Regression baseline (F1=0.8114), confirming that "
                "non-linear models capture important interaction effects in this clinical data. The MLP "
                "Neural Network (F1=0.8244) underperforms the tree models, likely due to the relatively "
                "small dataset size (2,149 samples) which limits deep learning effectiveness."
            )
        else:
            insight_box(
                "<strong>All five models cluster tightly between 0.71–0.72 F1-macro</strong> — a stark "
                "contrast to Dataset 1 where performance ranged from 0.81 to 0.95. Decision Tree, "
                "Random Forest, and XGBoost are essentially tied (~0.72), while Logistic Regression "
                "and MLP sit just below (~0.71). This narrow spread tells us that <strong>model choice "
                "matters far less than feature quality</strong> — Age alone accounts for ~68% of the "
                "signal in this dataset."
            )

    divider()

    # ── Bar Chart Comparison ──
    section_header("chart", "Metric Comparison (Bar Chart)")
    if t3_comp_df is not None:
        metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-macro", "AUC-ROC"]
        fig_bar = go.Figure()
        colors = ["#a78bfa", "#7c3aed", "#6d28d9", "#5b21b6", "#4c1d95"]
        for i, metric in enumerate(metrics_to_plot):
            fig_bar.add_trace(go.Bar(
                name=metric, x=t3_comp_df["Model"], y=t3_comp_df[metric],
                marker_color=colors[i], text=t3_comp_df[metric].round(3),
                textposition="outside", textfont_size=10,
            ))
        y_lo = 0.55 if not t3_is_d1 else 0.7
        fig_bar.update_layout(**plotly_layout(
            title=f"All Metrics by Model — {'Dataset 1' if t3_is_d1 else 'Dataset 2'}",
            barmode="group", height=500,
            yaxis=dict(range=[y_lo, 1.02], title="Score"),
            xaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        ))
        st.plotly_chart(fig_bar, use_container_width=True, config=plotly_config())
        show_code("fig = go.Figure()\nfor metric in ['Accuracy','Precision',\n    'Recall','F1-macro','AUC-ROC']:\n    fig.add_trace(go.Bar(\n        name=metric, x=models, y=values))\nfig.update_layout(barmode='group')\nst.plotly_chart(fig)", 'Model Comparison Bar Chart')
        if t3_is_d1:
            insight_box(
                "The grouped bar chart clearly shows the <strong>performance gap between linear and "
                "non-linear models</strong>. Logistic Regression and MLP cluster around 0.80-0.82 on most "
                "metrics, while Decision Tree, Random Forest, and XGBoost all exceed 0.93. This visual "
                "makes it easy to identify XGBoost as the overall winner across all five metrics."
            )
        else:
            insight_box(
                "Unlike Dataset 1, there is <strong>no clear performance gap</strong> between model "
                "families. All five models are compressed into a narrow 0.71–0.73 band. This visual "
                "flatness is itself informative: when the underlying signal is weak and dominated by "
                "a single feature (Age), even sophisticated ensemble methods cannot extract much more "
                "than a simple logistic regression."
            )

    divider()

    # ── Individual Model Cards ──
    section_header("model", "Individual Model Details")

    # Helper to show a model card
    def _model_card(name, t3_m, t3_p):
        if t3_m:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy",  f'{t3_m["Accuracy"]:.4f}')
            c2.metric("Precision", f'{t3_m["Precision"]:.4f}')
            c3.metric("Recall",    f'{t3_m["Recall"]:.4f}')
            c4.metric("F1-macro",  f'{t3_m["F1-macro"]:.4f}')
            c5.metric("AUC-ROC",   f'{t3_m["AUC-ROC"]:.4f}')
        if t3_p and name in t3_p:
            st.markdown("**Best Hyperparameters (5-fold CV, GridSearchCV):**")
            st.json(t3_p[name])

    # --- 2.2 Logistic Regression ---
    st.markdown("### 2.2 Logistic Regression (Baseline)")
    lr_m = next((m for m in t3_metrics if m["Model"] == "Logistic Regression"), None) if t3_metrics else None
    _model_card("Logistic Regression", lr_m, t3_params)
    show_code("lr = LogisticRegression(max_iter=1000, random_state=42,\n                           class_weight='balanced')\nlr.fit(X_train_processed, y_train)\ny_pred = lr.predict(X_test_processed)\nf1 = f1_score(y_test, y_pred, average='macro')\nauc = roc_auc_score(y_test, lr.predict_proba(X_test_processed)[:,1])", 'Logistic Regression')
    if t3_is_d1:
        insight_box("Logistic Regression serves as our <strong>linear baseline</strong>. With <code>class_weight='balanced'</code>, it achieves 82% accuracy and AUC-ROC of 0.896. The F1-macro of 0.811 indicates room for improvement.")
    else:
        insight_box("On Dataset 2, Logistic Regression achieves 71.3% accuracy — only ~1 percentage point below the tree models. This confirms that the signal is largely <strong>linear in Age</strong>, leaving little room for non-linear models to improve.")

    divider()

    # --- 2.3 Decision Tree ---
    st.markdown("### 2.3 Decision Tree (CART)")
    dt_m = next((m for m in t3_metrics if m["Model"] == "Decision Tree"), None) if t3_metrics else None
    _model_card("Decision Tree", dt_m, t3_params)
    st.markdown("**Decision Tree Visualization:**")
    safe_image(os.path.join(t3_plots, "decision_tree.png"))
    show_code("dt_grid = GridSearchCV(\n    DecisionTreeClassifier(random_state=42, class_weight='balanced'),\n    {'max_depth': [3, 5, 7, 10], 'min_samples_leaf': [5, 10, 20, 50]},\n    cv=5, scoring='f1_macro', n_jobs=-1)\ndt_grid.fit(X_train_processed, y_train)\ndt = dt_grid.best_estimator_\nplot_tree(dt, filled=True, feature_names=feature_names,\n          class_names=['No', 'Yes'], rounded=True)", 'Decision Tree (GridSearchCV + Visualization)')
    if t3_is_d1:
        insight_box("The best configuration (<code>max_depth=5, min_samples_leaf=10</code>) achieves 93.8% accuracy. The tree visualization shows FunctionalAssessment as the root split, confirming its importance.")
    else:
        insight_box("The best configuration (<code>max_depth=3, min_samples_leaf=5</code>) achieves 72.6% accuracy. The shallow depth confirms that only a few features (primarily Age) carry predictive signal.")

    divider()

    # --- 2.4 Random Forest ---
    st.markdown("### 2.4 Random Forest")
    rf_m = next((m for m in t3_metrics if m["Model"] == "Random Forest"), None) if t3_metrics else None
    _model_card("Random Forest", rf_m, t3_params)
    st.markdown("**ROC Curves:**")
    if t3_is_d1:
        safe_image(os.path.join(t3_plots, "rf_roc_curve.png"))
    else:
        safe_image(os.path.join(t3_plots, "all_roc_curves.png"))
    show_code("rf_grid = GridSearchCV(\n    RandomForestClassifier(random_state=42, class_weight='balanced'),\n    {'n_estimators': [50, 100, 200], 'max_depth': [3, 5, 8]},\n    cv=5, scoring='f1_macro', n_jobs=-1)\nrf_grid.fit(X_train_processed, y_train)\nrf = rf_grid.best_estimator_\ny_prob = rf.predict_proba(X_test_processed)[:, 1]\nfpr, tpr, _ = roc_curve(y_test, y_prob)", 'Random Forest (GridSearchCV + ROC)')
    if t3_is_d1:
        insight_box("The best configuration (200 trees, max_depth=5) achieves 95.04% accuracy and F1-macro of 0.9454. The ROC curve shows excellent discrimination with AUC=0.9434.")
    else:
        insight_box("The best configuration (200 trees, max_depth=8) achieves 72.6% accuracy and AUC=0.802. Despite 200 trees, the ensemble cannot overcome the weak feature signal.")

    divider()

    # --- 2.5 XGBoost ---
    st.markdown("### 2.5 XGBoost (Gradient Boosted Trees)")
    xgb_m = next((m for m in t3_metrics if m["Model"] == "XGBoost"), None) if t3_metrics else None
    _model_card("XGBoost", xgb_m, t3_params)
    st.markdown("**All Models ROC Curves:**")
    safe_image(os.path.join(t3_plots, "all_roc_curves.png"))
    show_code("spw = neg_count / pos_count  # scale_pos_weight\nxgb_grid = GridSearchCV(\n    XGBClassifier(random_state=42, scale_pos_weight=spw,\n                  eval_metric='logloss'),\n    {'n_estimators': [50, 100, 200],\n     'max_depth': [3, 4, 5, 6],\n     'learning_rate': [0.01, 0.05, 0.1]},\n    cv=5, scoring='f1_macro', n_jobs=-1)\nxgb_grid.fit(X_train_processed, y_train)\nxgb_model = xgb_grid.best_estimator_", 'XGBoost (GridSearchCV)')
    if t3_is_d1:
        insight_box("XGBoost achieves the <strong>highest F1-macro (0.9456) and AUC-ROC (0.9472)</strong> of all models. The combined ROC curve plot shows XGBoost's curve consistently above or equal to all other models.")
    else:
        insight_box("XGBoost achieves 72.6% accuracy and AUC=0.802 — essentially tied with Random Forest. The best configuration uses only 50 trees with max_depth=4, suggesting the model quickly saturates the available signal.")

    divider()

    # --- 2.6 MLP Neural Network ---
    st.markdown("### 2.6 MLP Neural Network (Keras)")
    mlp_m = next((m for m in t3_metrics if m["Model"] == "MLP Neural Network"), None) if t3_metrics else None
    if mlp_m:
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("Accuracy",  f'{mlp_m["Accuracy"]:.4f}')
        mc2.metric("Precision", f'{mlp_m["Precision"]:.4f}')
        mc3.metric("Recall",    f'{mlp_m["Recall"]:.4f}')
        mc4.metric("F1-macro",  f'{mlp_m["F1-macro"]:.4f}')
        mc5.metric("AUC-ROC",   f'{mlp_m["AUC-ROC"]:.4f}')
    if t3_params:
        mlp_p = t3_params.get("MLP Neural Network", t3_params.get("MLP (Tuned)", {}))
        if mlp_p:
            st.markdown("**Architecture & Hyperparameters:**")
            st.json(mlp_p)
    st.markdown("**Training History (Loss & Accuracy):**")
    safe_image(os.path.join(t3_plots, "mlp_training_history.png"))
    show_code("def build_mlp(hu=256, lr=0.01, dr=0.3):\n    m = keras.Sequential([\n        layers.Input(shape=(input_dim,)),\n        layers.Dense(hu, activation='relu'),\n        layers.Dropout(dr),\n        layers.Dense(hu, activation='relu'),\n        layers.Dropout(dr),\n        layers.Dense(1, activation='sigmoid')])\n    m.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),\n              loss='binary_crossentropy', metrics=['accuracy'])\n    return m\n\n# Grid search: hu=[64,128,256], lr=[0.001,0.01], dr=[0.2,0.3,0.5]\nfinal_mlp = build_mlp(**best_cfg)\nhistory = final_mlp.fit(X_tr, y_tr, epochs=50, batch_size=32,\n                        validation_data=(X_val, y_val), class_weight=cw)", 'MLP Neural Network (Keras)')
    if t3_is_d1:
        insight_box("The MLP achieves 84% accuracy — comparable to Logistic Regression. With only 2,149 samples, the neural network cannot find patterns beyond what simpler models capture. For tabular data of this size, gradient-boosted trees remain the gold standard.")
    else:
        insight_box("The best MLP config (h=64, lr=0.001, dropout=0.2) achieves 71.3% accuracy — the <strong>smallest network won</strong>. Larger networks (h=128, h=256) performed worse, confirming that with weak signal, additional capacity just overfits noise.")

    # MLP Tuning Results
    t3_tuning_df = mlp_tuning_df if t3_is_d1 else load_csv(os.path.join(PLOTS_D2, "mlp_tuning_results.csv"))
    if t3_tuning_df is not None:
        divider()
        st.markdown("### MLP Hyperparameter Tuning Results")
        safe_image(os.path.join(t3_plots, "mlp_tuning_results.png"))
        st.dataframe(t3_tuning_df.head(10), use_container_width=True, hide_index=True)

    divider()

    # ── Final Comparison Discussion ──
    section_header("findings", "Model Comparison Discussion")
    if t3_is_d1:
        st.markdown("""
<div class="narrative">
<strong>Overall, XGBoost is the recommended model</strong> for this Alzheimer's classification task.
It achieves the highest F1-macro (0.9456) and AUC-ROC (0.9472), with balanced precision and
recall. Random Forest is a close second (F1=0.9454) and may be preferred in settings where
model simplicity and interpretability are valued.
<br><br>
The <strong>Logistic Regression baseline</strong> (F1=0.8114) confirms that the relationship between
features and diagnosis is substantially non-linear — tree-based models capture interaction
effects (e.g., low MMSE <em>combined with</em> low ADL) that a linear model cannot represent.
<br><br>
<strong>Trade-offs:</strong> XGBoost offers the best raw performance but is less interpretable than
a single Decision Tree. We address this with SHAP analysis in the Explainability tab.
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="narrative">
<strong>No single model stands out on Dataset 2</strong> — all five classifiers achieve 71–73%
accuracy and ~0.80 AUC-ROC. This is a fundamentally different result from Dataset 1, where
XGBoost reached 95% accuracy.
<br><br>
<strong>Why?</strong> Dataset 2's features are mostly demographic and lifestyle factors with near-zero
correlation to the target. Only <strong>Age</strong> (r=0.42), <strong>Genetic Risk Factor</strong>
(r=0.19), and <strong>Family History</strong> (r=0.14) carry meaningful signal. The remaining 21
features contribute almost nothing. No amount of model complexity can overcome weak features.
<br><br>
<strong>Key takeaway:</strong> Model performance is bounded by <strong>feature quality, not model
complexity</strong>. This is a critical lesson for applied data science — investing in better
features (e.g., cognitive test scores, biomarkers) would yield far greater returns than
tuning hyperparameters on uninformative demographic data.
</div>
""", unsafe_allow_html=True)

    # ── Cross-Dataset Comparison (always shown) ──
    divider()
    section_header("chart", "Cross-Dataset Comparison")
    if all_metrics and all_metrics_d2:
        st.markdown("""
<div class="narrative">
The table below compares model performance across both datasets, revealing how
<strong>feature quality</strong> — not model architecture — determines the performance ceiling.
</div>
""", unsafe_allow_html=True)
        d1_df = pd.DataFrame(all_metrics)[["Model", "F1-macro", "AUC-ROC"]].rename(columns={"F1-macro": "D1 F1", "AUC-ROC": "D1 AUC"})
        d2_df = pd.DataFrame(all_metrics_d2)[["Model", "F1-macro", "AUC-ROC"]].rename(columns={"F1-macro": "D2 F1", "AUC-ROC": "D2 AUC"})
        cross_df = d1_df.merge(d2_df, on="Model")
        cross_df["F1 Gap"] = cross_df["D1 F1"] - cross_df["D2 F1"]
        st.dataframe(
            cross_df.style.format({"D1 F1": "{:.4f}", "D1 AUC": "{:.4f}", "D2 F1": "{:.4f}", "D2 AUC": "{:.4f}", "F1 Gap": "{:.4f}"}),
            use_container_width=True, hide_index=True,
        )
        insight_box(
            "The <strong>F1 Gap column</strong> tells the story: every model drops ~0.20 F1 points "
            "moving from Dataset 1 to Dataset 2. The gap is remarkably consistent across model "
            "types (0.10–0.23), confirming that the performance difference is driven by "
            "<strong>data quality, not model choice</strong>. Dataset 1's clinical assessments "
            "(MMSE, ADL, FunctionalAssessment) are purpose-built diagnostic instruments; "
            "Dataset 2's demographic features were never designed to predict Alzheimer's."
        )


# ==============================================================================
# TAB 4 — EXPLAINABILITY & INTERACTIVE PREDICTION  (8 pts)
# ==============================================================================
with tab4:
    section_header("brain", "Explainability & Interactive Prediction",
                   "SHAP analysis of the best model + real-time risk prediction")

    # ── Dataset selector ──
    t4_is_d1 = dataset_switcher("ds_tab4")
    t4_plots     = PLOTS     if t4_is_d1 else PLOTS_D2
    t4_shap_meta = shap_meta if t4_is_d1 else shap_meta_d2

    divider()

    # ── Part 3: SHAP Explainability ──
    st.markdown("## Part 3: SHAP Explainability (XGBoost)")
    if t4_is_d1:
        st.markdown("""
<div class="narrative">
We apply <strong>SHAP (SHapley Additive exPlanations)</strong> to the best tree-based model
(<strong>XGBoost</strong>, F1-macro=0.9456) to understand which features drive predictions and how
they influence the model's output. SHAP values are grounded in cooperative game theory and
provide consistent, locally accurate feature attributions for every prediction.
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="narrative">
We apply <strong>SHAP</strong> to Dataset 2's <strong>XGBoost</strong> model (AUC=0.802) to reveal
which features the model relies on. Given the weak overall signal, this analysis is
especially important: it confirms whether the model learned <strong>clinically meaningful
patterns</strong> or is simply memorizing Age as a proxy for risk.
</div>
""", unsafe_allow_html=True)

    divider()

    # --- SHAP Summary / Beeswarm Plot ---
    st.markdown("### SHAP Summary (Beeswarm) Plot")
    safe_image(os.path.join(t4_plots, "shap_beeswarm.png"))
    show_code("import shap\nexplainer = shap.TreeExplainer(xgb_model)\nshap_values = explainer.shap_values(X_test_df)\nshap.summary_plot(shap_values, X_test_df,\n                  feature_names=feature_names,\n                  max_display=20, show=False)", 'SHAP Beeswarm Plot')
    if t4_is_d1:
        insight_box(
            "<strong>The beeswarm plot shows every patient as a dot for each feature.</strong> "
            "FunctionalAssessment has the widest spread — low values (blue dots on the right) "
            "strongly push predictions toward Alzheimer's diagnosis. Similarly, low ADL scores "
            "and high MemoryComplaints increase predicted risk."
        )
    else:
        insight_box(
            "<strong>Age completely dominates the beeswarm plot</strong>, with a SHAP spread far "
            "wider than any other feature. Higher Age (red dots) pushes predictions strongly "
            "toward Alzheimer's. Genetic Risk Factor and Family History show modest effects. "
            "All other features are compressed near zero, confirming they contribute almost "
            "no predictive signal."
        )

    divider()

    # --- SHAP Bar Plot ---
    st.markdown("### SHAP Feature Importance (Bar Plot)")
    safe_image(os.path.join(t4_plots, "shap_bar.png"))
    show_code("shap.summary_plot(shap_values, X_test_df,\n                  plot_type='bar',\n                  feature_names=feature_names,\n                  max_display=20, show=False)", 'SHAP Feature Importance (Bar)')
    if t4_is_d1:
        insight_box(
            "<strong>FunctionalAssessment (mean |SHAP|=1.33) is the single most important feature</strong>, "
            "followed by ADL (1.10), MemoryComplaints (0.83), and MMSE (0.82). These top four "
            "are all <strong>cognitive and functional assessments</strong>. Notably, demographic "
            "features like Age (0.08) and Gender (0.003) have negligible SHAP values."
        )
    else:
        insight_box(
            "<strong>Age (mean |SHAP|=0.90) dwarfs all other features</strong>, followed by "
            "Genetic Risk Factor (0.35) and Family History (0.29). After these top three, "
            "there is a <strong>cliff to near-zero</strong>: Country dummies contribute ~0.01 each, "
            "and all lifestyle/health features are below 0.002. This is the opposite of "
            "Dataset 1, where 5–6 features had meaningful SHAP values."
        )

    divider()

    # --- SHAP Waterfall Plot ---
    st.markdown("### SHAP Waterfall Plot (Individual Prediction)")
    safe_image(os.path.join(t4_plots, "shap_waterfall.png"))
    if t4_shap_meta:
        prob = t4_shap_meta.get("waterfall_sample_prob", t4_shap_meta.get("high_risk_patient_prob", 0.93))
        show_code("y_proba = model.predict_proba(X_test)[:, 1]\nhigh_risk_idx = np.where((y_proba > 0.85) & (y_test == 1))[0][0]\nexplanation = shap.Explanation(\n    values=shap_values[high_risk_idx],\n    base_values=explainer.expected_value,\n    data=X_test_df.iloc[high_risk_idx].values,\n    feature_names=feature_names)\nshap.plots.waterfall(explanation, max_display=15, show=False)", 'SHAP Waterfall Plot')
        if t4_is_d1:
            insight_box(
                f"<strong>This waterfall explains a single high-risk prediction</strong> "
                f"(predicted probability: {prob:.1%}). Low FunctionalAssessment, low ADL, and "
                "MemoryComplaints are the primary drivers. This per-patient explanation is "
                "critical for clinical decision-making."
            )
        else:
            insight_box(
                f"<strong>This waterfall explains a high-risk prediction</strong> "
                f"(predicted probability: {prob:.1%}). The explanation is strikingly sparse: "
                "Age alone accounts for the majority of the push toward a positive diagnosis, "
                "with Genetic Risk Factor and Family History adding modest contributions. "
                "All other features are negligible."
            )

    divider()

    # --- SHAP Direction Summary ---
    st.markdown("### How Features Influence Predictions")
    if t4_is_d1:
        st.markdown("""
<div class="narrative">
<strong>FunctionalAssessment ↓ = Higher Risk:</strong> Lower functional assessment scores
strongly increase predicted Alzheimer's probability. This is the most influential feature.
<br><br>
<strong>ADL ↓ = Higher Risk:</strong> Lower Activities of Daily Living scores (difficulty with
basic self-care) are the second strongest predictor.
<br><br>
<strong>MemoryComplaints ↑ = Higher Risk:</strong> Presence of memory complaints substantially
increases predicted risk.
<br><br>
<strong>MMSE ↓ = Higher Risk:</strong> Lower Mini-Mental State Exam scores indicate cognitive
decline. These findings are <strong>clinically meaningful and actionable</strong>.
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="narrative">
<strong>Age ↑ = Higher Risk:</strong> Older age is by far the dominant predictor, accounting for
~60% of the model's total SHAP budget. Epidemiologically valid but not clinically actionable.
<br><br>
<strong>Genetic Risk Factor (APOE-ε4) = Higher Risk:</strong> Presence of the APOE-ε4 allele
adds meaningful risk, consistent with the known genetic basis of Alzheimer's.
<br><br>
<strong>Family History = Higher Risk:</strong> Captures both genetic and shared environmental factors.
<br><br>
<strong>All other features ≈ negligible:</strong> Country, BMI, Education, Smoking, Diet, Sleep —
all contribute near-zero SHAP values. The dataset lacks the <strong>clinical depth</strong>
(e.g., cognitive tests, biomarkers) needed for accurate population-level screening.
</div>
""", unsafe_allow_html=True)

    divider()
    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════════
    # INTERACTIVE PREDICTION
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("## Interactive Risk Prediction")
    st.markdown("""
<div class="narrative">
Use the controls below to input patient characteristics and get a real-time prediction
from any of the five trained models. The app loads <strong>pre-trained models</strong> from disk
(no retraining occurs). The input form adapts to the selected dataset's features.
</div>
""", unsafe_allow_html=True)

    # Model selector
    pred_model_name = st.selectbox(
        "Select Model for Prediction",
        list(MODEL_FILES.keys()),
        index=3,  # default to XGBoost
        help="Choose which trained model to use for the prediction"
    )

    # Load selected model and preprocessor
    if t4_is_d1:
        pred_model = load_model(MODEL_FILES[pred_model_name])
        preprocessor = load_model("preprocessor.joblib")
    else:
        pred_model = load_model_d2(MODEL_FILES[pred_model_name])
        preprocessor = load_model_d2("preprocessor.joblib")

    if pred_model is None or preprocessor is None:
        st.error("Model or preprocessor file not found.")
    else:
        st.markdown("### Patient Characteristics")
        defaults = (train_defaults if t4_is_d1 else train_defaults_d2) or {}

        if t4_is_d1:
            # ── Dataset 1 inputs (clinical features) ──
            fc1, fc2, fc3, fc4 = st.columns(4)
            with fc1:
                inp_func = st.slider("Functional Assessment", 0.0, 10.0, float(defaults.get("FunctionalAssessment", 5.0)), 0.1, help="Score 0-10; lower = more impaired")
                inp_mmse = st.slider("MMSE Score", 0.0, 30.0, float(defaults.get("MMSE", 15.0)), 0.5, help="Mini-Mental State Exam")
                inp_age = st.slider("Age", 60, 90, int(defaults.get("Age", 75)))
                inp_bmi = st.slider("BMI", 15.0, 40.0, float(defaults.get("BMI", 28.0)), 0.1)
            with fc2:
                inp_adl = st.slider("ADL Score", 0.0, 10.0, float(defaults.get("ADL", 5.0)), 0.1, help="Activities of Daily Living")
                inp_memory = st.selectbox("Memory Complaints", [0, 1], index=int(defaults.get("MemoryComplaints", 0)), format_func=lambda x: "Yes" if x else "No")
                inp_behav = st.selectbox("Behavioral Problems", [0, 1], index=int(defaults.get("BehavioralProblems", 0)), format_func=lambda x: "Yes" if x else "No")
                inp_confusion = st.selectbox("Confusion", [0, 1], index=int(defaults.get("Confusion", 0)), format_func=lambda x: "Yes" if x else "No")
            with fc3:
                inp_sleep = st.slider("Sleep Quality", 4.0, 10.0, float(defaults.get("SleepQuality", 7.0)), 0.1)
                inp_phys = st.slider("Physical Activity", 0.0, 10.0, float(defaults.get("PhysicalActivity", 5.0)), 0.1)
                inp_diet = st.slider("Diet Quality", 0.0, 10.0, float(defaults.get("DietQuality", 5.0)), 0.1)
                inp_alcohol = st.slider("Alcohol Consumption", 0.0, 20.0, float(defaults.get("AlcoholConsumption", 10.0)), 0.5)
            with fc4:
                inp_sbp = st.slider("Systolic BP", 90, 180, int(defaults.get("SystolicBP", 133)))
                inp_dbp = st.slider("Diastolic BP", 60, 120, int(defaults.get("DiastolicBP", 91)))
                inp_chol = st.slider("Total Cholesterol", 150.0, 300.0, float(defaults.get("CholesterolTotal", 226.0)), 1.0)
                inp_gender = st.selectbox("Gender", [0, 1], index=int(defaults.get("Gender", 1)), format_func=lambda x: "Male" if x else "Female")

            feature_names = [
                "Age", "Gender", "Ethnicity", "EducationLevel", "BMI", "Smoking",
                "AlcoholConsumption", "PhysicalActivity", "DietQuality", "SleepQuality",
                "FamilyHistoryAlzheimers", "CardiovascularDisease", "Diabetes", "Depression",
                "HeadInjury", "Hypertension", "SystolicBP", "DiastolicBP", "CholesterolTotal",
                "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides", "MMSE",
                "FunctionalAssessment", "MemoryComplaints", "BehavioralProblems", "ADL",
                "Confusion", "Disorientation", "PersonalityChanges",
                "DifficultyCompletingTasks", "Forgetfulness",
            ]
            input_vals = {k: defaults.get(k, 0) for k in feature_names}
            input_vals.update({
                "Age": inp_age, "Gender": inp_gender, "BMI": inp_bmi,
                "AlcoholConsumption": inp_alcohol, "PhysicalActivity": inp_phys,
                "DietQuality": inp_diet, "SleepQuality": inp_sleep,
                "SystolicBP": inp_sbp, "DiastolicBP": inp_dbp,
                "CholesterolTotal": inp_chol, "MMSE": inp_mmse,
                "FunctionalAssessment": inp_func, "MemoryComplaints": inp_memory,
                "BehavioralProblems": inp_behav, "ADL": inp_adl,
                "Confusion": inp_confusion,
            })
            input_df = pd.DataFrame([input_vals])[feature_names]

        else:
            # ── Dataset 2 inputs (demographic/lifestyle features) ──
            d2_info = data_info_d2 or {}
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                inp_age2 = st.slider("Age", 50, 94, int(defaults.get("Age", 72)), key="d2_age")
                inp_edu = st.slider("Education Level (years)", 0, 19, int(defaults.get("Education Level", 10)), key="d2_edu")
                inp_bmi2 = st.slider("BMI", 18.5, 35.0, float(defaults.get("BMI", 26.8)), 0.1, key="d2_bmi")
                inp_cog = st.slider("Cognitive Test Score", 30, 99, int(defaults.get("Cognitive Test Score", 65)), key="d2_cog")
                inp_gender2 = st.selectbox("Gender", ["Female", "Male"], index=0, key="d2_gender")
                inp_country = st.selectbox("Country", sorted(["Argentina","Australia","Brazil","Canada","China","France","Germany","India","Italy","Japan","Mexico","Norway","Russia","Saudi Arabia","South Africa","South Korea","Spain","Sweden","UK","USA"]), index=6, key="d2_country")
            with fc2:
                inp_genetic = st.selectbox("Genetic Risk Factor (APOE-ε4)", ["No", "Yes"], key="d2_genetic")
                inp_family = st.selectbox("Family History of Alzheimer's", ["No", "Yes"], key="d2_family")
                inp_diabetes = st.selectbox("Diabetes", ["No", "Yes"], key="d2_diabetes")
                inp_hyper = st.selectbox("Hypertension", ["No", "Yes"], key="d2_hyper")
                inp_chol2 = st.selectbox("Cholesterol Level", ["Normal", "High"], key="d2_chol")
                inp_smoking = st.selectbox("Smoking Status", ["Never", "Former", "Current"], key="d2_smoking")
                inp_alcohol2 = st.selectbox("Alcohol Consumption", ["Never", "Occasionally", "Regularly"], key="d2_alcohol")
            with fc3:
                inp_phys2 = st.selectbox("Physical Activity Level", ["Low", "Medium", "High"], key="d2_phys")
                inp_depr = st.selectbox("Depression Level", ["Low", "Medium", "High"], key="d2_depr")
                inp_sleep2 = st.selectbox("Sleep Quality", ["Poor", "Average", "Good"], index=2, key="d2_sleep")
                inp_diet2 = st.selectbox("Dietary Habits", ["Unhealthy", "Average", "Healthy"], index=1, key="d2_diet")
                inp_urban = st.selectbox("Urban vs Rural Living", ["Rural", "Urban"], key="d2_urban")
                inp_employ = st.selectbox("Employment Status", ["Employed", "Retired", "Unemployed"], key="d2_employ")
                inp_marital = st.selectbox("Marital Status", ["Married", "Single", "Widowed"], key="d2_marital")

            # Build D2 feature vector — raw columns, preprocessor handles encoding
            d2_raw_cols = [
                "Age", "Education Level", "BMI", "Cognitive Test Score",
                "Gender", "Diabetes", "Hypertension", "Cholesterol Level",
                "Urban vs Rural Living",
            ]
            # Add columns with special characters dynamically
            d2_info_feats = d2_info.get("binary_features", []) if d2_info else []
            family_col = next((c for c in d2_info_feats if "Family" in c), "Family History of Alzheimer's")
            genetic_col = next((c for c in d2_info_feats if "Genetic" in c), "Genetic Risk Factor (APOE-ε4 allele)")
            ordinal_cols = d2_info.get("ordinal_features", []) if d2_info else []
            nominal_cols = d2_info.get("nominal_features", []) if d2_info else []
            all_raw_cols = (d2_info.get("numerical_features", []) +
                           d2_info.get("binary_features", []) +
                           d2_info.get("ordinal_features", []) +
                           d2_info.get("nominal_features", []))

            input_vals = {k: defaults.get(k, "") for k in all_raw_cols}
            input_vals.update({
                "Age": inp_age2, "Education Level": inp_edu, "BMI": inp_bmi2,
                "Cognitive Test Score": inp_cog, "Gender": inp_gender2,
                "Diabetes": inp_diabetes, "Hypertension": inp_hyper,
                "Cholesterol Level": inp_chol2, "Urban vs Rural Living": inp_urban,
                family_col: inp_family, genetic_col: inp_genetic,
                "Physical Activity Level": inp_phys2, "Depression Level": inp_depr,
                "Air Pollution Exposure": defaults.get("Air Pollution Exposure", "Medium"),
                "Social Engagement Level": defaults.get("Social Engagement Level", "Medium"),
                "Income Level": defaults.get("Income Level", "Medium"),
                "Stress Levels": defaults.get("Stress Levels", "Medium"),
                "Sleep Quality": inp_sleep2, "Dietary Habits": inp_diet2,
                "Country": inp_country, "Smoking Status": inp_smoking,
                "Alcohol Consumption": inp_alcohol2,
                "Employment Status": inp_employ, "Marital Status": inp_marital,
            })
            input_df = pd.DataFrame([input_vals])[all_raw_cols]

        if st.button("Run Prediction", type="primary", use_container_width=True):
            try:
                X_processed = preprocessor.transform(input_df)
                pred_class = int(pred_model.predict(X_processed)[0])
                if hasattr(pred_model, "predict_proba"):
                    pred_prob = float(pred_model.predict_proba(X_processed)[0][1])
                else:
                    pred_prob = float(pred_class)

                divider()
                st.markdown("### Prediction Result")
                rc1, rc2, rc3 = st.columns(3)
                with rc1:
                    label = "Alzheimer's Detected" if pred_class == 1 else "No Alzheimer's Detected"
                    color = "#dc2626" if pred_class == 1 else "#16a34a"
                    st.markdown(f"""
                    <div style="background:#1a1a1a;border-radius:12px;padding:2rem;text-align:center;border:2px solid {color};">
                        <div style="font-size:0.8rem;font-weight:600;color:{color};text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;">Prediction</div>
                        <div style="font-size:1.8rem;font-weight:800;color:white;">{label}</div>
                    </div>""", unsafe_allow_html=True)
                with rc2:
                    st.markdown(f"""
                    <div style="background:#1a1a1a;border-radius:12px;padding:2rem;text-align:center;border:1px solid #374151;">
                        <div style="font-size:0.8rem;font-weight:600;color:#c4b5fd;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;">Probability</div>
                        <div style="font-size:2.8rem;font-weight:800;color:white;">{pred_prob:.1%}</div>
                    </div>""", unsafe_allow_html=True)
                with rc3:
                    if pred_prob >= 0.7:
                        tier, tier_color = "HIGH RISK", "#dc2626"
                    elif pred_prob >= 0.4:
                        tier, tier_color = "MODERATE RISK", "#d97706"
                    else:
                        tier, tier_color = "LOW RISK", "#16a34a"
                    st.markdown(f"""
                    <div style="background:#1a1a1a;border-radius:12px;padding:2rem;text-align:center;border:2px solid {tier_color};">
                        <div style="font-size:0.8rem;font-weight:600;color:{tier_color};text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;">Risk Tier</div>
                        <div style="font-size:1.8rem;font-weight:800;color:white;">{tier}</div>
                    </div>""", unsafe_allow_html=True)

                divider()
                st.markdown("### SHAP Explanation for This Prediction")
                try:
                    import shap
                    if "XGBoost" in pred_model_name or "Random Forest" in pred_model_name or "Decision Tree" in pred_model_name:
                        explainer = shap.TreeExplainer(pred_model)
                        shap_values = explainer.shap_values(X_processed)
                    else:
                        st.info("SHAP waterfall is only available for tree-based models.")
                        shap_values = None

                    if shap_values is not None:
                        import matplotlib
                        matplotlib.use("Agg")
                        import matplotlib.pyplot as plt

                        if isinstance(shap_values, list):
                            sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
                        else:
                            sv = shap_values

                        proc_feat_names = (data_info if t4_is_d1 else data_info_d2 or {}).get("feature_names", [])
                        exp = shap.Explanation(
                            values=sv[0] if sv.ndim > 1 else sv,
                            base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1 else explainer.expected_value,
                            data=X_processed[0] if hasattr(X_processed, '__getitem__') else X_processed,
                            feature_names=proc_feat_names if proc_feat_names else None,
                        )
                        fig_wf, ax_wf = plt.subplots(figsize=(10, 8))
                        shap.plots.waterfall(exp, max_display=12, show=False)
                        st.pyplot(plt.gcf())
                        plt.close()

                        insight_box(
                            "This waterfall plot shows how each feature contributed to <strong>this specific "
                            "prediction</strong>. Red bars push toward Alzheimer's, blue bars push away."
                        )
                except Exception as e:
                    st.info(f"SHAP waterfall could not be generated for this model type: {e}")

            except Exception as e:
                st.error(f"Prediction error: {e}")
                import traceback
                st.code(traceback.format_exc())

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("""
<div class="app-footer">
    <strong>MSIS 522 — Analytics & Machine Learning</strong><br>
    Alzheimer's Disease Classification Project<br>
    Dataset 1: Rabie El Kharoua (2024) &middot; <em>Alzheimer's Disease Dataset</em> &middot; DOI: 10.34740/kaggle/dsv/8668279<br>
    Dataset 2: ysamide &middot; <em>AlzheimersPrediction</em> &middot; <a href="https://huggingface.co/datasets/ysamide/AlzheimersPrediction" style="color:var(--text-muted);">Hugging Face Datasets</a><br>
    Built with Streamlit &middot; scikit-learn &middot; XGBoost &middot; Keras/TensorFlow &middot; SHAP
</div>
""", unsafe_allow_html=True)
