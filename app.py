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
html, body, [class*="st-"] { font-family: 'Inter', -apple-system, sans-serif !important; }
.stApp { background: var(--bg) !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.stDeployButton, #MainMenu, footer, div[data-testid="stDecoration"] { display: none !important; visibility: hidden; }
button[title="View fullscreen"] { display: none !important; }
.hero { background: #1a1a1a; border-radius: 12px; padding: 2.5rem; margin-bottom: 1.5rem; position: relative; overflow: hidden; border: 1px solid #374151; }
.hero::before { content: ''; position: absolute; top: -50%; right: -20%; width: 400px; height: 400px; background: radial-gradient(circle, rgba(124,58,237,0.12) 0%, transparent 70%); border-radius: 50%; }
.hero h1 { color: white; font-size: 2.2rem; font-weight: 800; margin: 0 0 0.5rem 0; letter-spacing: -0.02em; position: relative; z-index: 1; }
.hero p { color: rgba(255,255,255,0.85); font-size: 1.05rem; font-weight: 400; margin: 0; max-width: 650px; line-height: 1.6; position: relative; z-index: 1; }
.hero-badge { display: inline-flex; align-items: center; gap: 6px; background: rgba(124,58,237,0.2); border: 1px solid rgba(124,58,237,0.3); border-radius: 100px; padding: 6px 16px; color: #c4b5fd; font-size: 0.72rem; font-weight: 600; margin-bottom: 1rem; text-transform: uppercase; letter-spacing: 0.05em; position: relative; z-index: 1; }
.section-header { display: flex; align-items: center; gap: 12px; margin: 1.5rem 0 1rem 0; padding-bottom: 0.75rem; border-bottom: 1px solid var(--border); }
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
.divider { height: 1px; background: linear-gradient(90deg, transparent, var(--border), transparent); margin: 1.25rem 0; }
.app-footer { text-align: center; padding: 2rem 0 1rem 0; color: var(--text-muted); font-size: 0.78rem; border-top: 1px solid var(--border); margin-top: 3rem; }
.insight-box { background: #faf5ff; border-left: 4px solid #7c3aed; border-radius: 0 8px 8px 0; padding: 0.75rem 1.25rem; margin: 1rem 0; }
.insight-box p { margin: 0; font-size: 0.88rem; color: #374151; line-height: 1.6; }
.insight-box strong { color: #1a1a1a; }
.narrative { font-size: 0.95rem; color: var(--text-secondary); line-height: 1.7; max-width: 800px; margin-bottom: 1.5rem; }
.narrative strong { color: var(--text-primary); }
.stTabs [data-baseweb="tab-list"] { gap: 8px; background: #f9fafb; padding: 4px; border-radius: 12px; border: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 20px; font-weight: 600; font-size: 0.88rem; color: var(--text-muted); }
.stTabs [aria-selected="true"] { background: white !important; color: var(--accent) !important; box-shadow: var(--shadow-sm); }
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

def svg_icon(name):
    return f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS.get(name, "")}</svg>'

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

def safe_image(path, caption=None):
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)

def plotly_config():
    return dict(displayModeBar=False)

def plotly_layout(**kwargs):
    defaults = dict(font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=50, b=30, l=40, r=20))
    defaults.update(kwargs)
    return defaults

# ── Sidebar: Show Code Toggle ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="font-size:1.1rem;font-weight:800;color:var(--text-primary);letter-spacing:-0.01em;">Alzheimer\'s Classification</div><div style="font-size:0.78rem;color:var(--text-muted);margin-top:0.2rem;">ML Research Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")
    SHOW_CODE = st.toggle("\U0001f50d Show Code Behind Figures", value=False,
                           help="Reveal the Python code that produced each figure, table, and metric")
    st.markdown('<div style="font-size:0.72rem;color:var(--text-muted);margin-top:1rem;">Built with Streamlit, scikit-learn, XGBoost, Keras & SHAP</div>', unsafe_allow_html=True)

    """Show the Python source behind a figure/metric when the sidebar toggle is on."""
    if SHOW_CODE:
        with st.expander(f"\U0001f4bb {label}", expanded=False):
            st.code(code.strip(), language="python")

# ── Sidebar: Inspect Code Toggle ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### \U0001f9e0 Alzheimer\'s ML")
    st.markdown("---")
    SHOW_CODE = st.toggle("\U0001f50d Inspect Code", value=False,
                           help="Show the Python that produced each figure")

def show_code(code, label="View Python Code"):
    """Render a code expander when the sidebar toggle is on."""
    if SHOW_CODE:
        with st.expander(f"\U0001f4bb {label}", expanded=False):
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

# ==============================================================================
# HERO
# ==============================================================================
st.markdown("""
<div class="hero">
<div class="hero-badge">MSIS 522 \u2014 Machine Learning Research</div>
<h1>Alzheimer\u2019s Disease Classification</h1>
<p>A comprehensive ML pipeline comparing five classifiers on clinical patient data
with full explainability via SHAP analysis and interactive risk prediction.</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# TABS  (required by assignment: use st.tabs with 4 tabs)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "Executive Summary",
    "Descriptive Analytics",
    "Model Performance",
    "Explainability & Interactive Prediction",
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
    section_header("data", "Dataset at a Glance")
    d1 = dataset_info["dataset1"] if dataset_info else {}
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("#faf5ff", "#7c3aed", "\U0001f4ca", "TOTAL SAMPLES",
                    f'{d1.get("rows", 2149):,}', "Primary clinical dataset",
                    bar_pct=100), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("#f0fdf4", "#16a34a", "\U0001f9ec", "FEATURES",
                    str(d1.get("features", 32)), f'{d1.get("numerical_features",32)} numerical, {d1.get("categorical_features",0)} categorical'),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("#eff6ff", "#2563eb", "\U0001f3af", "TARGET",
                    "Binary", "Diagnosis (0=No, 1=Yes)"), unsafe_allow_html=True)
    with c4:
        pos_rate = d1.get("class_1", 760) / d1.get("rows", 2149) * 100 if d1 else 35.4
        st.markdown(metric_card("#fefce8", "#ca8a04", "\u2696\ufe0f", "POSITIVE RATE",
                    f"{pos_rate:.1f}%", f'{d1.get("class_1",760)} positive / {d1.get("class_0",1389)} negative',
                    bar_pct=pos_rate, bar_color="#ca8a04"), unsafe_allow_html=True)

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
We followed a five-step data science workflow:
<br><br>
<strong>Step 1 — Exploratory Data Analysis:</strong> Visualized distributions, correlations, and
feature-target relationships across 32 clinical features.
<br><br>
<strong>Step 2 — Data Preparation:</strong> 70/30 stratified train/test split, StandardScaler normalization,
and class-weight balancing to handle the 35%/65% imbalance.
<br><br>
<strong>Step 3 — Model Training:</strong> Built and tuned five classifiers — Logistic Regression (baseline),
Decision Tree, Random Forest, XGBoost, and an MLP Neural Network — using 5-fold
cross-validation with GridSearchCV.
<br><br>
<strong>Step 4 — Evaluation:</strong> Compared all models on Accuracy, Precision, Recall, F1-macro,
and AUC-ROC on the held-out test set.
<br><br>
<strong>Step 5 — Explainability:</strong> Applied SHAP analysis to the best tree-based model (XGBoost)
to identify the most influential features and explain individual predictions.
</div>
""", unsafe_allow_html=True)

    # ── Key Findings ──
    section_header("findings", "Key Findings")
    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        best_row = metrics_df.loc[metrics_df["F1-macro"].idxmax()]
        kc1, kc2, kc3 = st.columns(3)
        with kc1:
            st.markdown(metric_card("#f0fdf4", "#16a34a", "\U0001f3c6", "BEST MODEL",
                        best_row["Model"], f'F1-macro: {best_row["F1-macro"]:.4f}',
                        bar_pct=best_row["F1-macro"]*100, bar_color="#16a34a"), unsafe_allow_html=True)
        with kc2:
            st.markdown(metric_card("#eff6ff", "#2563eb", "\U0001f4c8", "BEST AUC-ROC",
                        f'{best_row["AUC-ROC"]:.4f}', "Area under ROC curve",
                        bar_pct=best_row["AUC-ROC"]*100, bar_color="#2563eb"), unsafe_allow_html=True)
        with kc3:
            top_feat = shap_meta.get("top_features", ["FunctionalAssessment"])[0] if shap_meta else "FunctionalAssessment"
            st.markdown(metric_card("#faf5ff", "#7c3aed", "\U0001f9e0", "TOP SHAP FEATURE",
                        top_feat, "Strongest predictor of diagnosis"), unsafe_allow_html=True)

    st.markdown("""
<div class="narrative">
<strong>XGBoost</strong> and <strong>Random Forest</strong> emerged as the top-performing models, both achieving
~95% accuracy and F1-macro scores above 0.94. The Logistic Regression baseline achieved
82% accuracy, confirming that non-linear models capture important interaction effects in this
clinical data. SHAP analysis revealed that <strong>FunctionalAssessment</strong>, <strong>ADL</strong> (Activities of
Daily Living), <strong>MemoryComplaints</strong>, and <strong>MMSE</strong> (Mini-Mental State Exam) are the four
most influential predictors — all clinically meaningful features that support the model's
validity and trustworthiness.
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
    ds_choice = st.radio("Select Dataset", ["Dataset 1: Clinical (2,149 rows)", "Dataset 2: Prediction (74,283 rows)"],
                         horizontal=True, key="ds_tab2")
    is_d1 = "Dataset 1" in ds_choice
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
    with st.expander("Preview raw data"):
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
                "United Kingdom": "GBR", "United States": "USA", "US": "USA",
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

    # ── Data Preparation Summary ──
    section_header("data", "Data Preparation")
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

    divider()

    # ── Model Comparison Table ──
    section_header("chart", "Model Comparison Summary")
    if model_comp_df is not None:
        styled_df = model_comp_df.copy()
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
        insight_box(
            "<strong>XGBoost achieves the highest F1-macro (0.9456) and AUC-ROC (0.9472)</strong>, "
            "narrowly edging out Random Forest (F1=0.9454, AUC=0.9434). Both tree ensembles "
            "dramatically outperform the Logistic Regression baseline (F1=0.8114), confirming that "
            "non-linear models capture important interaction effects in this clinical data. The MLP "
            "Neural Network (F1=0.8017) underperforms the tree models, likely due to the relatively "
            "small dataset size (2,149 samples) which limits deep learning effectiveness."
        )

    divider()

    # ── Bar Chart Comparison ──
    section_header("chart", "Metric Comparison (Bar Chart)")
    if model_comp_df is not None:
        metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-macro", "AUC-ROC"]
        fig_bar = go.Figure()
        colors = ["#a78bfa", "#7c3aed", "#6d28d9", "#5b21b6", "#4c1d95"]
        for i, metric in enumerate(metrics_to_plot):
            fig_bar.add_trace(go.Bar(
                name=metric, x=model_comp_df["Model"], y=model_comp_df[metric],
                marker_color=colors[i], text=model_comp_df[metric].round(3),
                textposition="outside", textfont_size=10,
            ))
        fig_bar.update_layout(**plotly_layout(
            title="All Metrics by Model",
            barmode="group", height=500,
            yaxis=dict(range=[0.7, 1.02], title="Score"),
            xaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        ))
        st.plotly_chart(fig_bar, use_container_width=True, config=plotly_config())
        show_code("fig = go.Figure()\nfor metric in ['Accuracy','Precision',\n    'Recall','F1-macro','AUC-ROC']:\n    fig.add_trace(go.Bar(\n        name=metric, x=models, y=values))\nfig.update_layout(barmode='group')\nst.plotly_chart(fig)", 'Model Comparison Bar Chart')
        insight_box(
            "The grouped bar chart clearly shows the <strong>performance gap between linear and "
            "non-linear models</strong>. Logistic Regression and MLP cluster around 0.80-0.82 on most "
            "metrics, while Decision Tree, Random Forest, and XGBoost all exceed 0.93. This visual "
            "makes it easy to identify XGBoost as the overall winner across all five metrics."
        )

    divider()

    # ── Individual Model Cards ──
    section_header("model", "Individual Model Details")

    # --- 2.2 Logistic Regression ---
    st.markdown("### 2.2 Logistic Regression (Baseline)")
    if all_metrics:
        lr_m = next((m for m in all_metrics if m["Model"] == "Logistic Regression"), None)
        if lr_m:
            lc1, lc2, lc3, lc4, lc5 = st.columns(5)
            lc1.metric("Accuracy", f'{lr_m["Accuracy"]:.4f}')
            lc2.metric("Precision", f'{lr_m["Precision"]:.4f}')
            lc3.metric("Recall", f'{lr_m["Recall"]:.4f}')
            lc4.metric("F1-macro", f'{lr_m["F1-macro"]:.4f}')
            lc5.metric("AUC-ROC", f'{lr_m["AUC-ROC"]:.4f}')
    if best_params and "Logistic Regression" in best_params:
        st.markdown("**Hyperparameters:**")
        st.json(best_params["Logistic Regression"])
    show_code("lr = LogisticRegression(\n    max_iter=1000, random_state=42,\n    class_weight='balanced')\nlr.fit(X_train, y_train)\ny_pred = lr.predict(X_test)\naccuracy = accuracy_score(y_test, y_pred)\nf1 = f1_score(y_test, y_pred, average='macro')", 'Logistic Regression Metrics')
    insight_box(
        "Logistic Regression serves as our <strong>linear baseline</strong>. With "
        "<code>class_weight='balanced'</code> and <code>max_iter=1000</code>, it achieves "
        "82% accuracy and an AUC-ROC of 0.896. While respectable, the F1-macro of 0.811 "
        "indicates room for improvement, especially on precision for the minority class."
    )

    divider()

    # --- 2.3 Decision Tree ---
    st.markdown("### 2.3 Decision Tree (CART)")
    if all_metrics:
        dt_m = next((m for m in all_metrics if m["Model"] == "Decision Tree"), None)
        if dt_m:
            dc1, dc2, dc3, dc4, dc5 = st.columns(5)
            dc1.metric("Accuracy", f'{dt_m["Accuracy"]:.4f}')
            dc2.metric("Precision", f'{dt_m["Precision"]:.4f}')
            dc3.metric("Recall", f'{dt_m["Recall"]:.4f}')
            dc4.metric("F1-macro", f'{dt_m["F1-macro"]:.4f}')
            dc5.metric("AUC-ROC", f'{dt_m["AUC-ROC"]:.4f}')
    if best_params and "Decision Tree" in best_params:
        st.markdown("**Best Hyperparameters (5-fold CV, GridSearchCV):**")
        st.json(best_params["Decision Tree"])
    st.markdown("**Decision Tree Visualization:**")
    safe_image(os.path.join(PLOTS, "decision_tree.png"))
    show_code("from sklearn.tree import plot_tree\ndt_grid = GridSearchCV(\n    DecisionTreeClassifier(random_state=42),\n    {'max_depth':[3,5,7,10],\n     'min_samples_leaf':[5,10,20,50]},\n    cv=5, scoring='f1_macro')\nplot_tree(dt_grid.best_estimator_,\n    filled=True, feature_names=features)", 'Decision Tree Visualization')
    insight_box(
        "The Decision Tree was tuned via <strong>5-fold cross-validation</strong> with GridSearchCV "
        "over <code>max_depth=[3,5,7,10]</code> and <code>min_samples_leaf=[5,10,20,50]</code>. "
        "The best configuration (<code>max_depth=5, min_samples_leaf=10</code>) achieves 93.8% "
        "accuracy. The tree visualization shows that FunctionalAssessment is the root split, "
        "confirming its importance as the top predictor."
    )

    divider()

    # --- 2.4 Random Forest ---
    st.markdown("### 2.4 Random Forest")
    if all_metrics:
        rf_m = next((m for m in all_metrics if m["Model"] == "Random Forest"), None)
        if rf_m:
            rc1, rc2, rc3, rc4, rc5 = st.columns(5)
            rc1.metric("Accuracy", f'{rf_m["Accuracy"]:.4f}')
            rc2.metric("Precision", f'{rf_m["Precision"]:.4f}')
            rc3.metric("Recall", f'{rf_m["Recall"]:.4f}')
            rc4.metric("F1-macro", f'{rf_m["F1-macro"]:.4f}')
            rc5.metric("AUC-ROC", f'{rf_m["AUC-ROC"]:.4f}')
    if best_params and "Random Forest" in best_params:
        st.markdown("**Best Hyperparameters (5-fold CV, GridSearchCV):**")
        st.json(best_params["Random Forest"])
    st.markdown("**ROC Curve:**")
    safe_image(os.path.join(PLOTS, "rf_roc_curve.png"))
    show_code("from sklearn.metrics import roc_curve, auc\ny_prob = rf.predict_proba(X_test)[:,1]\nfpr, tpr, _ = roc_curve(y_test, y_prob)\nplt.plot(fpr, tpr,\n    label=f'RF (AUC={auc(fpr,tpr):.4f})')", 'Random Forest ROC Curve')
    insight_box(
        "Random Forest was tuned over <code>n_estimators=[50,100,200]</code> and "
        "<code>max_depth=[3,5,8]</code> with <code>class_weight='balanced'</code>. "
        "The best configuration (200 trees, max_depth=5) achieves 95.04% accuracy and "
        "F1-macro of 0.9454. The ROC curve shows excellent discrimination with AUC=0.9434, "
        "indicating the model correctly ranks positive cases above negative ones in 94.3% of cases."
    )

    divider()

    # --- 2.5 XGBoost ---
    st.markdown("### 2.5 XGBoost (Gradient Boosted Trees)")
    if all_metrics:
        xgb_m = next((m for m in all_metrics if m["Model"] == "XGBoost"), None)
        if xgb_m:
            xc1, xc2, xc3, xc4, xc5 = st.columns(5)
            xc1.metric("Accuracy", f'{xgb_m["Accuracy"]:.4f}')
            xc2.metric("Precision", f'{xgb_m["Precision"]:.4f}')
            xc3.metric("Recall", f'{xgb_m["Recall"]:.4f}')
            xc4.metric("F1-macro", f'{xgb_m["F1-macro"]:.4f}')
            xc5.metric("AUC-ROC", f'{xgb_m["AUC-ROC"]:.4f}')
    if best_params and "XGBoost" in best_params:
        st.markdown("**Best Hyperparameters (5-fold CV, GridSearchCV):**")
        st.json(best_params["XGBoost"])
    st.markdown("**All Models ROC Curves:**")
    safe_image(os.path.join(PLOTS, "all_roc_curves.png"))
    show_code("for name, model in models.items():\n    y_prob = model.predict_proba(X_test)[:,1]\n    fpr, tpr, _ = roc_curve(y_test, y_prob)\n    plt.plot(fpr, tpr,\n        label=f'{name} (AUC={auc(fpr,tpr):.4f})')", 'All Models ROC Curves')
    insight_box(
        "XGBoost was tuned over <strong>three hyperparameters</strong>: "
        "<code>n_estimators=[50,100,200]</code>, <code>max_depth=[3,4,5,6]</code>, and "
        "<code>learning_rate=[0.01,0.05,0.1]</code>. The best configuration "
        "(100 trees, max_depth=5, lr=0.05) achieves the <strong>highest F1-macro (0.9456) "
        "and AUC-ROC (0.9472)</strong> of all models. The combined ROC curve plot shows XGBoost's "
        "curve consistently above or equal to all other models across all threshold values."
    )

    divider()

    # --- 2.6 MLP Neural Network ---
    st.markdown("### 2.6 MLP Neural Network")
    if all_metrics:
        mlp_m = next((m for m in all_metrics if m["Model"] == "MLP Neural Network"), None)
        if mlp_m:
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("Accuracy", f'{mlp_m["Accuracy"]:.4f}')
            mc2.metric("Precision", f'{mlp_m["Precision"]:.4f}')
            mc3.metric("Recall", f'{mlp_m["Recall"]:.4f}')
            mc4.metric("F1-macro", f'{mlp_m["F1-macro"]:.4f}')
            mc5.metric("AUC-ROC", f'{mlp_m["AUC-ROC"]:.4f}')
    if best_params:
        mlp_p = best_params.get("MLP Neural Network", best_params.get("MLP (Tuned)", {}))
        if mlp_p:
            st.markdown("**Architecture & Hyperparameters:**")
            st.json(mlp_p)
    st.markdown("**Training History (Loss & Accuracy):**")
    safe_image(os.path.join(PLOTS, "mlp_training_history.png"))
    show_code("# Keras Sequential MLP\nmodel = keras.Sequential([\n    layers.Dense(256, activation='relu'),\n    layers.Dropout(0.3),\n    layers.Dense(256, activation='relu'),\n    layers.Dropout(0.3),\n    layers.Dense(1, activation='sigmoid')])\nmodel.compile(optimizer='adam',\n    loss='binary_crossentropy')\nhistory = model.fit(X, y, epochs=50)", 'MLP Training History')
    insight_box(
        "The MLP has two hidden layers of 256 units each with ReLU activation, dropout "
        "regularization (0.3), and a sigmoid output layer for binary classification. It was "
        "trained with Adam optimizer and binary cross-entropy loss. Despite proper architecture, "
        "the MLP achieves only 82% accuracy — comparable to Logistic Regression. This is likely "
        "because the dataset (2,149 samples) is too small for deep learning to find patterns "
        "beyond what simpler models capture."
    )

    # MLP Tuning Results (Bonus)
    if mlp_tuning_df is not None:
        divider()
        st.markdown("### Bonus: MLP Hyperparameter Tuning Results")
        safe_image(os.path.join(PLOTS, "mlp_tuning_results.png"))
        st.dataframe(mlp_tuning_df.head(10), use_container_width=True, hide_index=True)
        show_code("# Grid search over:\n#   hidden_units: [64, 128, 256]\n#   learning_rate: [0.001, 0.01]\n#   dropout_rate: [0.2, 0.3, 0.5]\ntuning_df = pd.read_csv(\n    'plots/mlp_tuning_results.csv')\nst.dataframe(tuning_df.head(10))", 'MLP Tuning Results')
        insight_box(
            "<strong>Bonus (1 pt):</strong> We performed grid search over hidden layer sizes "
            "[64, 128, 256], learning rates [0.001, 0.01], and dropout rates [0.2, 0.3, 0.5]. "
            "The best configuration (256 units, lr=0.01, dropout=0.3) was selected based on "
            "validation F1-macro. The tuning results show diminishing returns beyond 128 units, "
            "confirming that model capacity is not the bottleneck — data volume is."
        )

    divider()

    # ── Final Comparison Paragraph ──
    section_header("findings", "Model Comparison Discussion")
    st.markdown("""
<div class="narrative">
<strong>Overall, XGBoost is the recommended model</strong> for this Alzheimer's classification task.
It achieves the highest F1-macro (0.9456) and AUC-ROC (0.9472), with balanced precision and
recall. Random Forest is a close second (F1=0.9454) and may be preferred in settings where
model simplicity and interpretability are valued, since individual trees can be inspected.
<br><br>
The <strong>Logistic Regression baseline</strong> (F1=0.8114) confirms that the relationship between
features and diagnosis is substantially non-linear — tree-based models capture interaction
effects (e.g., low MMSE <em>combined with</em> low ADL) that a linear model cannot represent.
<br><br>
The <strong>MLP Neural Network</strong> (F1=0.8017) underperforms despite having sufficient model
capacity. With only 2,149 training samples, the neural network cannot learn robust
representations and is prone to overfitting. For tabular data of this size, gradient-boosted
trees remain the gold standard.
<br><br>
<strong>Trade-offs:</strong> XGBoost offers the best raw performance but is less interpretable than
a single Decision Tree. We address this with SHAP analysis in the Explainability tab.
Random Forest provides a good balance of performance and robustness. Logistic Regression,
while weakest, offers full coefficient interpretability and may be preferred in
regulatory contexts requiring transparent models.
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# TAB 4 — EXPLAINABILITY & INTERACTIVE PREDICTION  (8 pts)
# ==============================================================================
with tab4:
    section_header("brain", "Explainability & Interactive Prediction",
                   "SHAP analysis of the best model + real-time risk prediction")

    # ── Part 3: SHAP Explainability ──
    st.markdown("## Part 3: SHAP Explainability (XGBoost)")
    st.markdown("""
<div class="narrative">
We apply <strong>SHAP (SHapley Additive exPlanations)</strong> to the best tree-based model
(<strong>XGBoost</strong>, F1-macro=0.9456) to understand which features drive predictions and how
they influence the model's output. SHAP values are grounded in cooperative game theory and
provide consistent, locally accurate feature attributions for every prediction.
</div>
""", unsafe_allow_html=True)

    divider()

    # --- SHAP Summary / Beeswarm Plot ---
    st.markdown("### SHAP Summary (Beeswarm) Plot")
    safe_image(os.path.join(PLOTS, "shap_beeswarm.png"))
    show_code('import shap\nexplainer = shap.TreeExplainer(xgb_model)\nshap_values = explainer.shap_values(X_test)\nshap.summary_plot(shap_values, X_test,\n    feature_names=feature_names)', 'SHAP Beeswarm Plot')
    insight_box(
        "<strong>The beeswarm plot shows every patient as a dot for each feature.</strong> "
        "Color indicates the feature value (red=high, blue=low), and horizontal position "
        "shows the SHAP impact on prediction. FunctionalAssessment has the widest spread, "
        "meaning it has the most variable impact across patients. Low FunctionalAssessment "
        "values (blue dots on the right) strongly push predictions toward Alzheimer's diagnosis. "
        "Similarly, low ADL scores and high MemoryComplaints increase predicted risk."
    )

    divider()

    # --- SHAP Bar Plot ---
    st.markdown("### SHAP Feature Importance (Bar Plot)")
    if shap_imp_df is not None:
        top_shap = shap_imp_df.head(10).copy()
        fig_shap_bar = go.Figure(go.Bar(
            x=top_shap["Mean_Abs_SHAP"].values[::-1],
            y=top_shap["Feature"].values[::-1],
            orientation="h",
            marker_color="#7c3aed",
            text=top_shap["Mean_Abs_SHAP"].values[::-1].round(3),
            textposition="outside",
        ))
        fig_shap_bar.update_layout(**plotly_layout(
            title="Top 10 Features by Mean |SHAP Value|",
            height=450, xaxis_title="Mean |SHAP Value|", yaxis_title="",
            margin=dict(l=180, t=50, b=30, r=40),
        ))
        st.plotly_chart(fig_shap_bar, use_container_width=True, config=plotly_config())
    else:
        safe_image(os.path.join(PLOTS, "shap_bar.png"))

    show_code("top = shap_imp_df.head(10)\nfig = go.Figure(go.Bar(\n    x=top['Mean_Abs_SHAP'][::-1],\n    y=top['Feature'][::-1],\n    orientation='h',\n    marker_color='#7c3aed'))\nst.plotly_chart(fig)", 'SHAP Feature Importance Bar')
    insight_box(
        "<strong>FunctionalAssessment (mean |SHAP|=1.33) is the single most important feature</strong>, "
        "followed by ADL (1.10), MemoryComplaints (0.83), and MMSE (0.82). These top four features "
        "are all <strong>cognitive and functional assessments</strong> — clinically validated indicators "
        "of Alzheimer's progression. BehavioralProblems ranks 5th (0.67). Notably, demographic "
        "features like Age (0.08), Gender (0.003), and Ethnicity (0.009) have negligible SHAP "
        "values, confirming the model does not rely on protected characteristics."
    )

    divider()

    # --- SHAP Waterfall Plot ---
    st.markdown("### SHAP Waterfall Plot (Individual Prediction)")
    safe_image(os.path.join(PLOTS, "shap_waterfall.png"))
    if shap_meta:
        prob = shap_meta.get("high_risk_patient_prob", 0.97)
        show_code('high_risk = np.argmax(\n    xgb.predict_proba(X_test)[:,1])\nexp = shap.Explanation(\n    values=shap_values[high_risk],\n    base_values=explainer.expected_value,\n    feature_names=feature_names)\nshap.plots.waterfall(exp, max_display=15)', 'SHAP Waterfall Plot')
        insight_box(
            f"<strong>This waterfall plot explains a single high-risk prediction</strong> "
            f"(predicted probability: {prob:.1%}). Starting from the base value (population average), "
            "each bar shows how a feature pushes the prediction up (red) or down (blue). "
            "For this patient, low FunctionalAssessment (+1.8), low ADL (+1.2), and presence of "
            "MemoryComplaints (+0.9) are the primary drivers toward a positive diagnosis. "
            "This type of per-patient explanation is critical for clinical decision-making — "
            "a physician can see <em>exactly why</em> the model flagged this patient."
        )

    divider()

    # --- SHAP Direction Summary ---
    st.markdown("### How Features Influence Predictions")
    st.markdown("""
<div class="narrative">
Based on the SHAP analysis, here is how the top features influence the model:
<br><br>
<strong>FunctionalAssessment \u2193 = Higher Risk:</strong> Lower functional assessment scores
(indicating reduced ability to perform complex tasks) strongly increase predicted
Alzheimer's probability. This is the single most influential feature.
<br><br>
<strong>ADL \u2193 = Higher Risk:</strong> Lower Activities of Daily Living scores (difficulty with
basic self-care) are the second strongest predictor of diagnosis.
<br><br>
<strong>MemoryComplaints \u2191 = Higher Risk:</strong> Presence of memory complaints substantially
increases predicted risk, consistent with clinical understanding.
<br><br>
<strong>MMSE \u2193 = Higher Risk:</strong> Lower Mini-Mental State Exam scores indicate cognitive
decline and push predictions toward positive diagnosis.
<br><br>
<strong>BehavioralProblems \u2191 = Higher Risk:</strong> Behavioral changes are a known early
indicator of neurodegeneration.
<br><br>
These findings are <strong>clinically meaningful and actionable</strong>. A healthcare decision-maker
can use this model knowing it relies on validated clinical indicators, not spurious
correlations. The model supports — rather than replaces — clinical judgment.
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
(no retraining occurs). After prediction, a SHAP waterfall plot is generated to explain
the individual result.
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
    pred_model = load_model(MODEL_FILES[pred_model_name])
    preprocessor = load_model("preprocessor.joblib")

    if pred_model is None or preprocessor is None:
        st.error("Model or preprocessor file not found. Please ensure all .joblib files are in the models/ directory.")
    else:
        # Build input form using top SHAP features + key demographics
        st.markdown("### Patient Characteristics")

        # Use train_defaults for default values
        defaults = train_defaults if train_defaults else {}

        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            inp_func = st.slider("Functional Assessment", 0.0, 10.0,
                                 float(defaults.get("FunctionalAssessment", 5.0)), 0.1,
                                 help="Score 0-10; lower = more impaired")
            inp_mmse = st.slider("MMSE Score", 0.0, 30.0,
                                 float(defaults.get("MMSE", 15.0)), 0.5,
                                 help="Mini-Mental State Exam; lower = more impaired")
            inp_age = st.slider("Age", 60, 90,
                                int(defaults.get("Age", 75)),
                                help="Patient age in years")
            inp_bmi = st.slider("BMI", 15.0, 40.0,
                                float(defaults.get("BMI", 28.0)), 0.1)
        with fc2:
            inp_adl = st.slider("ADL Score", 0.0, 10.0,
                                float(defaults.get("ADL", 5.0)), 0.1,
                                help="Activities of Daily Living; lower = more impaired")
            inp_memory = st.selectbox("Memory Complaints", [0, 1],
                                      index=int(defaults.get("MemoryComplaints", 0)),
                                      format_func=lambda x: "Yes" if x else "No")
            inp_behav = st.selectbox("Behavioral Problems", [0, 1],
                                     index=int(defaults.get("BehavioralProblems", 0)),
                                     format_func=lambda x: "Yes" if x else "No")
            inp_confusion = st.selectbox("Confusion", [0, 1],
                                         index=int(defaults.get("Confusion", 0)),
                                         format_func=lambda x: "Yes" if x else "No")
        with fc3:
            inp_sleep = st.slider("Sleep Quality", 4.0, 10.0,
                                  float(defaults.get("SleepQuality", 7.0)), 0.1)
            inp_phys = st.slider("Physical Activity", 0.0, 10.0,
                                 float(defaults.get("PhysicalActivity", 5.0)), 0.1)
            inp_diet = st.slider("Diet Quality", 0.0, 10.0,
                                 float(defaults.get("DietQuality", 5.0)), 0.1)
            inp_alcohol = st.slider("Alcohol Consumption", 0.0, 20.0,
                                    float(defaults.get("AlcoholConsumption", 10.0)), 0.5)
        with fc4:
            inp_sbp = st.slider("Systolic BP", 90, 180,
                                int(defaults.get("SystolicBP", 133)))
            inp_dbp = st.slider("Diastolic BP", 60, 120,
                                int(defaults.get("DiastolicBP", 91)))
            inp_chol = st.slider("Total Cholesterol", 150.0, 300.0,
                                 float(defaults.get("CholesterolTotal", 226.0)), 1.0)
            inp_gender = st.selectbox("Gender", [0, 1],
                                      index=int(defaults.get("Gender", 1)),
                                      format_func=lambda x: "Male" if x else "Female")

        # Build full feature vector (32 features in correct order)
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

        # Start with defaults, override with user inputs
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

        if st.button("\U0001f52c  Run Prediction", type="primary", use_container_width=True):
            try:
                X_processed = preprocessor.transform(input_df)

                # Get prediction and probability
                pred_class = int(pred_model.predict(X_processed)[0])
                if hasattr(pred_model, "predict_proba"):
                    pred_prob = float(pred_model.predict_proba(X_processed)[0][1])
                elif hasattr(pred_model, "decision_function"):
                    from scipy.special import expit
                    pred_prob = float(expit(pred_model.decision_function(X_processed)[0]))
                else:
                    pred_prob = float(pred_class)

                # Display result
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

                # SHAP waterfall for this prediction
                divider()
                st.markdown("### SHAP Explanation for This Prediction")
                try:
                    import shap
                    if "XGBoost" in pred_model_name or "Random Forest" in pred_model_name or "Decision Tree" in pred_model_name:
                        explainer = shap.TreeExplainer(pred_model)
                        shap_values = explainer.shap_values(X_processed)
                    else:
                        explainer = shap.Explainer(pred_model, preprocessor.transform(df1.drop(columns=["Diagnosis", "DoctorInCharge", "PatientID"], errors="ignore").head(100)))
                        shap_values = explainer.shap_values(X_processed)

                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt

                    if isinstance(shap_values, list):
                        sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
                    else:
                        sv = shap_values

                    exp = shap.Explanation(
                        values=sv[0] if sv.ndim > 1 else sv,
                        base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1 else explainer.expected_value,
                        data=X_processed[0] if hasattr(X_processed, '__getitem__') else X_processed,
                        feature_names=feature_names,
                    )
                    fig_wf, ax_wf = plt.subplots(figsize=(10, 8))
                    shap.plots.waterfall(exp, max_display=12, show=False)
                    st.pyplot(plt.gcf())
                    plt.close()

                    insight_box(
                        "This waterfall plot shows how each feature contributed to <strong>this specific "
                        "patient's prediction</strong>. Red bars push the prediction toward Alzheimer's "
                        "(positive class), blue bars push away. The final prediction is the sum of the "
                        "base value plus all feature contributions."
                    )
                except Exception as e:
                    st.info(f"SHAP waterfall could not be generated for this model type: {e}")
                    st.markdown("*SHAP waterfall plots work best with tree-based models (Decision Tree, Random Forest, XGBoost).*")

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
    Dataset: Rabie El Kharoua (2024) &middot; DOI: 10.34740/kaggle/dsv/8668279<br>
    Built with Streamlit &middot; scikit-learn &middot; XGBoost &middot; SHAP
</div>
""", unsafe_allow_html=True)
