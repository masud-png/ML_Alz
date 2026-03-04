import streamlit as st
st.set_page_config(
    page_title="Alzheimer's Disease Classification",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🧠</text></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
PLOTS = os.path.join(BASE, "plots")

# ── CSS ────────────────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

:root {
    --bg: #F8FAFC;
    --card: #FFFFFF;
    --border: #E2E8F0;
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #94A3B8;
    --accent: #2563EB;
    --accent-light: #DBEAFE;
    --accent-dark: #1D4ED8;
    --success: #059669;
    --success-light: #D1FAE5;
    --warning: #D97706;
    --danger: #DC2626;
    --gradient-1: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%);
    --gradient-2: linear-gradient(135deg, #059669 0%, #2563EB 100%);
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.04);
    --shadow-md: 0 4px 12px rgba(0,0,0,0.06);
    --shadow-lg: 0 8px 30px rgba(0,0,0,0.08);
    --radius: 16px;
}
html, body, [class*="st-"] { font-family: 'Inter', -apple-system, sans-serif !important; }
.stApp { background: var(--bg) !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.stDeployButton, #MainMenu, footer, div[data-testid="stDecoration"] { display: none !important; visibility: hidden; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

.hero {
    background: var(--gradient-1);
    border-radius: 24px;
    padding: 3rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%; right: -20%;
    width: 500px; height: 500px;
    background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero h1 {
    color: white; font-size: 2.2rem; font-weight: 800;
    margin: 0 0 0.5rem 0; letter-spacing: -0.02em;
    position: relative; z-index: 1;
}
.hero p {
    color: rgba(255,255,255,0.85); font-size: 1.05rem; font-weight: 400;
    margin: 0; max-width: 650px; line-height: 1.6;
    position: relative; z-index: 1;
}
.hero-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(255,255,255,0.15); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.2); border-radius: 100px;
    padding: 6px 16px; color: white; font-size: 0.78rem;
    font-weight: 500; margin-bottom: 1rem;
    position: relative; z-index: 1;
}

.section-header {
    display: flex; align-items: center; gap: 12px;
    margin: 2.5rem 0 1.25rem 0; padding-bottom: 0.75rem;
    border-bottom: 2px solid var(--accent-light);
}
.section-icon {
    width: 40px; height: 40px; background: var(--accent-light);
    border-radius: 12px; display: flex; align-items: center;
    justify-content: center; color: var(--accent); font-size: 1.2rem;
    flex-shrink: 0;
}
.section-title { font-size: 1.4rem; font-weight: 700; color: var(--text-primary); margin: 0; }
.section-sub { font-size: 0.85rem; color: var(--text-secondary); margin: 0; }

.bento {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 1.5rem;
    box-shadow: var(--shadow-sm); transition: all 0.2s ease;
}
.bento:hover { box-shadow: var(--shadow-md); border-color: #CBD5E1; }

.metric-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 1.25rem 1.5rem;
    box-shadow: var(--shadow-sm); transition: all 0.25s ease;
}
.metric-card:hover { box-shadow: var(--shadow-md); transform: translateY(-2px); }
.metric-icon {
    width: 42px; height: 42px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; margin-bottom: 0.75rem;
}
.metric-label {
    font-size: 0.72rem; font-weight: 600; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.2rem;
}
.metric-value {
    font-size: 1.8rem; font-weight: 800; color: var(--text-primary);
    letter-spacing: -0.02em; line-height: 1; margin-bottom: 0.15rem;
}
.metric-sub { font-size: 0.78rem; color: var(--text-secondary); }
.metric-bar {
    width: 100%; height: 4px; background: #F1F5F9;
    border-radius: 2px; margin-top: 0.75rem; overflow: hidden;
}
.metric-bar-fill {
    height: 100%; border-radius: 2px;
    transition: width 1.5s cubic-bezier(0.4, 0, 0.2, 1);
}

.progress-wrap { margin: 0.4rem 0; }
.progress-top {
    display: flex; justify-content: space-between;
    font-size: 0.78rem; margin-bottom: 4px;
}
.progress-name { color: var(--text-secondary); font-weight: 500; }
.progress-val { color: var(--text-primary); font-weight: 700; }
.progress-track {
    width: 100%; height: 8px; background: #F1F5F9;
    border-radius: 4px; overflow: hidden;
}
.progress-fill {
    height: 100%; border-radius: 4px; background: var(--gradient-1);
    transition: width 1.5s cubic-bezier(0.4, 0, 0.2, 1);
}

.model-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 1.25rem;
    box-shadow: var(--shadow-sm); transition: all 0.2s ease;
}
.model-card:hover { box-shadow: var(--shadow-md); transform: translateY(-1px); }
.model-card.best { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent), var(--shadow-md); }
.model-name {
    font-size: 0.95rem; font-weight: 600; color: var(--text-primary);
    margin-bottom: 0.75rem; display: flex; align-items: center; gap: 8px;
}
.badge-best {
    font-size: 0.6rem; font-weight: 700; background: var(--accent);
    color: white; padding: 2px 8px; border-radius: 100px;
    text-transform: uppercase; letter-spacing: 0.05em;
}
.model-metric-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.35rem 0; border-bottom: 1px solid #F8FAFC;
}
.model-metric-row:last-child { border-bottom: none; }
.mmr-label { font-size: 0.76rem; color: var(--text-muted); font-weight: 500; }
.mmr-val { font-size: 0.82rem; font-weight: 700; color: var(--text-primary); }

.risk-card {
    border-radius: var(--radius); padding: 2rem; text-align: center;
}
.risk-high { background: linear-gradient(135deg, #DC2626 0%, #B91C1C 100%); color: white; }
.risk-low { background: linear-gradient(135deg, #059669 0%, #047857 100%); color: white; }
.risk-label {
    font-size: 0.8rem; font-weight: 600; opacity: 0.9;
    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.5rem;
}
.risk-value { font-size: 2.8rem; font-weight: 800; line-height: 1; margin-bottom: 0.25rem; }
.risk-sub { font-size: 0.88rem; opacity: 0.85; }

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 2rem 0;
}

.app-footer {
    text-align: center; padding: 2rem 0 1rem 0;
    color: var(--text-muted); font-size: 0.78rem;
    border-top: 1px solid var(--border); margin-top: 3rem;
}

.insight-box {
    background: var(--accent-light); border-left: 4px solid var(--accent);
    border-radius: 0 12px 12px 0; padding: 1rem 1.25rem;
    margin: 1rem 0;
}
.insight-box p { margin: 0; font-size: 0.88rem; color: var(--text-primary); line-height: 1.6; }
.insight-box strong { color: var(--accent-dark); }

div[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow-sm) !important;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
def icon(name):
    return f'<span class="material-symbols-outlined" style="font-size:inherit;vertical-align:middle;">{name}</span>'

def section_header(icon_name, title, subtitle=""):
    sub_html = f'<p class="section-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f"""
    <div class="section-header">
        <div class="section-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS.get(icon_name, "")}</svg>
        </div>
        <div>
            <h2 class="section-title">{title}</h2>
            {sub_html}
        </div>
    </div>
    """, unsafe_allow_html=True)

ICONS = {
    "overview": '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>',
    "data": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "chart": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    "model": '<path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
    "brain": '<path d="M9.5 2A5.5 5.5 0 0 0 5 6a5 5 0 0 0-1 3c0 2 1.5 3.5 3 4.5V22h4V2z"/><path d="M14.5 2A5.5 5.5 0 0 1 19 6a5 5 0 0 1 1 3c0 2-1.5 3.5-3 4.5V22h-4V2z"/>',
    "predict": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "trophy": '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
}

def metric_card(icon_bg, icon_color, svg_icon, label, value, sub="", bar_pct=None, bar_color="#2563EB"):
    bar_html = ""
    if bar_pct is not None:
        bar_html = f'''
        <div class="metric-bar">
            <div class="metric-bar-fill" style="width:{bar_pct}%;background:{bar_color};"></div>
        </div>'''
    return f"""
    <div class="metric-card">
        <div class="metric-icon" style="background:{icon_bg};color:{icon_color};">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{svg_icon}</svg>
        </div>
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
        {bar_html}
    </div>"""

def progress_bar(name, value, max_val=100, fmt="{:.1f}%"):
    pct = (value / max_val) * 100 if max_val else 0
    return f"""
    <div class="progress-wrap">
        <div class="progress-top">
            <span class="progress-name">{name}</span>
            <span class="progress-val">{fmt.format(value)}</span>
        </div>
        <div class="progress-track">
            <div class="progress-fill" style="width:{pct}%;"></div>
        </div>
    </div>"""

def insight_box(text):
    st.markdown(f'<div class="insight-box"><p>{text}</p></div>', unsafe_allow_html=True)

def divider():
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ── Data Loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_datasets():
    df1 = pd.read_csv(os.path.join(BASE, "alzheimers_data.csv"))
    df2 = pd.read_csv(os.path.join(BASE, "alzheimers_prediction_dataset.csv"))
    return df1, df2

@st.cache_data
def load_json(filename):
    path = os.path.join(PLOTS, filename)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

@st.cache_data
def load_csv(filename):
    path = os.path.join(PLOTS, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

@st.cache_resource
def load_model(name):
    path = os.path.join(MODELS, name)
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_data
def load_data_info():
    return load_json("data_info.json")

@st.cache_data
def load_metrics():
    return load_json("all_metrics.json")

@st.cache_data
def load_shap_meta():
    return load_json("shap_meta.json")

@st.cache_data
def load_train_defaults():
    return load_json("train_defaults.json")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

df1, df2 = load_datasets()
data_info = load_data_info()
all_metrics = load_metrics()
shap_meta = load_shap_meta()
train_defaults = load_train_defaults()
corr_df = load_csv("correlation_analysis.csv")
model_comp = load_csv("model_comparison.csv")
mlp_hist = load_csv("mlp_training_history.csv")

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">Machine Learning Research</div>
    <h1>Alzheimer's Disease Classification</h1>
    <p>A comprehensive machine learning pipeline comparing five classifiers on clinical patient data,
    with full explainability via SHAP analysis and interactive risk prediction.</p>
</div>
""", unsafe_allow_html=True)

# ── Overview Metrics ───────────────────────────────────────────────────────────
section_header("overview", "Project Overview", "Key figures from the analysis pipeline")

best_model_name = "XGBoost"
best_acc = 95.04
n_features = 32
n_models = 5

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(metric_card(
        "#DBEAFE", "#2563EB",
        '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
        "Total Patients", f"{len(df1):,}",
        f"Dataset 1 clinical records",
        bar_pct=100, bar_color="#2563EB"
    ), unsafe_allow_html=True)
with c2:
    st.markdown(metric_card(
        "#D1FAE5", "#059669",
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
        "Best Accuracy", f"{best_acc}%",
        f"{best_model_name} classifier",
        bar_pct=best_acc, bar_color="#059669"
    ), unsafe_allow_html=True)
with c3:
    st.markdown(metric_card(
        "#FEF3C7", "#D97706",
        '<line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
        "Clinical Features", f"{n_features}",
        "Numerical input variables",
        bar_pct=100, bar_color="#D97706"
    ), unsafe_allow_html=True)
with c4:
    st.markdown(metric_card(
        "#EDE9FE", "#7C3AED",
        '<path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
        "Models Trained", f"{n_models}",
        "LR, DT, RF, XGB, MLP",
        bar_pct=100, bar_color="#7C3AED"
    ), unsafe_allow_html=True)

divider()

# ── Dataset Explorer ───────────────────────────────────────────────────────────
section_header("data", "Dataset Explorer", "Two clinical datasets used in this study")

tab_d1, tab_d2 = st.tabs(["Dataset 1  —  Clinical Records", "Dataset 2  —  Extended Population"])

for tab, df, name, idx in [(tab_d1, df1, "Clinical Records", "1"), (tab_d2, df2, "Extended Population", "2")]:
    with tab:
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.markdown(f"""<div class="bento">
                <div style="font-size:0.75rem;color:var(--text-muted);font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Samples</div>
                <div style="font-size:1.6rem;font-weight:800;color:var(--text-primary);">{len(df):,}</div>
            </div>""", unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""<div class="bento">
                <div style="font-size:0.75rem;color:var(--text-muted);font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Features</div>
                <div style="font-size:1.6rem;font-weight:800;color:var(--text-primary);">{df.shape[1]}</div>
            </div>""", unsafe_allow_html=True)
        with mc3:
            missing = df.isnull().sum().sum()
            st.markdown(f"""<div class="bento">
                <div style="font-size:0.75rem;color:var(--text-muted);font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Missing Values</div>
                <div style="font-size:1.6rem;font-weight:800;color:{'var(--success)' if missing==0 else 'var(--danger)'};">{missing}</div>
            </div>""", unsafe_allow_html=True)

        with st.expander(f"Preview first 8 rows of Dataset {idx}"):
            st.dataframe(df.head(8), use_container_width=True, hide_index=True)

divider()

# ── Descriptive Analytics ──────────────────────────────────────────────────────
section_header("chart", "Descriptive Analytics", "Interactive exploration of feature distributions and correlations")

# Target distribution
target_col = "Diagnosis" if "Diagnosis" in df1.columns else df1.columns[-1]
target_counts = df1[target_col].value_counts().reset_index()
target_counts.columns = ["Class", "Count"]
target_counts["Label"] = target_counts["Class"].map({0: "No Alzheimer's", 1: "Alzheimer's"})
target_counts["Label"] = target_counts["Label"].fillna(target_counts["Class"].astype(str))

col_left, col_right = st.columns(2)

with col_left:
    st.markdown('<div class="bento">', unsafe_allow_html=True)
    fig_target = px.pie(
        target_counts, values="Count", names="Label",
        color_discrete_sequence=["#2563EB", "#E2E8F0"],
        hole=0.55,
    )
    fig_target.update_layout(
        title=dict(text="Target Distribution", font=dict(size=15, family="Inter", color="#0F172A")),
        font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=50, b=20, l=20, r=20), height=350,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    )
    fig_target.update_traces(textinfo="percent+label", textfont_size=12)
    st.plotly_chart(fig_target, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="bento">', unsafe_allow_html=True)
    # Age distribution
    age_col = "Age" if "Age" in df1.columns else df1.select_dtypes(include=[np.number]).columns[0]
    fig_age = px.histogram(
        df1, x=age_col, color=target_col,
        color_discrete_sequence=["#2563EB", "#DC2626"],
        barmode="overlay", opacity=0.7,
        labels={target_col: "Diagnosis", age_col: age_col},
    )
    fig_age.update_layout(
        title=dict(text=f"{age_col} Distribution by Diagnosis", font=dict(size=15, family="Inter", color="#0F172A")),
        font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=50, b=20, l=20, r=20), height=350,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        xaxis=dict(gridcolor="#F1F5F9"), yaxis=dict(gridcolor="#F1F5F9"),
    )
    st.plotly_chart(fig_age, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Correlation heatmap
st.markdown('<div class="bento" style="margin-top:1rem;">', unsafe_allow_html=True)
numeric_df = df1.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()

fig_corr = go.Figure(data=go.Heatmap(
    z=corr_matrix.values,
    x=corr_matrix.columns.tolist(),
    y=corr_matrix.columns.tolist(),
    colorscale=[[0, "#2563EB"], [0.5, "#FFFFFF"], [1, "#DC2626"]],
    zmid=0, text=np.round(corr_matrix.values, 2),
    texttemplate="%{text}", textfont=dict(size=8),
    hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
))
fig_corr.update_layout(
    title=dict(text="Feature Correlation Matrix", font=dict(size=15, family="Inter", color="#0F172A")),
    font=dict(family="Inter", size=10), plot_bgcolor="white", paper_bgcolor="white",
    margin=dict(t=50, b=20, l=20, r=20), height=500,
    xaxis=dict(tickangle=45), yaxis=dict(autorange="reversed"),
)
st.plotly_chart(fig_corr, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# Top correlated features bar chart
if not corr_df.empty and "feature" in corr_df.columns:
    st.markdown('<div class="bento" style="margin-top:1rem;">', unsafe_allow_html=True)
    # Use dataset1 correlations
    d1_corr = corr_df[corr_df["dataset"] == "dataset1"] if "dataset" in corr_df.columns else corr_df
    if not d1_corr.empty:
        d1_corr = d1_corr.sort_values("correlation", ascending=True).tail(15)
        colors = ["#DC2626" if v < 0 else "#2563EB" for v in d1_corr["correlation"]]
        fig_bar = go.Figure(go.Bar(
            x=d1_corr["correlation"], y=d1_corr["feature"],
            orientation="h", marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Correlation: %{x:.3f}<extra></extra>",
        ))
        fig_bar.update_layout(
            title=dict(text="Top Feature Correlations with Diagnosis", font=dict(size=15, family="Inter", color="#0F172A")),
            font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(t=50, b=20, l=60, r=20), height=420,
            xaxis=dict(title="Pearson Correlation", gridcolor="#F1F5F9", zeroline=True, zerolinecolor="#CBD5E1"),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Feature distributions - interactive selector
st.markdown('<div class="bento" style="margin-top:1rem;">', unsafe_allow_html=True)
num_cols = df1.select_dtypes(include=[np.number]).columns.tolist()
if target_col in num_cols:
    num_cols.remove(target_col)
selected_feat = st.selectbox("Explore feature distribution", num_cols, index=0, key="feat_explorer")
fig_dist = px.histogram(
    df1, x=selected_feat, color=target_col,
    color_discrete_sequence=["#2563EB", "#DC2626"],
    barmode="overlay", opacity=0.7, marginal="box",
    labels={target_col: "Diagnosis"},
)
fig_dist.update_layout(
    title=dict(text=f"Distribution of {selected_feat}", font=dict(size=15, family="Inter", color="#0F172A")),
    font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white",
    margin=dict(t=50, b=20, l=20, r=20), height=380,
    legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
    xaxis=dict(gridcolor="#F1F5F9"), yaxis=dict(gridcolor="#F1F5F9"),
)
st.plotly_chart(fig_dist, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

insight_box("The <strong>FunctionalAssessment</strong> and <strong>ADL</strong> (Activities of Daily Living) scores show the strongest correlation with Alzheimer's diagnosis, suggesting that functional decline is a key clinical indicator captured in this dataset.")

divider()

# ── Model Performance ──────────────────────────────────────────────────────────
section_header("model", "Model Performance", "Comparing five classifiers across key evaluation metrics")

# Model cards in bento grid
if all_metrics:
    model_order = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "MLP"]
    best_name = max(all_metrics, key=lambda k: all_metrics[k].get("accuracy", 0))

    cols = st.columns(len(model_order))
    for i, mname in enumerate(model_order):
        m = all_metrics.get(mname, {})
        is_best = (mname == best_name)
        with cols[i]:
            badge = '<span class="badge-best">Best</span>' if is_best else ""
            card_class = "model-card best" if is_best else "model-card"
            acc = m.get("accuracy", 0) * 100
            prec = m.get("precision", 0) * 100
            rec = m.get("recall", 0) * 100
            f1 = m.get("f1", 0) * 100
            st.markdown(f"""
            <div class="{card_class}">
                <div class="model-name">{mname} {badge}</div>
                <div class="model-metric-row"><span class="mmr-label">Accuracy</span><span class="mmr-val">{acc:.1f}%</span></div>
                <div class="model-metric-row"><span class="mmr-label">Precision</span><span class="mmr-val">{prec:.1f}%</span></div>
                <div class="model-metric-row"><span class="mmr-label">Recall</span><span class="mmr-val">{rec:.1f}%</span></div>
                <div class="model-metric-row"><span class="mmr-label">F1 Score</span><span class="mmr-val">{f1:.1f}%</span></div>
            </div>""", unsafe_allow_html=True)

# Interactive comparison chart
if not model_comp.empty:
    st.markdown('<div class="bento" style="margin-top:1.25rem;">', unsafe_allow_html=True)

    metric_cols_available = [c for c in ["accuracy", "precision", "recall", "f1"] if c in model_comp.columns]
    model_names = model_comp["model"].tolist() if "model" in model_comp.columns else model_comp.iloc[:, 0].tolist()

    colors_map = {"accuracy": "#2563EB", "precision": "#7C3AED", "recall": "#059669", "f1": "#D97706"}

    fig_comp = go.Figure()
    for mc in metric_cols_available:
        vals = model_comp[mc].tolist()
        vals_pct = [v * 100 if v <= 1 else v for v in vals]
        fig_comp.add_trace(go.Bar(
            name=mc.capitalize(), x=model_names, y=vals_pct,
            marker_color=colors_map.get(mc, "#2563EB"),
            text=[f"{v:.1f}%" for v in vals_pct],
            textposition="outside", textfont=dict(size=10),
            hovertemplate="<b>%{x}</b><br>" + mc.capitalize() + ": %{y:.2f}%<extra></extra>",
        ))
    fig_comp.update_layout(
        title=dict(text="Model Comparison Across Metrics", font=dict(size=15, family="Inter", color="#0F172A")),
        font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=60, b=20, l=20, r=20), height=420,
        barmode="group", yaxis=dict(range=[0, 105], gridcolor="#F1F5F9", title="Score (%)"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Accuracy progress bars
st.markdown('<div class="bento" style="margin-top:1.25rem;">', unsafe_allow_html=True)
st.markdown('<div style="font-size:0.95rem;font-weight:600;color:var(--text-primary);margin-bottom:0.75rem;">Accuracy Ranking</div>', unsafe_allow_html=True)
if all_metrics:
    sorted_models = sorted(all_metrics.items(), key=lambda x: x[1].get("accuracy", 0), reverse=True)
    bars_html = ""
    for mname, mdata in sorted_models:
        acc = mdata.get("accuracy", 0) * 100
        bars_html += progress_bar(mname, acc)
    st.markdown(bars_html, unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ROC Curves - interactive
col_roc1, col_roc2 = st.columns(2)

# Try to load ROC plot images as fallback, but first try to build interactive
with col_roc1:
    st.markdown('<div class="bento">', unsafe_allow_html=True)
    roc_img = os.path.join(PLOTS, "roc_curve_comparison.png")
    if os.path.exists(roc_img):
        st.image(roc_img, caption="ROC Curve Comparison", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_roc2:
    st.markdown('<div class="bento">', unsafe_allow_html=True)
    pr_img = os.path.join(PLOTS, "precision_recall_comparison.png")
    if os.path.exists(pr_img):
        st.image(pr_img, caption="Precision-Recall Curves", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# MLP Training History
if not mlp_hist.empty:
    st.markdown('<div class="bento" style="margin-top:1.25rem;">', unsafe_allow_html=True)
    fig_mlp = make_subplots(rows=1, cols=2, subplot_titles=("Training Loss", "Training Accuracy"))

    if "loss" in mlp_hist.columns:
        fig_mlp.add_trace(go.Scatter(
            y=mlp_hist["loss"], mode="lines", name="Train Loss",
            line=dict(color="#2563EB", width=2),
        ), row=1, col=1)
    if "val_loss" in mlp_hist.columns:
        fig_mlp.add_trace(go.Scatter(
            y=mlp_hist["val_loss"], mode="lines", name="Val Loss",
            line=dict(color="#DC2626", width=2, dash="dash"),
        ), row=1, col=1)
    if "accuracy" in mlp_hist.columns:
        fig_mlp.add_trace(go.Scatter(
            y=mlp_hist["accuracy"], mode="lines", name="Train Acc",
            line=dict(color="#2563EB", width=2),
        ), row=1, col=2)
    if "val_accuracy" in mlp_hist.columns:
        fig_mlp.add_trace(go.Scatter(
            y=mlp_hist["val_accuracy"], mode="lines", name="Val Acc",
            line=dict(color="#DC2626", width=2, dash="dash"),
        ), row=1, col=2)

    fig_mlp.update_layout(
        title=dict(text="MLP Neural Network Training History", font=dict(size=15, family="Inter", color="#0F172A")),
        font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=70, b=20, l=20, r=20), height=380,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    )
    fig_mlp.update_xaxes(title_text="Epoch", gridcolor="#F1F5F9")
    fig_mlp.update_yaxes(gridcolor="#F1F5F9")
    st.plotly_chart(fig_mlp, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

insight_box("The <strong>XGBoost</strong> classifier achieves the highest accuracy at <strong>95.04%</strong>, closely followed by Random Forest. Both ensemble methods significantly outperform the baseline Logistic Regression, demonstrating the value of non-linear modeling for this clinical classification task.")

divider()

# ── Explainability ─────────────────────────────────────────────────────────────
section_header("brain", "SHAP Explainability", "Understanding what drives model predictions using SHapley Additive exPlanations")

# SHAP feature importance as interactive bar chart
if shap_meta and "top_features" in shap_meta:
    top_feats = shap_meta["top_features"]
    feat_names = [f["feature"] for f in top_feats]
    feat_importances = [f["importance"] for f in top_feats]

    st.markdown('<div class="bento">', unsafe_allow_html=True)
    fig_shap = go.Figure(go.Bar(
        x=feat_importances[::-1],
        y=feat_names[::-1],
        orientation="h",
        marker=dict(
            color=feat_importances[::-1],
            colorscale=[[0, "#DBEAFE"], [1, "#2563EB"]],
        ),
        hovertemplate="<b>%{y}</b><br>SHAP Importance: %{x:.4f}<extra></extra>",
    ))
    fig_shap.update_layout(
        title=dict(text="SHAP Feature Importance (Global)", font=dict(size=15, family="Inter", color="#0F172A")),
        font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=50, b=20, l=20, r=20), height=max(350, len(feat_names) * 28),
        xaxis=dict(title="Mean |SHAP Value|", gridcolor="#F1F5F9"),
        yaxis=dict(title=""),
    )
    st.plotly_chart(fig_shap, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Progress bar version
    st.markdown('<div class="bento" style="margin-top:1.25rem;">', unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.95rem;font-weight:600;color:var(--text-primary);margin-bottom:0.75rem;">Top Feature Importance Breakdown</div>', unsafe_allow_html=True)
    max_imp = max(feat_importances) if feat_importances else 1
    bars_html = ""
    for fn, fi in zip(feat_names[:10], feat_importances[:10]):
        bars_html += progress_bar(fn, fi, max_val=max_imp, fmt="{:.4f}")
    st.markdown(bars_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# SHAP summary and dependence plots from saved images
shap_col1, shap_col2 = st.columns(2)
with shap_col1:
    st.markdown('<div class="bento">', unsafe_allow_html=True)
    summary_img = os.path.join(PLOTS, "shap_summary_bar.png")
    if os.path.exists(summary_img):
        st.image(summary_img, caption="SHAP Summary (Bar)", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with shap_col2:
    st.markdown('<div class="bento">', unsafe_allow_html=True)
    beeswarm_img = os.path.join(PLOTS, "shap_summary_beeswarm.png")
    if os.path.exists(beeswarm_img):
        st.image(beeswarm_img, caption="SHAP Beeswarm Plot", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

insight_box("<strong>FunctionalAssessment</strong> is the single most influential feature, followed by <strong>ADL</strong> and <strong>MemoryComplaints</strong>. These three features alone account for a significant portion of the model's decision-making, aligning with clinical understanding of Alzheimer's progression markers.")

divider()

# ── Interactive Prediction ─────────────────────────────────────────────────────
section_header("predict", "Interactive Risk Prediction", "Adjust patient parameters and get a real-time Alzheimer's risk assessment")

# Load model and preprocessor
xgb_model = load_model("boosted_tree_model.pkl")
scaler = load_model("scaler.pkl")
feature_names_file = os.path.join(MODELS, "feature_names.pkl")
if os.path.exists(feature_names_file):
    feature_names = joblib.load(feature_names_file)
else:
    feature_names = [c for c in df1.columns if c != target_col]

# Get SHAP top features for sliders
if shap_meta and "top_features" in shap_meta:
    slider_features = [f["feature"] for f in shap_meta["top_features"][:8]]
else:
    slider_features = feature_names[:8]

# Build prediction UI
st.markdown('<div class="bento bento-lg" style="margin-top:0.5rem;">', unsafe_allow_html=True)

pred_cols = st.columns(2)

with pred_cols[0]:
    st.markdown('<div style="font-size:0.95rem;font-weight:600;color:var(--text-primary);margin-bottom:1rem;">Patient Parameters</div>', unsafe_allow_html=True)

    slider_vals = {}
    # Create sliders for top features
    for feat in slider_features:
        if feat in df1.columns:
            col_data = df1[feat]
            min_v = float(col_data.min())
            max_v = float(col_data.max())
            mean_v = float(col_data.mean())
            # Use train_defaults if available
            default_v = train_defaults.get(feat, mean_v) if train_defaults else mean_v
            default_v = max(min_v, min(max_v, float(default_v)))

            if col_data.dtype in ["int64", "int32"] and max_v - min_v < 20:
                slider_vals[feat] = st.slider(
                    feat, min_value=int(min_v), max_value=int(max_v),
                    value=int(default_v), key=f"pred_{feat}"
                )
            else:
                slider_vals[feat] = st.slider(
                    feat, min_value=float(min_v), max_value=float(max_v),
                    value=float(default_v), step=(max_v - min_v) / 100,
                    key=f"pred_{feat}"
                )

with pred_cols[1]:
    # Build full feature vector
    if xgb_model is not None:
        input_data = {}
        for feat in feature_names:
            if feat in slider_vals:
                input_data[feat] = slider_vals[feat]
            elif feat in df1.columns:
                input_data[feat] = float(df1[feat].mean())
            else:
                input_data[feat] = 0.0

        input_df = pd.DataFrame([input_data])

        # Scale if scaler available
        if scaler is not None:
            try:
                input_scaled = scaler.transform(input_df[feature_names])
                input_for_pred = pd.DataFrame(input_scaled, columns=feature_names)
            except Exception:
                input_for_pred = input_df[feature_names]
        else:
            input_for_pred = input_df[feature_names]

        # Predict
        try:
            prediction = xgb_model.predict(input_for_pred)[0]
            if hasattr(xgb_model, "predict_proba"):
                proba = xgb_model.predict_proba(input_for_pred)[0]
                confidence = max(proba) * 100
                risk_pct = proba[1] * 100 if len(proba) > 1 else confidence
            else:
                confidence = 95.0
                risk_pct = 95.0 if prediction == 1 else 5.0
        except Exception as e:
            prediction = 0
            confidence = 0
            risk_pct = 0
            st.warning(f"Prediction error: {e}")

        # Display result
        is_positive = int(prediction) == 1
        risk_class = "risk-high" if is_positive else "risk-low"
        risk_label = "High Risk" if is_positive else "Low Risk"
        risk_icon = "warning" if is_positive else "check_circle"
        diagnosis_text = "Alzheimer's Detected" if is_positive else "No Alzheimer's Detected"

        st.markdown(f"""
        <div class="risk-card {risk_class}" style="margin-bottom:1.25rem;">
            <div class="risk-label">Prediction Result</div>
            <div class="risk-value">{risk_pct:.1f}%</div>
            <div class="risk-sub">{diagnosis_text} &mdash; {confidence:.1f}% confidence</div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk_pct,
            number=dict(suffix="%", font=dict(size=36, family="Inter", color="#0F172A")),
            title=dict(text="Risk Score", font=dict(size=14, family="Inter", color="#475569")),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor="#CBD5E1"),
                bar=dict(color="#DC2626" if is_positive else "#059669"),
                bgcolor="#F1F5F9",
                borderwidth=0,
                steps=[
                    dict(range=[0, 30], color="#D1FAE5"),
                    dict(range=[30, 70], color="#FEF3C7"),
                    dict(range=[70, 100], color="#FEE2E2"),
                ],
                threshold=dict(
                    line=dict(color="#0F172A", width=3),
                    thickness=0.8, value=risk_pct,
                ),
            ),
        ))
        fig_gauge.update_layout(
            font=dict(family="Inter"), paper_bgcolor="white",
            margin=dict(t=40, b=10, l=30, r=30), height=250,
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # SHAP waterfall for this prediction
        try:
            import shap
            explainer = shap.TreeExplainer(xgb_model)
            shap_values = explainer(input_for_pred)

            st.markdown('<div style="font-size:0.95rem;font-weight:600;color:var(--text-primary);margin:1rem 0 0.5rem 0;">SHAP Explanation for This Patient</div>', unsafe_allow_html=True)

            # Build interactive SHAP waterfall with plotly
            sv = shap_values[0]
            feat_shap = list(zip(feature_names, sv.values))
            feat_shap.sort(key=lambda x: abs(x[1]), reverse=True)
            top_shap = feat_shap[:10]

            shap_names = [f[0] for f in top_shap][::-1]
            shap_vals = [f[1] for f in top_shap][::-1]
            shap_colors = ["#DC2626" if v > 0 else "#2563EB" for v in shap_vals]

            fig_waterfall = go.Figure(go.Bar(
                x=shap_vals, y=shap_names, orientation="h",
                marker_color=shap_colors,
                hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
            ))
            fig_waterfall.update_layout(
                title=dict(text="Feature Contributions (SHAP)", font=dict(size=14, family="Inter", color="#0F172A")),
                font=dict(family="Inter"), plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(t=50, b=20, l=20, r=20), height=350,
                xaxis=dict(title="SHAP Value", gridcolor="#F1F5F9", zeroline=True, zerolinecolor="#CBD5E1"),
            )
            st.plotly_chart(fig_waterfall, use_container_width=True)
        except Exception:
            # Fallback: show static SHAP image
            waterfall_img = os.path.join(PLOTS, "shap_waterfall_sample.png")
            if os.path.exists(waterfall_img):
                st.image(waterfall_img, caption="SHAP Waterfall (sample)", use_container_width=True)
    else:
        st.warning("Model not found. Please ensure model files are in the models/ directory.")

st.markdown('</div>', unsafe_allow_html=True)

divider()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
    <div style="margin-bottom:0.5rem;">
        <span style="font-weight:700;color:var(--text-primary);">Alzheimer's Disease Classification</span>
        <span style="margin:0 8px;color:var(--border);">|</span>
        <span>Machine Learning Research Project</span>
    </div>
    <div>Built with Streamlit, scikit-learn, XGBoost, and SHAP</div>
</div>
""", unsafe_allow_html=True)
