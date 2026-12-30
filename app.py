"""
app.py
------
Auto Neural Network Designer — Neural Architecture Search via Genetic Algorithms.
Classification only. Supports refined light / dark theme toggle and modern dashboard UI.

Run with:  streamlit run app.py
"""

import os
import sys
from functools import partial
import time
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.append(os.path.dirname(__file__))

from core.genetic_algorithm import (init_population, create_next_generation,
                                     genome_to_label, set_seed, FitnessCache,
                                     calculate_population_diversity, run_ga_search)
from core.model_builder      import balanced_class_weights, compute_fitness, build_final_model
from core.comparator         import (run_classification_baselines,
                                     evaluate_nas_model_classification,
                                     measure_model_inference_time)
from core.ensemble           import build_final_ensemble
from core.inference          import save_model_bundle
from utils.preprocessor      import preprocess, auto_smote_applies
from utils.plotter           import (plot_fitness_over_generations, plot_architecture,
                                     plot_comparison_classification,
                                     plot_training_curve, plot_rank_table)
from utils.nn_visualizer     import get_nn_visualizer_html

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Auto-NAS Studio",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# THEME STATE
# ─────────────────────────────────────────────────────────────────────────────
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'

if 'active_df' not in st.session_state:
    st.session_state.active_df = None

if 'active_target' not in st.session_state:
    st.session_state.active_target = None

if 'dataset_source_label' not in st.session_state:
    st.session_state.dataset_source_label = None

theme = st.session_state.theme

# ─────────────────────────────────────────────────────────────────────────────
# THEME DESIGN TOKENS
# ─────────────────────────────────────────────────────────────────────────────
if theme == 'dark':
    BG             = '#080c15'
    SURFACE        = '#0f172a'
    SURFACE_HOVER  = '#1e293b'
    CARD_BG        = '#111c34'
    SIDEBAR_BG     = '#0b1120'
    BORDER         = 'rgba(255, 255, 255, 0.08)'
    BORDER_STRONG  = '#26344d'
    TEXT           = '#f1f5f9'
    TEXT_MUTED     = '#94a3b8'
    TEXT_DIM       = '#64748b'
    ACCENT         = '#6366f1'  # Indigo
    ACCENT_LIGHT   = '#818cf8'
    ACCENT_GRAD    = 'linear-gradient(135deg, #6366f1 0%, #a855f7 100%)'
    SUCCESS        = '#10b981'
    SUCCESS_BG     = 'rgba(16, 185, 129, 0.12)'
    SUCCESS_BORDER = 'rgba(16, 185, 129, 0.3)'
    WINNER_BG      = 'linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(99, 102, 241, 0.15) 100%)'
    WINNER_BORDER  = '#10b981'
    KPI_BG         = 'linear-gradient(145deg, #101c36 0%, #0d1527 100%)'
    SHADOW         = '0 8px 30px rgba(0, 0, 0, 0.35)'
    BUTTON_BG      = 'linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%)'
    BUTTON_HOVER   = 'linear-gradient(135deg, #4338ca 0%, #6d28d9 100%)'
    CODE_BG        = '#0b1222'
else:
    BG             = '#f8fafc'
    SURFACE        = '#ffffff'
    SURFACE_HOVER  = '#f1f5f9'
    CARD_BG        = '#ffffff'
    SIDEBAR_BG     = '#ffffff'
    BORDER         = '#e2e8f0'
    BORDER_STRONG  = '#cbd5e1'
    TEXT           = '#0f172a'
    TEXT_MUTED     = '#475569'
    TEXT_DIM       = '#64748b'
    ACCENT         = '#4f46e5'
    ACCENT_LIGHT   = '#6366f1'
    ACCENT_GRAD    = 'linear-gradient(135deg, #4f46e5 0%, #9333ea 100%)'
    SUCCESS        = '#059669'
    SUCCESS_BG     = 'rgba(5, 150, 105, 0.08)'
    SUCCESS_BORDER = 'rgba(5, 150, 105, 0.25)'
    WINNER_BG      = 'linear-gradient(135deg, #ecfdf5 0%, #eff6ff 100%)'
    WINNER_BORDER  = '#059669'
    KPI_BG         = '#ffffff'
    SHADOW         = '0 4px 20px rgba(0, 0, 0, 0.04)'
    BUTTON_BG      = 'linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%)'
    BUTTON_HOVER   = 'linear-gradient(135deg, #4338ca 0%, #6d28d9 100%)'
    CODE_BG        = '#f1f5f9'

# ─────────────────────────────────────────────────────────────────────────────
# MODERN STYLESHEET
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, .stApp {{
        background-color: {BG} !important;
        color: {TEXT} !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    }}

    /* Top App Bar */
    .app-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.5rem 0 1.5rem 0;
        border-bottom: 1px solid {BORDER};
        margin-bottom: 1.5rem;
    }}
    .brand-title {{
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: {ACCENT_GRAD};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
        margin: 0;
    }}
    .brand-badge {{
        background: {SUCCESS_BG};
        color: {SUCCESS};
        border: 1px solid {SUCCESS_BORDER};
        font-size: 0.72rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 999px;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-left: 10px;
        vertical-align: middle;
    }}
    .brand-subtitle {{
        color: {TEXT_MUTED};
        font-size: 0.92rem;
        margin-top: 4px;
        font-weight: 400;
    }}

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background-color: {SIDEBAR_BG} !important;
        border-right: 1px solid {BORDER} !important;
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 2rem !important;
    }}

    /* Card Containers */
    .card {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 20px;
        box-shadow: {SHADOW};
        margin-bottom: 1rem;
        transition: transform 0.15s ease, border-color 0.15s ease;
    }}
    .card:hover {{
        border-color: {BORDER_STRONG};
    }}

    /* Hero Banner */
    .hero-banner {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 16px;
        padding: 36px 32px;
        margin-bottom: 2rem;
        box-shadow: {SHADOW};
        position: relative;
        overflow: hidden;
    }}
    .hero-banner::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 3px;
        background: {ACCENT_GRAD};
    }}
    .hero-title {{
        font-size: 1.8rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.5rem;
    }}
    .hero-desc {{
        color: {TEXT_MUTED};
        font-size: 1rem;
        max-width: 720px;
        line-height: 1.6;
        margin-bottom: 1.5rem;
    }}

    /* Feature Tiles */
    .feature-tile {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 20px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        box-shadow: {SHADOW};
    }}
    .feature-icon {{
        font-size: 1.6rem;
        margin-bottom: 12px;
    }}
    .feature-name {{
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 6px;
        color: {TEXT};
    }}
    .feature-text {{
        font-size: 0.85rem;
        color: {TEXT_MUTED};
        line-height: 1.5;
        margin: 0;
    }}

    /* KPI Metric Box */
    .kpi-box {{
        background: {KPI_BG};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: {SHADOW};
        display: flex;
        flex-direction: column;
        justify-content: center;
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {TEXT_MUTED};
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-size: 1.65rem;
        font-weight: 800;
        color: {TEXT};
        letter-spacing: -0.03em;
        line-height: 1.1;
    }}
    .kpi-accent {{
        color: {ACCENT_LIGHT};
    }}
    .kpi-success {{
        color: {SUCCESS};
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: {TEXT_DIM};
        margin-top: 6px;
    }}

    /* Candidate Evolution Cards */
    .genome-card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 14px 18px;
        margin: 8px 0;
        font-size: 0.88rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.02);
    }}
    .genome-card code {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        background: {CODE_BG};
        padding: 2px 6px;
        border-radius: 4px;
        border: 1px solid {BORDER};
    }}

    /* Winner Banner */
    .winner-banner {{
        background: {WINNER_BG};
        border: 1px solid {WINNER_BORDER};
        border-radius: 16px;
        padding: 26px 32px;
        margin: 20px 0 28px 0;
        box-shadow: {SHADOW};
    }}
    .winner-title {{
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {SUCCESS};
        margin: 0 0 8px 0;
    }}
    .winner-sub {{
        font-size: 0.95rem;
        color: {TEXT};
        margin: 0;
        line-height: 1.6;
    }}

    /* Section Headers */
    .section-head {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.15rem;
        font-weight: 700;
        color: {TEXT};
        margin: 1.8rem 0 0.8rem 0;
        letter-spacing: -0.01em;
    }}
    .section-desc {{
        color: {TEXT_MUTED};
        font-size: 0.88rem;
        margin: -0.4rem 0 1.2rem 0;
    }}

    /* Modern Primary Button */
    .stButton > button {{
        background: {BUTTON_BG} !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        letter-spacing: 0.01em !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 0.65rem 1.4rem !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.3) !important;
        transition: all 0.2s ease !important;
    }}
    .stButton > button:hover {{
        background: {BUTTON_HOVER} !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45) !important;
    }}

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        border-bottom: 1px solid {BORDER};
        padding-bottom: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        font-size: 0.92rem;
        font-weight: 600;
        color: {TEXT_MUTED};
        border-radius: 6px;
        padding: 8px 16px;
        border: none;
    }}
    .stTabs [aria-selected="true"] {{
        color: {ACCENT_LIGHT} !important;
        background-color: {SURFACE_HOVER} !important;
    }}

    /* Streamlit Metric Overrides */
    div[data-testid="stMetric"] {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    }}
    div[data-testid="stMetricLabel"] {{
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        color: {TEXT_MUTED} !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
    }}
    div[data-testid="stMetricValue"] {{
        font-size: 1.4rem !important;
        font-weight: 800 !important;
        color: {TEXT} !important;
        letter-spacing: -0.02em !important;
    }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER BAR & THEME TOGGLE
# ─────────────────────────────────────────────────────────────────────────────
hdr_col_left, hdr_col_right = st.columns([10, 2])

with hdr_col_left:
    st.markdown("""
    <div class="app-header">
        <div>
            <h1 class="brand-title">🧬 Auto-NAS Studio<span class="brand-badge">AutoML v2.0</span></h1>
            <div class="brand-subtitle">Automated Neural Architecture Search & Fair Empirical Baseline Benchmarking</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with hdr_col_right:
    theme_btn_label = "🌙 Dark Mode" if theme == 'light' else "☀️ Light Mode"
    if st.button(theme_btn_label, key='theme_toggle', use_container_width=True):
        st.session_state.theme = 'dark' if theme == 'light' else 'light'
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR CONTROLS
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Dataset Configuration")

    # Benchmark dataset quick presets
    benchmark_options = ["(Custom CSV Upload)"]
    cancer_csv_path = os.path.join(os.path.dirname(__file__), "data", "breast_cancer.csv")
    digits_csv_path = os.path.join(os.path.dirname(__file__), "data", "digits.csv")
    sensor_csv_path = os.path.join(os.path.dirname(__file__), "data", "sensor_manifold.csv")
    telco_csv_path  = os.path.join(os.path.dirname(__file__), "data", "telco_churn.csv")
    wine_csv_path   = os.path.join(os.path.dirname(__file__), "data", "wine_quality.csv")
    sample_csv_path = os.path.join(os.path.dirname(__file__), "sample_dataset.csv")

    if os.path.exists(cancer_csv_path):
        benchmark_options.append("🩺 Breast Cancer (569 rows)")
    if os.path.exists(digits_csv_path):
        benchmark_options.append("🔢 Optical Digits (1,797 rows)")
    if os.path.exists(sensor_csv_path):
        benchmark_options.append("📡 Sensor Manifold (2,000 rows)")
    if os.path.exists(telco_csv_path):
        benchmark_options.append("📱 Telco Churn (7,043 rows)")
    if os.path.exists(wine_csv_path):
        benchmark_options.append("🍷 Wine Quality (1,143 rows)")
    if os.path.exists(sample_csv_path):
        benchmark_options.append("👤 Employee Promotion (40 rows)")

    selected_bench = st.selectbox("Preset Benchmark Datasets", benchmark_options, index=0)
    if selected_bench == "🩺 Breast Cancer (569 rows)" and st.session_state.get('dataset_source_label') != "breast_cancer.csv":
        st.session_state.active_df = pd.read_csv(cancer_csv_path)
        st.session_state.active_target = "diagnosis"
        st.session_state.dataset_source_label = "breast_cancer.csv"
        st.rerun()
    elif selected_bench == "🔢 Optical Digits (1,797 rows)" and st.session_state.get('dataset_source_label') != "digits.csv":
        st.session_state.active_df = pd.read_csv(digits_csv_path)
        st.session_state.active_target = "label"
        st.session_state.dataset_source_label = "digits.csv"
        st.rerun()
    elif selected_bench == "📡 Sensor Manifold (2,000 rows)" and st.session_state.get('dataset_source_label') != "sensor_manifold.csv":
        st.session_state.active_df = pd.read_csv(sensor_csv_path)
        st.session_state.active_target = "target"
        st.session_state.dataset_source_label = "sensor_manifold.csv"
        st.rerun()
    elif selected_bench == "📱 Telco Churn (7,043 rows)" and st.session_state.get('dataset_source_label') != "telco_churn.csv":
        df_telco = pd.read_csv(telco_csv_path)
        if 'customerID' in df_telco.columns:
            df_telco = df_telco.drop(columns=['customerID'])
        st.session_state.active_df = df_telco
        st.session_state.active_target = "Churn"
        st.session_state.dataset_source_label = "telco_churn.csv"
        st.rerun()
    elif selected_bench == "🍷 Wine Quality (1,143 rows)" and st.session_state.get('dataset_source_label') != "wine_quality.csv":
        st.session_state.active_df = pd.read_csv(wine_csv_path)
        st.session_state.active_target = "quality"
        st.session_state.dataset_source_label = "wine_quality.csv"
        st.rerun()
    elif selected_bench == "👤 Employee Promotion (40 rows)" and st.session_state.get('dataset_source_label') != "sample_dataset.csv":
        st.session_state.active_df = pd.read_csv(sample_csv_path)
        st.session_state.active_target = "promoted"
        st.session_state.dataset_source_label = "sample_dataset.csv"
        st.rerun()

    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"], help="Tabular dataset for classification")
    if uploaded_file is not None:
        st.session_state.active_df = pd.read_csv(uploaded_file)
        st.session_state.active_target = None
        st.session_state.dataset_source_label = uploaded_file.name

    df = st.session_state.active_df
    target_col = None

    if df is not None:
        source_name = st.session_state.dataset_source_label or "Active Dataset"
        st.success(f"**{source_name}**\n\n{df.shape[0]:,} rows × {df.shape[1]} features")

        cols = df.columns.tolist()
        default_idx = 0
        if st.session_state.active_target and st.session_state.active_target in cols:
            default_idx = cols.index(st.session_state.active_target)
        else:
            default_idx = len(cols) - 1

        target_col = st.selectbox("🎯 Target Column", cols, index=default_idx)
        st.session_state.active_target = target_col

    st.markdown("---")
    st.markdown("### 🧬 Search Budget")
    pop_size = st.slider("Population Size", min_value=4, max_value=30, value=8, step=2,
                         help="Number of candidate architectures per generation")
    generations = st.slider("Generations", min_value=2, max_value=20, value=4, step=1,
                            help="Number of evolutionary search cycles")
    epochs = st.slider("GA Epochs per Model", min_value=5, max_value=40, value=15, step=5,
                       help="Fast proxy epochs used during architecture evaluation")

    ensemble_size = st.slider("Models to Combine", min_value=1, max_value=5, value=3, step=1,
                              help="Fully trains this many of the best architectures and averages their "
                                   "predictions, if that scores better on validation data")

    st.markdown("---")
    st.markdown("### 🧪 Evolution Controls")
    top_k = st.slider("Top-K Selection", min_value=2, max_value=min(10, pop_size), value=min(4, pop_size), step=1,
                      help="Tournament winners eligible for crossover and mutation")
    mutation_rate = st.slider("Mutation Rate", min_value=0.05, max_value=0.8, value=0.25, step=0.05,
                              help="Probability of mutating layers, dropout, or optimizer")
    seed = st.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1,
                           help="Guarantees reproducible splits, initialization, and baseline execution")

    st.markdown("---")
    st.markdown("### 🛡️ Preprocessing Options")
    smote_mode = st.selectbox(
        "Class Balancing",
        options=["Auto (Class Weights)", "SMOTE", "Disabled"],
        index=0,
        help="Auto makes mistakes on the rarer class count more when a two-class target is imbalanced. "
             "SMOTE adds synthetic minority rows to the training data instead."
    )

    use_smote = smote_mode == "SMOTE"
    auto_weights = smote_mode.startswith("Auto")
    if auto_weights:
        if df is not None and target_col and target_col in df.columns:
            vc = df[target_col].dropna().value_counts(normalize=True)
            min_pct = vc.min() * 100
            if auto_smote_applies(df[target_col].dropna()):
                st.caption(f"⚖️ Minority class: **{min_pct:.1f}%** → Class weights: **ACTIVE**")
            else:
                st.caption(f"⚖️ Minority class: **{min_pct:.1f}%** → Class weights: **OFF**")
        else:
            st.caption("⚖️ Class weights are used for two-class targets if the minority class is < 25%.")
    elif use_smote:
        st.caption("⚖️ SMOTE: **FORCED ON**")
    else:
        st.caption("⚖️ Class balancing: **DISABLED**")

    st.markdown("---")
    run_button = st.button("🚀 LAUNCH ARCHITECTURE SEARCH", disabled=(df is None), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# LANDING SCREEN (WHEN NO DATASET IS LOADED)
# ─────────────────────────────────────────────────────────────────────────────
if df is None:
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">Automate Neural Network Design in Minutes</div>
        <div class="hero-desc">
            Auto-NAS applies evolutionary algorithms to discover optimal deep learning architectures for tabular datasets.
            It co-evolves layer topologies, activation functions, dropout regularization, and optimizers,
            then benchmarks the resulting model against standard Scikit-Learn algorithms on an isolated test set.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
    with col_btn1:
        if os.path.exists(cancer_csv_path):
            if st.button("🩺 Breast Cancer (569r)", use_container_width=True):
                st.session_state.active_df = pd.read_csv(cancer_csv_path)
                st.session_state.active_target = "diagnosis"
                st.session_state.dataset_source_label = "breast_cancer.csv"
                st.rerun()
    with col_btn2:
        if os.path.exists(digits_csv_path):
            if st.button("🔢 Digits (1,797r)", use_container_width=True):
                st.session_state.active_df = pd.read_csv(digits_csv_path)
                st.session_state.active_target = "label"
                st.session_state.dataset_source_label = "digits.csv"
                st.rerun()
    with col_btn3:
        if os.path.exists(sensor_csv_path):
            if st.button("📡 Sensor (2,000r)", use_container_width=True):
                st.session_state.active_df = pd.read_csv(sensor_csv_path)
                st.session_state.active_target = "target"
                st.session_state.dataset_source_label = "sensor_manifold.csv"
                st.rerun()
    with col_btn4:
        if os.path.exists(wine_csv_path):
            if st.button("🍷 Wine Quality (1,143r)", use_container_width=True):
                st.session_state.active_df = pd.read_csv(wine_csv_path)
                st.session_state.active_target = "quality"
                st.session_state.dataset_source_label = "wine_quality.csv"
                st.rerun()

    st.markdown('<div class="section-head">System Capabilities</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="feature-tile">
            <div class="feature-icon">🧬</div>
            <div class="feature-name">Genetic Search</div>
            <p class="feature-text">Discovers layer depths, hidden units, activations (ReLU, Tanh, ELU, SELU), and optimizers.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature-tile">
            <div class="feature-icon">⚡</div>
            <div class="feature-name">Dynamic Caching</div>
            <p class="feature-text">Deterministic genome hashing bypasses re-training on duplicate individuals, slashing compute by up to 40%.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="feature-tile">
            <div class="feature-icon">🛡️</div>
            <div class="feature-name">Zero-Leakage Split</div>
            <p class="feature-text">Strict 70/15/15 train/val/test isolation. Scalers, imputers, and SMOTE are fitted strictly on train data.</p>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="feature-tile">
            <div class="feature-icon">⚔️</div>
            <div class="feature-name">Fair Baselines</div>
            <p class="feature-text">Head-to-head empirical testing against Random Forest, Gradient Boosting, XGBoost, SVM, and more.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("👈 Upload your tabular CSV dataset or click **'Quick Start with Demo Dataset'** to begin.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# DATASET PREVIEW & HEALTH METRICS
# ─────────────────────────────────────────────────────────────────────────────
with st.expander("📋 Active Dataset Overview & Distribution", expanded=False):
    st.dataframe(df.head(15), use_container_width=True)

    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    c_m1.metric("Total Rows", f"{df.shape[0]:,}")
    c_m2.metric("Feature Columns", f"{df.shape[1] - 1}")
    c_m3.metric("Selected Target", target_col)
    missing_count = int(df.isna().sum().sum())
    c_m4.metric("Missing Values", f"{missing_count:,}")

# ─────────────────────────────────────────────────────────────────────────────
# RUN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
if run_button:
    # ── STEP 1: Leakage-Safe Preprocessing ──
    set_seed(seed)
    fitness_cache = FitnessCache()

    with st.spinner("⚙️ Executing zero-leakage preprocessing pipeline..."):
        try:
            X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names, preprocessor = \
                preprocess(df, target_col, 'classification', use_smote=use_smote, random_state=seed,
                           return_preprocessor=True)
        except Exception as e:
            st.error(f"Preprocessing error: {e}")
            st.stop()

    # Imbalanced data: weight the classes in the search, the final training and the baselines
    class_weight = balanced_class_weights(y_train) if auto_weights else None

    # Preprocessing Summary
    smote_badge = ""
    if use_smote:
        smote_badge = " | <b>SMOTE: Active</b>"
    elif class_weight:
        smote_badge = " | <b>Class weights: Active</b>"

    st.markdown(f"""
    <div class="genome-card">
        ✅ <b>Preprocessing Complete:</b>
        Train = <code>{len(X_train)}</code> samples |
        Val = <code>{len(X_val)}</code> samples |
        Test = <code>{len(X_test)}</code> samples |
        Features = <code>{X_train.shape[1]}</code> |
        Classes = <code>{num_classes}</code>
        {smote_badge}
    </div>
    """, unsafe_allow_html=True)

    # ── STEP 2: GA Architecture Search ──
    st.markdown('<div class="section-head">🧬 Phase 1 — Genetic Architecture Search</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-desc">Evolving {pop_size} candidates across {generations} generations with tournament selection & adaptive mutations.</div>', unsafe_allow_html=True)

    search_progress = st.progress(0)
    status_box = st.empty()
    gen_cards_container = st.container()
    realtime_chart_box = st.empty()

    def _on_genome_eval(gen, idx, total, genome, label, fitness, num_params, was_cached):
        status_box.markdown(
            f"""<div class="genome-card" style="border-left: 3px solid {ACCENT_LIGHT};">
                ⚡ <b>Gen {gen}/{generations}</b> — Evaluating candidate [{idx+1}/{total}]: <code>{label}</code>
            </div>""",
            unsafe_allow_html=True
        )

    def _on_gen_done(gen, gen_results, gen_stat, unique_stats, gen_cache_hits, best_score, best_genome, stats_so_far):
        best_g = gen_stat['best_fitness']
        avg_g  = gen_stat['avg_fitness']

        with gen_cards_container:
            with st.expander(f"📊 Generation {gen} Summary (Best: {best_g:.5f} | Avg: {avg_g:.5f})", expanded=(gen == generations)):
                for rank, r in enumerate(gen_results[:5]):
                    medal = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉" if rank == 2 else f"#{rank+1}"
                    bar_w = int((r['fitness'] / max(best_score, 0.01)) * 100)
                    cached_tag = f' &nbsp;<span style="color:{SUCCESS};font-weight:700;">⚡ CACHED</span>' if r.get('cached') else ''

                    st.markdown(f"""
                    <div class="genome-card">
                        <b>{medal} {r['label']}</b>{cached_tag}<br>
                        Validation Fitness: <b style="color:{ACCENT_LIGHT}">{r['fitness']:.5f}</b> &nbsp;|&nbsp;
                        Parameters: <code>{r['params']:,}</code>
                        <div style="height:5px;background:{BORDER};border-radius:3px;margin-top:6px;">
                            <div style="height:5px;width:{bar_w}%;background:{ACCENT_GRAD};border-radius:3px;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                if len(gen_results) > 5:
                    st.caption(f"+ {len(gen_results) - 5} additional candidates evaluated in this generation.")

                cached_msg = f" • Cache saved: <b>{gen_cache_hits}</b> evaluations" if gen_cache_hits > 0 else ""
                st.markdown(f"""
                <div style="font-size:0.84rem;color:{TEXT_MUTED};margin-top:6px;">
                    Diversity: <b>{unique_stats['unique_count']}/{len(gen_results)}</b> unique genomes ({unique_stats['diversity_ratio']*100:.0f}%)
                    {cached_msg}
                </div>
                """, unsafe_allow_html=True)

        realtime_chart_box.pyplot(plot_fitness_over_generations(stats_so_far, theme=theme))
        search_progress.progress(gen / generations)

    ga_results = run_ga_search(
        X_train, y_train, X_val, y_val, num_classes,
        pop_size=pop_size,
        generations=generations,
        top_k=top_k,
        mutation_rate=mutation_rate,
        epochs=epochs,
        fitness_cache=fitness_cache,
        compute_fitness_fn=partial(compute_fitness, class_weight=class_weight),
        on_genome_evaluated=_on_genome_eval,
        on_generation_completed=_on_gen_done
    )

    global_best_genome = ga_results['best_genome']
    global_best_score  = ga_results['best_fitness']
    generation_stats   = ga_results['generation_stats']

    status_box.markdown(
        f"""<div class="genome-card" style="border-left: 3px solid {SUCCESS}; color: {SUCCESS}; font-weight: 600;">
            ✅ Architecture Search Finished! Best Validation Fitness: {global_best_score:.5f}
        </div>""",
        unsafe_allow_html=True
    )

    # ── STEP 3: Train Winning Final Model ──
    st.markdown('<div class="section-head">🔧 Phase 2 — Final Model Full Training</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Training the best architectures up to 100 epochs with Early Stopping & Learning Rate Scheduling.</div>', unsafe_allow_html=True)

    with st.spinner("Training the best architectures with Early Stopping..."):
        nas_train_start = time.time()
        final = build_final_ensemble(
            fitness_cache.top_genomes(ensemble_size), X_train, y_train,
            num_classes, X_val, y_val, epochs=100,
            build_fn=partial(build_final_model, class_weight=class_weight)
        )
        final_model, final_history = final['model'], final['history']
        nas_total_train_time = round(time.time() - nas_train_start, 3)

    nas_predict_time = measure_model_inference_time(final_model, X_test)
    actual_epochs = len(final_history.history['loss'])

    # ── STEP 4: Held-Out Test Evaluation ──
    nas_metrics = evaluate_nas_model_classification(
        final_model, X_test, y_test, num_classes
    )
    nas_param_count = final_model.count_params()

    # ── STEP 5: Baseline Benchmarking ──
    st.markdown('<div class="section-head">⚔️ Phase 3 — Head-to-Head Baseline Benchmarking</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Evaluating competitive Scikit-Learn classifiers under identical data splits.</div>', unsafe_allow_html=True)

    with st.spinner("Benchmarking classical algorithms (Random Forest, Gradient Boosting, SVM, etc.)..."):
        baseline_results = run_classification_baselines(
            X_train, y_train, X_test, y_test, num_classes, seed=seed, class_weight=class_weight
        )

    ok_baselines = [r for r in baseline_results if r['status'] == 'ok']
    nas_row = {
        'model': '🧬 NAS (Ours)',
        'predict_time': nas_predict_time,
        'params': nas_param_count,
        **nas_metrics
    }
    all_comparison = [nas_row] + ok_baselines

    # Determine Winner
    nas_val = nas_metrics.get('accuracy', 0)
    top_baseline_acc = max([(r.get('accuracy') or 0) for r in ok_baselines], default=-1.0)
    tied_baselines = [r['model'] for r in ok_baselines if (r.get('accuracy') or 0) == nas_val]
    best_overall_row = max(all_comparison, key=lambda x: x.get('accuracy') or 0)

    # ── WINNER HIGHLIGHT BANNER ──
    if nas_val > top_baseline_acc:
        st.markdown(f"""
        <div class="winner-banner">
            <div class="winner-title">🏆 NAS MODEL WINS THE BENCHMARK!</div>
            <p class="winner-sub">
                The evolved neural network outperformed all <b>{len(ok_baselines)}</b> classical baselines on the held-out test set.<br>
                <b>Test Accuracy:</b> <span style="color:{SUCCESS};font-weight:700;">{nas_val:.5f}</span> &nbsp;|&nbsp;
                <b>Inference Latency:</b> {nas_predict_time}s &nbsp;|&nbsp;
                <b>Parameters:</b> {nas_param_count:,}
            </p>
        </div>
        """, unsafe_allow_html=True)
    elif nas_val == top_baseline_acc and len(tied_baselines) > 0:
        st.markdown(f"""
        <div class="winner-banner" style="border-color:#38bdf8; background: linear-gradient(135deg, rgba(56,189,248,0.12), rgba(99,102,241,0.12));">
            <div class="winner-title" style="color:#38bdf8;">🤝 TIE FOR FIRST PLACE!</div>
            <p class="winner-sub">
                The evolved neural architecture matched the top baseline score with: <b>{', '.join(tied_baselines)}</b>.<br>
                <b>Shared Top Accuracy:</b> <span style="color:#38bdf8;font-weight:700;">{nas_val:.5f}</span> &nbsp;|&nbsp;
                <b>Inference Latency:</b> {nas_predict_time}s
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        gap = round(abs(best_overall_row['accuracy'] - nas_val), 5)
        st.markdown(f"""
        <div class="winner-banner" style="border-color:#f59e0b; background: linear-gradient(135deg, rgba(245,158,11,0.12), rgba(99,102,241,0.1));">
            <div class="winner-title" style="color:#f59e0b;">🥇 Top Performer: {best_overall_row['model']}</div>
            <p class="winner-sub">
                <b>Baseline Accuracy:</b> {best_overall_row['accuracy']:.5f} &nbsp;|&nbsp;
                <b>NAS Accuracy:</b> {nas_val:.5f} &nbsp;|&nbsp;
                <b>Difference:</b> {gap}<br>
                💡 <i>Tip: For tabular datasets, increasing GA population, generations, or model epochs often closes the gap.</i>
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ── TABBED RESULTS DASHBOARD ──
    tab_overview, tab_arch, tab_bench, tab_curves = st.tabs([
        "🏆 Executive Overview",
        "🧬 Evolved Architecture (2D & 3D)",
        "📊 Baseline Leaderboard",
        "📈 Training Dynamics"
    ])

    with tab_overview:
        # KPI Row
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.markdown(f"""
            <div class="kpi-box">
                <div class="kpi-label">Test Accuracy</div>
                <div class="kpi-value kpi-success">{nas_metrics['accuracy']:.4f}</div>
                <div class="kpi-sub">Held-out test set</div>
            </div>
            """, unsafe_allow_html=True)
        with k2:
            st.markdown(f"""
            <div class="kpi-box">
                <div class="kpi-label">F1-Score ({"Binary" if num_classes == 2 else "Weighted"})</div>
                <div class="kpi-value kpi-accent">{nas_metrics['f1']:.4f}</div>
                <div class="kpi-sub">Harmonic precision/recall</div>
            </div>
            """, unsafe_allow_html=True)
        with k3:
            roc_str = f"{nas_metrics['roc_auc']:.4f}" if nas_metrics.get('roc_auc') is not None else "N/A"
            st.markdown(f"""
            <div class="kpi-box">
                <div class="kpi-label">ROC-AUC</div>
                <div class="kpi-value">{roc_str}</div>
                <div class="kpi-sub">{"Multiclass" if roc_str == "N/A" else "Discrimination power"}</div>
            </div>
            """, unsafe_allow_html=True)
        with k4:
            st.markdown(f"""
            <div class="kpi-box">
                <div class="kpi-label">Inference Latency</div>
                <div class="kpi-value">{nas_predict_time:.4f}s</div>
                <div class="kpi-sub">Test batch latency</div>
            </div>
            """, unsafe_allow_html=True)
        with k5:
            gen1 = generation_stats[0]['best_fitness']
            genN = generation_stats[-1]['best_fitness']
            impro = round(((genN - gen1) / max(abs(gen1), 1e-9)) * 100, 1)
            st.markdown(f"""
            <div class="kpi-box">
                <div class="kpi-label">Fitness Gain</div>
                <div class="kpi-value kpi-accent">+{impro}%</div>
                <div class="kpi-sub">Search convergence</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col_win_left, col_win_right = st.columns([6, 6])
        with col_win_left:
            st.markdown("#### 🧬 Winning Architecture Blueprint")
            st.markdown(f"""
            <div class="card">
                <b>Hidden Layer Topology:</b> <code>{global_best_genome['layers']}</code><br>
                <b>Activation Function:</b> <code>{global_best_genome['activation'].upper()}</code><br>
                <b>Dropout Regularization:</b> <code>{global_best_genome['dropout']}</code><br>
                <b>Optimization Algorithm:</b> <code>{global_best_genome.get('optimizer', 'adam').upper()}</code><br>
                <b>Learning Rate / L2:</b> <code>{global_best_genome['learning_rate']} / {global_best_genome['l2']}</code><br>
                <b>Networks Averaged in Final Model:</b> <code>{len(final['genomes'])}</code><br>
                <b>Total Trainable Parameters:</b> <code>{nas_param_count:,}</code><br>
                <b>Training Epochs Completed:</b> <code>{actual_epochs}</code> {"(Early Stopping)" if actual_epochs < 100 else "(Full Budget)"}
            </div>
            """, unsafe_allow_html=True)

        with col_win_right:
            st.markdown("#### 💾 Model Checkpoint & Reload")
            save_path = os.path.join(os.path.dirname(__file__), "best_model.keras")
            save_model_bundle(final_model, preprocessor, save_path)
            st.markdown(f"""
            <div class="card">
                Saved trained Keras model and its preprocessor to:<br>
                <code>{save_path}</code>
                <hr style="border-color:{BORDER};margin:12px 0;">
                <b>Python Reload Snippet:</b>
                <pre style="background:{CODE_BG};padding:10px;border-radius:6px;font-size:0.8rem;margin:8px 0 0 0;"><code>from core.inference import load_predictor
predictor = load_predictor('best_model.keras')
labels = predictor.predict(raw_dataframe)</code></pre>
            </div>
            """, unsafe_allow_html=True)

    with tab_arch:
        st.markdown("#### 2D Layer Representation")
        st.pyplot(plot_architecture(global_best_genome, theme=theme))

        st.markdown("#### 🌐 Interactive 3D Architecture Visualizer")
        st.caption("Rotate, zoom, and inspect individual neural connections and node activations.")
        visualizer_html = get_nn_visualizer_html(
            genome=global_best_genome,
            input_dim=X_train.shape[1],
            num_classes=num_classes
        )
        components.html(visualizer_html, height=620, scrolling=False)

        with st.expander("📋 Detailed Keras Layer Summary", expanded=False):
            summary_lines = []
            final_model.summary(print_fn=lambda x: summary_lines.append(x))
            st.code("\n".join(summary_lines), language="text")

    with tab_bench:
        st.markdown("#### Performance Comparison vs Baselines")
        st.pyplot(plot_comparison_classification(baseline_results, nas_metrics, theme=theme))

        st.markdown("#### Complete Leaderboard Ranking")
        st.pyplot(plot_rank_table(all_comparison, 'classification', theme=theme))

        with st.expander("📊 Raw Metrics Dataframe", expanded=False):
            cmp_df = pd.DataFrame(all_comparison).drop(columns=['status'], errors='ignore')
            st.dataframe(cmp_df, use_container_width=True)

    with tab_curves:
        st.markdown("#### Final Model Training Loss & Metric Curves")
        st.pyplot(plot_training_curve(final_history.history, 'classification', theme=theme))

        with st.expander("🔢 Epoch-by-Epoch Convergence Table", expanded=False):
            h = final_history.history
            lr_vals = h.get('learning_rate', h.get('lr', []))
            log_df = pd.DataFrame({
                'Epoch': range(1, actual_epochs + 1),
                'Train Loss': [round(v, 5) for v in h['loss']],
                'Val Loss': [round(v, 5) for v in h['val_loss']],
                'Train Accuracy': [round(v, 5) for v in h['accuracy']],
                'Val Accuracy': [round(v, 5) for v in h['val_accuracy']],
                'Learning Rate': [round(float(v), 7) for v in lr_vals] if lr_vals else ['N/A'] * actual_epochs
            })
            st.dataframe(log_df, use_container_width=True)

    st.success("🎉 Full search and benchmark execution completed successfully!")
