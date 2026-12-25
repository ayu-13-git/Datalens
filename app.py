import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io
import json
from datetime import datetime
from pathlib import Path

try:
    from styling import diverging_heatmap_css
except ImportError:  # package execution (tests import datalens.styling)
    from datalens.styling import diverging_heatmap_css  # type: ignore

# --- AI Data Assistant: load the pure-pandas interpreter module
# (datalens/assistant.py) relative to this file, so the app stays a
# self-contained runnable pair (app.py + assistant.py) in any directory.
try:
    import importlib.util as _ilu
    import pathlib as _pl
    _assistant_path = _pl.Path(__file__).resolve().parent / "assistant.py"
    if _assistant_path.exists():
        _spec = _ilu.spec_from_file_location(
            "_datalens_assistant", _assistant_path
        )
        _assistant_mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_assistant_mod)
        interpret_query = _assistant_mod.interpret_query
    else:
        interpret_query = None
except Exception:
    interpret_query = None

# --- Smart Insights: load the pure-pandas insights module
# (datalens/insights.py) next to this file, same self-contained-pair
# pattern as the loaders above.
try:
    _insights_path = _pl.Path(__file__).resolve().parent / "insights.py"
    if _insights_path.exists():
        _ispec = _ilu.spec_from_file_location(
            "_datalens_insights", _insights_path
        )
        _insights_mod = _ilu.module_from_spec(_ispec)
        _ispec.loader.exec_module(_insights_mod)
        build_insights = _insights_mod.build_insights
    else:
        build_insights = None
except Exception:
    build_insights = None

# --- Predictive Analytics: load the pure-numpy/pandas helpers module
# (datalens/predictive.py) next to this file, same self-contained-pair
# pattern as the assistant loader above.
try:
    import importlib.util as _ilu
    import pathlib as _pl
    _predictive_path = _pl.Path(__file__).resolve().parent / "predictive.py"
    if _predictive_path.exists():
        _pspec = _ilu.spec_from_file_location(
            "_datalens_predictive", _predictive_path
        )
        _pmod = _ilu.module_from_spec(_pspec)
        _pspec.loader.exec_module(_pmod)
        forecast_column = _pmod.forecast_column
        linear_regression = _pmod.linear_regression
        predict_value = _pmod.predict_value
        _predictive_ok = True
    else:
        _predictive_ok = False
except Exception:
    _predictive_ok = False

# --- Cluster Segmentation: load the pure-numpy k-means module
# (datalens/clustering.py) next to this file, same self-contained-pair
# pattern as the loaders above.
try:
    import importlib.util as _ilu
    import pathlib as _pl
    _clustering_path = _pl.Path(__file__).resolve().parent / "clustering.py"
    if _clustering_path.exists():
        _cspec = _ilu.spec_from_file_location(
            "_datalens_clustering", _clustering_path
        )
        _cmod = _ilu.module_from_spec(_cspec)
        _cspec.loader.exec_module(_cmod)
        cluster_dataframe = _cmod.cluster_dataframe
        elbow_inertia = _cmod.elbow_inertia
        suggest_k = _cmod.suggest_k
        profile_clusters = _cmod.profile_clusters
        _clustering_ok = True
    else:
        _clustering_ok = False
except Exception:
    _clustering_ok = False

# --- Dimensionality Reduction: load the pure-numpy PCA module
# (datalens/pca.py) next to this file, same self-contained-pair
# pattern as the loaders above.
try:
    import importlib.util as _ilu
    import pathlib as _pl
    _pca_path = _pl.Path(__file__).resolve().parent / "pca.py"
    if _pca_path.exists():
        _pspec = _ilu.spec_from_file_location("_datalens_pca", _pca_path)
        _pmod = _ilu.module_from_spec(_pspec)
        _pspec.loader.exec_module(_pmod)
        pca_dataframe = _pmod.pca_dataframe
        pca_transform = _pmod.pca_transform
        explained_variance_table = _pmod.explained_variance_table
        loadings_table = _pmod.loadings_table
        _pca_ok = True
    else:
        _pca_ok = False
except Exception:
    _pca_ok = False

# --- Scenario Lab: load the pure-python safe-formula module
# (datalens/scenario.py) next to this file, same self-contained-pair
# pattern as the loaders above.
try:
    import importlib.util as _ilu
    import pathlib as _pl
    _scenario_path = _pl.Path(__file__).resolve().parent / "scenario.py"
    if _scenario_path.exists():
        _sspec = _ilu.spec_from_file_location("_datalens_scenario",
                                              _scenario_path)
        _smod = _ilu.module_from_spec(_sspec)
        _sspec.loader.exec_module(_smod)
        validate_formula = _smod.validate_formula
        evaluate_formula = _smod.evaluate_formula
        run_scenario = _smod.run_scenario
        scenario_summary = _smod.scenario_summary
        _scenario_ok = True
    else:
        _scenario_ok = False
except Exception:
    _scenario_ok = False

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image
)


# Page configuration
st.set_page_config(
    page_title="DataLens",
    page_icon="🔍",
    layout="wide"
)


# Custom CSS
st.markdown("""
<style>
    .stApp,
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background-color: var(--background-color) !important;
        color: var(--text-color) !important;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp p,
    .stApp label,
    .stApp li,
    .stApp [data-testid="stCaptionContainer"] {
        color: var(--text-color);
    }

    .main-title {
        font-size: 2.55rem;
        line-height: 1.15;
        font-weight: 800;
        letter-spacing: -0.045em;
        color: var(--text-color) !important;
        margin-bottom: 0.35rem;
    }

    .subtitle {
        color: var(--text-color) !important;
        opacity: 0.75;
        font-size: 1.05rem;
        margin-top: 0;
    }

    [data-testid="stHeader"] {
        background: var(--background-color) !important;
    }

    [data-testid="stSidebar"] {
        background: var(--secondary-background-color) !important;
        border-right: 1px solid var(--border-color);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    [data-testid="stSidebar"] h1 {
        color: var(--text-color) !important;
        font-size: 1.55rem;
        letter-spacing: -0.04em;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: var(--text-color) !important;
        opacity: 0.7;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: var(--text-color) !important;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.6rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.3rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: transparent;
        border-radius: 9px;
        padding: 0.58rem 0.7rem;
        transition: background 0.18s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: var(--background-color);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label p {
        color: var(--text-color) !important;
        font-weight: 550;
        font-size: 0.91rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: var(--primary-color);
        border: 1px solid var(--primary-color);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: white !important;
        font-weight: 700;
    }

    [data-testid="stMetric"] {
        background: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"] {
        color: var(--text-color) !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 0.82rem;
    }

    .stButton button,
    [data-testid="stFormSubmitButton"] button,
    .stDownloadButton button {
        background: var(--primary-color) !important;
        color: white !important;
        border: 1px solid var(--primary-color) !important;
        border-radius: 9px !important;
        min-height: 2.55rem;
        padding: 0.45rem 1rem;
        font-weight: 650 !important;
        transition: all 0.18s ease;
    }

    .stButton button *,
    [data-testid="stFormSubmitButton"] button *,
    .stDownloadButton button * {
        color: white !important;
    }

    .stButton button:hover,
    [data-testid="stFormSubmitButton"] button:hover,
    .stDownloadButton button:hover {
        filter: brightness(0.9);
        transform: translateY(-1px);
    }

    [data-testid="stFileUploader"] {
        background: var(--secondary-background-color) !important;
        border: 1.5px dashed var(--border-color);
        border-radius: 14px;
        padding: 1.1rem;
    }

    [data-testid="stFileUploader"] section {
        background: transparent !important;
    }

    [data-testid="stFileUploader"] button {
        background: var(--background-color) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploader"] button * {
        color: var(--text-color) !important;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stTextArea"] textarea {
        background: var(--secondary-background-color) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 9px !important;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background: var(--secondary-background-color) !important;
        border-color: var(--border-color) !important;
        border-radius: 9px !important;
    }

    [data-testid="stSelectbox"] *,
    [data-testid="stMultiSelect"] * {
        color: var(--text-color);
    }

    [data-testid="stCheckbox"] label p,
    [data-testid="stRadio"] label p {
        color: var(--text-color) !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background: var(--secondary-background-color) !important;
        color: var(--text-color) !important;
    }

    [role="option"] {
        color: var(--text-color) !important;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stForm"] {
        background: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color);
        border-radius: 13px;
        padding: 1rem 1.1rem;
    }

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    [data-testid="stPlotlyChart"] {
        background: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color);
        border-radius: 13px;
        padding: 0.45rem;
    }

    [data-testid="stProgressBar"] > div {
        border-radius: 99px;
    }

    [data-testid="stTabs"] button {
        color: var(--text-color) !important;
        font-weight: 600;
    }

    [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--primary-color) !important;
    }

    hr {
        border-color: var(--border-color) !important;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.2rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .main-title {
            font-size: 2rem;
        }
    }
</style>
""", unsafe_allow_html=True)


# Wave 11 design system: brand palette, theme-following sidebar, card widgets.
# Pure CSS - no JS, no external fonts/assets (keeps the app self-contained).
st.markdown("""
<style>
    :root {
        --primary-color: #14b8a6;
        --dl-teal: #38e0af;
        --dl-blue: #7dd3fc;
        --dl-violet: #a78bfa;
    }

    /* ---- scrollbar ---- */
    ::-webkit-scrollbar { width: 9px; height: 9px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb {
        background: rgba(125, 211, 252, 0.35);
        border-radius: 99px;
    }
    ::-webkit-scrollbar-thumb:hover { background: rgba(125, 211, 252, 0.55); }

    /* ---- logo lockup ---- */
    .dl-logo { display: flex; align-items: center; gap: 10px; }
    .dl-logo-mark { flex: 0 0 auto; }
    .dl-logo-name {
        display: block;
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.1;
        color: var(--text-color);
    }
    .dl-logo-name b {
        background: linear-gradient(90deg, var(--dl-teal), var(--dl-blue),
                    var(--dl-violet));
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        -webkit-text-fill-color: transparent;
    }
    .dl-logo-tag {
        display: block;
        font-size: 0.68rem;
        letter-spacing: 0.02em;
        color: var(--text-color);
        opacity: 0.78;
        margin-top: 2px;
    }
    .dl-logo-mark { transition: filter 0.25s ease; }
    .dl-logo:hover .dl-logo-mark {
        filter: drop-shadow(0 0 7px rgba(56, 224, 175, 0.55));
    }

    /* ---- buttons ---- */
    .stButton > button {
        border-radius: 10px;
        transition: transform 0.16s ease, box-shadow 0.16s ease,
                    filter 0.16s ease, border-color 0.16s ease;
    }
    .stButton > button:hover { transform: translateY(-1px); }
    button[kind="primary"] {
        background: linear-gradient(135deg, #0ea5e9, #8b5cf6) !important;
        border: none !important;
        color: #ffffff !important;
        box-shadow: 0 2px 8px rgba(139, 92, 246, 0.22);
    }
    button[kind="primary"]:hover {
        filter: brightness(1.09);
        box-shadow: 0 6px 18px rgba(139, 92, 246, 0.32);
    }

    /* ---- card-ified widgets ---- */
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid var(--border-color);
        border-radius: 14px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05);
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
        background: var(--secondary-background-color);
        overflow: hidden;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-color);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed rgba(125, 211, 252, 0.55) !important;
        border-radius: 14px !important;
        background: var(--secondary-background-color) !important;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    [data-testid="stJson"], pre, code { border-radius: 8px; }
    :focus-visible {
        outline: 2px solid rgba(56, 224, 175, 0.6) !important;
        outline-offset: 2px;
    }
</style>
""", unsafe_allow_html=True)


# Session State
if "df" not in st.session_state:
    st.session_state.df = None

if "uploaded_file_bytes" not in st.session_state:
    st.session_state.uploaded_file_bytes = None

if "loaded_sample" not in st.session_state:
    st.session_state.loaded_sample = None

if "upload_history" not in st.session_state:
    st.session_state.upload_history = []

if "datasets" not in st.session_state:
    st.session_state.datasets = {}

if "active_dataset" not in st.session_state:
    st.session_state.active_dataset = None

if "custom_widgets" not in st.session_state:
    st.session_state.custom_widgets = []

if "custom_widget_counter" not in st.session_state:
    st.session_state.custom_widget_counter = 0

if "custom_dashboards" not in st.session_state:
    st.session_state.custom_dashboards = {}

if "assistant_result" not in st.session_state:
    st.session_state.assistant_result = None

if "pred_fc_result" not in st.session_state:
    st.session_state.pred_fc_result = None
if "pred_rg_result" not in st.session_state:
    st.session_state.pred_rg_result = None
if "pred_ol_result" not in st.session_state:
    st.session_state.pred_ol_result = None

if "clu_result" not in st.session_state:
    st.session_state.clu_result = None

if "pca_result" not in st.session_state:
    st.session_state.pca_result = None

if "scn_result" not in st.session_state:
    st.session_state.scn_result = None


# PDF Table Helper
def create_pdf_table(data, column_widths=None):

    table = Table(
        data,
        colWidths=column_widths,
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f1f5f9")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#111827")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    return table


# ---------------------------------------------------------------------------
# Data ingestion helpers (multi-format reader + built-in sample datasets)
# ---------------------------------------------------------------------------

SAMPLE_DATASETS = {
    "Retail Sales": "retail",
    "HR Attrition": "hr",
    "Iris (sample)": "iris",
}


@st.cache_data(show_spinner="Reading file...")
def _read_bytes(file_name, data):
    """Parse uploaded file bytes into a DataFrame based on the extension."""
    name = (file_name or "").lower()
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(data))
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    if name.endswith(".json"):
        return pd.read_json(io.BytesIO(data))
    if name.endswith((".tsv", ".txt")):
        return pd.read_csv(io.BytesIO(data), sep="\t")
    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data))


def _build_sample_df(key):
    """Return a reproducible synthetic sample dataset for demos."""
    rng = np.random.default_rng(42)

    if key == "retail":
        n = 500
        regions = np.array(["North", "South", "East", "West"])
        cats = np.array(["Electronics", "Apparel", "Grocery", "Home", "Toys"])
        units = rng.integers(1, 100, n)
        price = rng.uniform(10, 500, n).round(2)
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        return pd.DataFrame({
            "OrderDate": dates,
            "Region": rng.choice(regions, n),
            "Category": rng.choice(cats, n),
            "UnitsSold": units,
            "UnitPrice": price,
            "Revenue": (units * price).round(2),
            "ProfitMargin": rng.uniform(0.05, 0.4, n).round(3),
        })

    if key == "hr":
        n = 400
        dept = np.array(["Sales", "Engineering", "HR", "Finance", "Support"])
        age = rng.integers(22, 60, n)
        tenure = rng.integers(0, 25, n)
        income = (30000 + tenure * 2500 + rng.normal(0, 8000, n)).round(0)
        sat = rng.integers(1, 6, n)
        attrition = rng.choice(["Yes", "No"], n, p=[0.18, 0.82])
        return pd.DataFrame({
            "Department": rng.choice(dept, n),
            "Age": age,
            "TenureYears": tenure,
            "MonthlyIncome": income,
            "Satisfaction": sat,
            "Attrition": attrition,
        })

    # iris-like
    n = 150
    species = np.array(["setosa", "versicolor", "virginica"])
    base = np.array([
        [5.0, 3.4, 1.5, 0.2],
        [5.9, 2.8, 4.3, 1.3],
        [6.6, 3.0, 5.6, 2.0],
    ])
    cols = ["SepalLength", "SepalWidth", "PetalLength", "PetalWidth"]
    arr = (base[np.arange(n) % 3] + rng.normal(0, 0.25, (n, 4))).round(2)
    df = pd.DataFrame(arr, columns=cols)
    df["Species"] = species[np.arange(n) % 3]
    return df


def _dl_theme_lock_files():
    """v1.15.0: locate config.toml files whose [theme] block hides
    Streamlit's native ⋮-menu theme switch. Checked candidates: the
    app folder, the current working directory and the user home."""
    roots = []
    for candidate in (Path(__file__).resolve().parent, Path.cwd(),
                      Path.home()):
        if candidate not in roots:
            roots.append(candidate)
    locks = []
    for root in roots:
        cfg = root / ".streamlit" / "config.toml"
        if not cfg.is_file():
            continue
        try:
            text = cfg.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "[theme]" in text:
            locks.append(cfg)
    return locks


def _dl_remove_theme_locks(locks):
    """v1.15.0: surgically strip the [theme] block from locked
    config.toml files — server/browser settings stay intact and the
    native ⋮-menu switch is unlocked. The original file is kept as a
    timestamped backup next to it (nothing is deleted)."""
    fixed, errors = [], []
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for cfg in locks:
        backup = cfg.with_name(f"config.toml.datalens-backup-{stamp}")
        try:
            lines = cfg.read_text(encoding="utf-8",
                                  errors="ignore").splitlines(keepends=True)
            backup.write_text("".join(lines), encoding="utf-8")
            kept, dropping = [], False
            for line in lines:
                stripped = line.strip()
                if stripped == "[theme]":
                    dropping = True
                    continue
                if dropping and stripped.startswith("["):
                    dropping = False
                if not dropping:
                    kept.append(line)
            cfg.write_text("".join(kept), encoding="utf-8")
            fixed.append(backup)
        except OSError as exc:
            errors.append(f"{cfg}: {exc}")
    return fixed, errors


# Sidebar
with st.sidebar:

    # Brand lockup: inline SVG mark (lens ring + ascending bars) with a
    # gradient wordmark. Pure SVG/CSS, no external assets.
    st.markdown("""
    <div class="dl-logo">
        <svg class="dl-logo-mark" width="36" height="36" viewBox="0 0 64 64"
             fill="none" xmlns="http://www.w3.org/2000/svg" role="img"
             aria-label="DataLens logo">
            <defs>
                <linearGradient id="dlg-brand" x1="8" y1="56" x2="56" y2="8"
                                gradientUnits="userSpaceOnUse">
                    <stop offset="0" stop-color="#38e0af"/>
                    <stop offset="0.55" stop-color="#7dd3fc"/>
                    <stop offset="1" stop-color="#a78bfa"/>
                </linearGradient>
            </defs>
            <circle cx="32" cy="32" r="25" fill="rgba(125,211,252,0.08)"
                    stroke="url(#dlg-brand)" stroke-width="4"
                    stroke-linecap="round" stroke-dasharray="132 25"
                    transform="rotate(74 32 32)"/>
            <path d="M49.5 49.5 L57.5 57.5" stroke="url(#dlg-brand)"
                  stroke-width="5" stroke-linecap="round"/>
            <rect x="18" y="31" width="8" height="15" rx="3.5"
                  fill="#38e0af"/>
            <rect x="28" y="24" width="8" height="22" rx="3.5"
                  fill="#7dd3fc"/>
            <rect x="38" y="17" width="8" height="29" rx="3.5"
                  fill="#a78bfa"/>
        </svg>
        <div class="dl-logo-word">
            <span class="dl-logo-name">Data<b>Lens</b></span>
            <span class="dl-logo-tag">Multi-format Data Analysis Platform</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # v1.16.0: the in-app theme selector is retired — Streamlit's native
    # Light/Dark switch in the ⋮ menu (top right) is the single control.

    # v1.15.0: detect and repair theme locks (leftover config.toml with
    # a [theme] block) that hide Streamlit's native ⋮-menu switch.
    _locks = _dl_theme_lock_files()
    if _locks:
        st.warning(
            "Streamlit's native ⋮-menu theme switch is currently hidden "
            "by a theme lock:\n\n- "
            + "\n- ".join(str(p) for p in _locks)
        )
        if st.button("Remove theme lock (keeps a backup)"):
            _fixed, _errors = _dl_remove_theme_locks(_locks)
            if _errors:
                st.error("Could not remove: " + "; ".join(_errors))
            else:
                st.session_state["dl_lock_fixed"] = True
                st.rerun()
    elif st.session_state.pop("dl_lock_fixed", None):
        st.success(
            "Theme lock removed — the [theme] block was stripped and the "
            "original file kept as config.toml.datalens-backup-*. Now "
            "restart Streamlit completely: Ctrl+C in the terminal, then "
            "run the app again. The native ⋮-menu theme switch will "
            "reappear."
        )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Data Preview",
            "Data Quality Overview",
            "Smart Insights",
            "Data Transformation Studio",
            "Data Cleaning",
            "Data Filtering",
            "Visualizations",
            "Statistical Summary",
            "Correlation Analysis",
            "Outlier Detection",
            "Report Generation",
            "Data Profiling",
            "Dashboard Builder",
            "AI Data Assistant",
            "Predictive Analytics",
            "Cluster Segmentation",
            "Dimensionality Reduction",
            "Scenario Lab"
        ],
        key="main_navigation"
    )

    st.divider()
    st.caption("Version 1.17.0")

    st.divider()
    st.subheader("Dataset Workspace")

    ws_col1, ws_col2 = st.columns([3, 2])

    with ws_col1:

        ws_name = st.text_input(
            "Save current dataset as",
            placeholder="e.g. Q3 sales",
            key="workspace_name",
            label_visibility="collapsed",
        )

    with ws_col2:

        if st.button(
            "Save",
            key="workspace_save",
            use_container_width=True,
        ):

            if st.session_state.df is None:
                st.warning("Load a dataset first.")
            else:
                name = ws_name.strip()
                if not name:
                    st.warning("Enter a name.")
                else:
                    st.session_state.datasets[name] = (
                        st.session_state.df.copy()
                    )
                    st.session_state.active_dataset = name
                    st.session_state.pop("workspace_name", None)
                    st.success(f"Saved '{name}' to the workspace.")
                    st.rerun()

    if st.session_state.datasets:

        names = list(st.session_state.datasets.keys())
        active = st.session_state.get("active_dataset")
        default_idx = names.index(active) if active in names else 0

        chosen = st.selectbox(
            "Saved datasets",
            names,
            index=default_idx,
            key="workspace_select",
            label_visibility="collapsed",
        )

        ws_c1, ws_c2 = st.columns(2)

        with ws_c1:

            if st.button(
                "Switch",
                key="workspace_switch",
                use_container_width=True,
            ):
                st.session_state.df = (
                    st.session_state.datasets[chosen].copy()
                )
                st.session_state.active_dataset = chosen
                st.session_state.pop("pdf_report", None)
                st.session_state.pop("chart_png", None)
                st.session_state.pop("chart_gallery", None)
                st.rerun()

        with ws_c2:

            if st.button(
                "Delete",
                key="workspace_delete",
                use_container_width=True,
            ):
                st.session_state.datasets.pop(chosen, None)
                if st.session_state.get("active_dataset") == chosen:
                    st.session_state.active_dataset = None
                st.session_state.pop("workspace_select", None)
                st.rerun()

        st.caption(f"{len(st.session_state.datasets)} dataset(s) saved.")

    else:

        st.caption("No saved datasets yet.")



# Dashboard
if page == "Dashboard":

    # Dashboard-local styles
    st.markdown("""
    <style>
        .dl-kpi {
            background: linear-gradient(135deg, #ffffff, #f5f7fb);
            border: 1px solid #e6eaf2;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05);
            height: 100%;
        }
        .dl-kpi .ico { font-size: 1.35rem; line-height: 1; }
        .dl-kpi .val { font-size: 1.55rem; font-weight: 800; color: #1f2933; margin-top: 6px; }
        .dl-kpi .lbl { font-size: 0.75rem; color: #667085; text-transform: uppercase; letter-spacing: 0.04em; }
        .dl-chip { display:inline-block; font-size:0.7rem; font-weight:700; padding:2px 8px; border-radius:999px; margin-left:6px; }
        .dl-chip.ok { background:#dcfce7; color:#166534; }
        .dl-chip.warn { background:#fef9c3; color:#854d0e; }
        .dl-chip.bad { background:#fee2e2; color:#991b1b; }
    </style>
    """, unsafe_allow_html=True)

    # --- Welcome hero: pure-CSS 3D scene (no JS, no external assets) ---
    st.markdown("""
    <style>
        .dl-hero {
            position: relative;
            overflow: hidden;
            border-radius: 18px;
            padding: clamp(1.4rem, 4vw, 2.8rem);
            background: linear-gradient(135deg, #0b1020 0%, #101b3a 45%,
                        #141034 75%, #0b1020 100%);
            background-size: 220% 220%;
            animation: dl-gradient 14s ease infinite;
            box-shadow: 0 10px 40px rgba(16, 24, 40, 0.18);
        }
        @keyframes dl-gradient {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        .dl-scene {
            position: relative;
            height: clamp(180px, 26vw, 260px);
            perspective: 900px;
            perspective-origin: 50% 42%;
        }

        /* rotating cube */
        .dl-cube {
            position: absolute;
            left: 50%;
            top: 44%;
            width: 100px;
            height: 100px;
            margin: -50px 0 0 -50px;
            transform-style: preserve-3d;
            animation: dl-spin 16s linear infinite;
        }
        .dl-cube .f {
            position: absolute;
            inset: 0;
            border: 1.5px solid rgba(56, 224, 175, 0.75);
            background: rgba(56, 224, 175, 0.07);
            box-shadow: inset 0 0 18px rgba(56, 224, 175, 0.12);
        }
        .dl-cube .f1 { transform: translateZ(50px); }
        .dl-cube .f2 { transform: rotateY(180deg) translateZ(50px); }
        .dl-cube .f3 { transform: rotateY(90deg) translateZ(50px); }
        .dl-cube .f4 { transform: rotateY(-90deg) translateZ(50px); }
        .dl-cube .f5 { transform: rotateX(90deg) translateZ(50px); }
        .dl-cube .f6 { transform: rotateX(-90deg) translateZ(50px); }
        @keyframes dl-spin {
            from { transform: rotateX(-22deg) rotateY(0deg); }
            to   { transform: rotateX(-22deg) rotateY(360deg); }
        }

        /* orbit rings with satellite dots */
        .dl-ring {
            position: absolute;
            left: 50%;
            top: 44%;
            border-radius: 50%;
        }
        .dl-ring.r1 {
            width: 220px;
            height: 220px;
            margin: -110px 0 0 -110px;
            border: 1.5px dashed rgba(125, 211, 252, 0.5);
            animation: dl-orbit-a 11s linear infinite;
        }
        .dl-ring.r2 {
            width: 310px;
            height: 310px;
            margin: -155px 0 0 -155px;
            border: 1px solid rgba(167, 139, 250, 0.35);
            animation: dl-orbit-b 19s linear infinite;
        }
        .dl-ring.r3 {
            width: 170px;
            height: 170px;
            margin: -85px 0 0 -85px;
            border: 1px solid rgba(56, 224, 175, 0.4);
            animation: dl-orbit-c 8s linear infinite;
        }
        @keyframes dl-orbit-a {
            from { transform: rotateX(72deg) rotateZ(0deg); }
            to   { transform: rotateX(72deg) rotateZ(360deg); }
        }
        @keyframes dl-orbit-b {
            from { transform: rotateX(78deg) rotateZ(360deg); }
            to   { transform: rotateX(78deg) rotateZ(0deg); }
        }
        @keyframes dl-orbit-c {
            from { transform: rotateY(64deg) rotateZ(0deg); }
            to   { transform: rotateY(64deg) rotateZ(360deg); }
        }
        .dl-ring .sat {
            position: absolute;
            top: -5px;
            left: calc(50% - 5px);
            width: 10px;
            height: 10px;
            border-radius: 50%;
        }
        .dl-ring .s1 { background: #7dd3fc; box-shadow: 0 0 12px #7dd3fc; }
        .dl-ring .s2 { background: #a78bfa; box-shadow: 0 0 12px #a78bfa; }

        /* drifting particles */
        .dl-dot {
            position: absolute;
            border-radius: 50%;
            background: rgba(167, 139, 250, 0.75);
            animation: dl-float 7s ease-in-out infinite alternate;
        }
        .dl-dot.d1 { width: 6px; height: 6px; left: 14%; top: 24%; }
        .dl-dot.d2 { width: 4px; height: 4px; left: 24%; top: 64%; animation-duration: 5.5s; }
        .dl-dot.d3 { width: 8px; height: 8px; left: 33%; top: 18%; animation-duration: 8.5s; animation-delay: -2s; background: rgba(125, 211, 252, 0.7); }
        .dl-dot.d4 { width: 5px; height: 5px; left: 68%; top: 30%; animation-delay: -3.5s; }
        .dl-dot.d5 { width: 7px; height: 7px; left: 78%; top: 62%; animation-duration: 6.2s; animation-delay: -1.2s; background: rgba(56, 224, 175, 0.7); }
        .dl-dot.d6 { width: 4px; height: 4px; left: 88%; top: 22%; animation-duration: 9s; animation-delay: -4s; }
        @keyframes dl-float {
            from { transform: translateY(0); opacity: 0.4; }
            to   { transform: translateY(-26px); opacity: 0.95; }
        }

        /* mini equalizer of data bars */
        .dl-bars {
            position: absolute;
            left: 6%;
            bottom: 4%;
            display: flex;
            align-items: flex-end;
            gap: 6px;
            height: 70px;
        }
        .dl-bars span {
            width: 10px;
            border-radius: 4px 4px 2px 2px;
            background: linear-gradient(180deg, #7dd3fc, #38e0af);
            opacity: 0.85;
            transform-origin: bottom;
            animation: dl-bar 1.6s ease-in-out infinite;
        }
        .dl-bars span:nth-child(1) { height: 42%; animation-delay: 0s; }
        .dl-bars span:nth-child(2) { height: 68%; animation-delay: 0.15s; }
        .dl-bars span:nth-child(3) { height: 30%; animation-delay: 0.3s; }
        .dl-bars span:nth-child(4) { height: 88%; animation-delay: 0.45s; }
        .dl-bars span:nth-child(5) { height: 55%; animation-delay: 0.6s; }
        .dl-bars span:nth-child(6) { height: 74%; animation-delay: 0.75s; }
        .dl-bars span:nth-child(7) { height: 48%; animation-delay: 0.9s; }
        @keyframes dl-bar {
            0%, 100% { transform: scaleY(0.35); }
            50%      { transform: scaleY(1); }
        }

        /* headline */
        .dl-hero-title {
            font-size: clamp(1.8rem, 4.6vw, 3rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 6px 0 8px;
            background: linear-gradient(90deg, #7dd3fc, #38e0af, #a78bfa, #7dd3fc);
            background-size: 200% auto;
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            -webkit-text-fill-color: transparent;
            animation: dl-shine 7s linear infinite;
        }
        @keyframes dl-shine {
            to { background-position: 200% center; }
        }
        .dl-hero-sub {
            color: #9fb3d9;
            font-size: clamp(0.95rem, 2vw, 1.05rem);
            margin: 0 0 14px;
        }
        .dl-hero-badges { display: flex; flex-wrap: wrap; gap: 8px; }
        .dl-badge {
            font-size: 0.72rem;
            font-weight: 600;
            color: #c7d7f5;
            border: 1px solid rgba(125, 211, 252, 0.35);
            background: rgba(125, 211, 252, 0.08);
            padding: 4px 10px;
            border-radius: 999px;
        }

        /* Wave 14: Streamlit's own paragraph rules use
           var(--text-color) with higher specificity than the classes
           above, which made the hero subtitle dark-on-dark in Light
           mode. Pin all hero text to its always-dark surface so
           Light/Dark overrides and native theme switches can never
           darken it again. */
        .dl-hero p,
        .dl-hero .dl-hero-sub {
            color: #9fb3d9 !important;
        }
        .dl-hero .dl-badge {
            color: #c7d7f5 !important;
        }
        .dl-hero .dl-hero-title {
            color: transparent !important;
            -webkit-text-fill-color: transparent !important;
        }

        @media (max-width: 640px) {
            .dl-bars { display: none; }
            .dl-ring.r2 { display: none; }
        }
        @media (prefers-reduced-motion: reduce) {
            .dl-hero, .dl-cube, .dl-ring, .dl-ring .sat,
            .dl-bars span, .dl-dot, .dl-hero-title {
                animation: none !important;
            }
        }
    </style>
    <div class="dl-hero">
        <div class="dl-scene">
            <span class="dl-dot d1"></span>
            <span class="dl-dot d2"></span>
            <span class="dl-dot d3"></span>
            <span class="dl-dot d4"></span>
            <span class="dl-dot d5"></span>
            <span class="dl-dot d6"></span>
            <div class="dl-ring r1"><span class="sat s1"></span></div>
            <div class="dl-ring r2"><span class="sat s2"></span></div>
            <div class="dl-ring r3"></div>
            <div class="dl-cube">
                <div class="f f1"></div>
                <div class="f f2"></div>
                <div class="f f3"></div>
                <div class="f f4"></div>
                <div class="f f5"></div>
                <div class="f f6"></div>
            </div>
            <div class="dl-bars">
                <span></span><span></span><span></span><span></span>
                <span></span><span></span><span></span>
            </div>
        </div>
        <h1 class="dl-hero-title">Welcome to DataLens</h1>
        <p class="dl-hero-sub">Explore, clean, visualize and stress-test
        your data — every tool runs locally on your machine.</p>
        <div class="dl-hero-badges">
            <span class="dl-badge">3D animated welcome</span>
            <span class="dl-badge">No external API</span>
            <span class="dl-badge">Pure numpy &amp; pandas</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # --- Data source: one-click samples or multi-format upload ---
    src_col1, src_col2 = st.columns([1, 2])

    with src_col1:

        st.subheader("Try a sample")
        st.caption("One-click demo datasets")

        s_cols = st.columns(len(SAMPLE_DATASETS))

        for col, (label, key) in zip(s_cols, SAMPLE_DATASETS.items()):

            with col:

                if st.button(
                    label,
                    key=f"load_sample_{key}",
                    use_container_width=True
                ):
                    st.session_state.df = _build_sample_df(key)
                    st.session_state.loaded_sample = label
                    st.session_state.uploaded_file_bytes = None
                    # v1.16.0: reset the uploader by bumping its key epoch —
                    # assigning to a widget-backed session key raises
                    # StreamlitValueAssignmentNotAllowedError.
                    st.session_state["dl_uploader_epoch"] = (
                        st.session_state.get("dl_uploader_epoch", 0) + 1)
                    st.session_state.pop("pdf_report", None)
                    st.session_state.pop("chart_png", None)
                    st.rerun()

    with src_col2:

        st.subheader("Upload your dataset")

        uploader_key = ("dashboard_file_uploader_"
                        + str(st.session_state.get("dl_uploader_epoch", 0)))
        uploaded_file = st.file_uploader(
            "Choose a data file",
            type=["csv", "xlsx", "xls", "json", "tsv", "txt", "parquet"],
            help="CSV, Excel, JSON, TSV or Parquet. Processing stays in your browser session.",
            key=uploader_key
        )

    # Handle an uploaded file (cached, multi-format reader)
    if uploaded_file is not None:

        try:

            file_bytes = uploaded_file.getvalue()

            if st.session_state.uploaded_file_bytes != file_bytes:

                new_df = _read_bytes(uploaded_file.name, file_bytes)

                if new_df.empty or len(new_df.columns) == 0:
                    st.error("The uploaded file is empty or has no columns.")

                else:

                    st.session_state.df = new_df
                    st.session_state.uploaded_file_bytes = file_bytes
                    st.session_state.loaded_sample = None

                    st.session_state.pop("pdf_report", None)
                    st.session_state.pop("chart_png", None)

                    hist = st.session_state.upload_history
                    hist.insert(0, {
                        "name": uploaded_file.name,
                        "rows": len(new_df),
                        "cols": len(new_df.columns),
                        "time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                    })
                    st.session_state.upload_history = hist[:5]

                    st.success(
                        f"Dataset uploaded — {len(new_df):,} rows × "
                        f"{len(new_df.columns)} columns."
                    )

        except Exception as e:

            msg = str(e).lower()

            if "openpyxl" in msg:
                st.error("Excel support needs `openpyxl`. Install: pip install openpyxl")
            elif "pyarrow" in msg or "parquet" in msg:
                st.error("Parquet support needs `pyarrow`. Install: pip install pyarrow")
            else:
                st.error(f"Unable to read file: {e}")

    # --- Dataset overview ---
    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        if st.session_state.loaded_sample:
            st.caption(f"Currently loaded sample: **{st.session_state.loaded_sample}**")

        total_rows = len(df)
        total_columns = len(df.columns)
        missing_values = int(df.isnull().sum().sum())
        duplicate_rows = int(df.duplicated().sum())
        total_cells = max(total_rows * total_columns, 1)
        missing_percentage = (missing_values / total_cells) * 100
        duplicate_percentage = (
            (duplicate_rows / total_rows) * 100 if total_rows > 0 else 0
        )
        quality_score = max(0.0, 100 - (missing_percentage + duplicate_percentage) / 2)
        numeric_df = df.select_dtypes(include=np.number)
        cat_cols = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        st.divider()
        st.subheader("Dataset Overview")

        def _chip(pct):
            cls = "ok" if pct < 1 else ("warn" if pct < 10 else "bad")
            return f'<span class="dl-chip {cls}">{pct:.1f}%</span>'

        k1, k2, k3, k4 = st.columns(4)

        with k1:
            st.markdown(
                f'<div class="dl-kpi"><div class="ico">🗂️</div>'
                f'<div class="val">{total_rows:,}</div>'
                f'<div class="lbl">Total Rows</div></div>',
                unsafe_allow_html=True
            )

        with k2:
            st.markdown(
                f'<div class="dl-kpi"><div class="ico">📋</div>'
                f'<div class="val">{total_columns:,}</div>'
                f'<div class="lbl">Total Columns</div></div>',
                unsafe_allow_html=True
            )

        with k3:
            st.markdown(
                f'<div class="dl-kpi"><div class="ico">⚠️</div>'
                f'<div class="val">{missing_values:,}</div>'
                f'<div class="lbl">Missing Values {_chip(missing_percentage)}</div></div>',
                unsafe_allow_html=True
            )

        with k4:
            st.markdown(
                f'<div class="dl-kpi"><div class="ico">🔁</div>'
                f'<div class="val">{duplicate_rows:,}</div>'
                f'<div class="lbl">Duplicate Rows {_chip(duplicate_percentage)}</div></div>',
                unsafe_allow_html=True
            )

        st.divider()
        st.subheader("Dataset Health Score")

        def _health(score):
            if score >= 90:
                return ("Excellent", "ok")
            if score >= 75:
                return ("Good", "ok")
            if score >= 50:
                return ("Fair", "warn")
            return ("Needs attention", "bad")

        health_label, health_cls = _health(quality_score)

        h1, h2 = st.columns([2, 3])

        with h1:
            st.markdown(
                f'<div class="dl-kpi"><div class="ico">💚</div>'
                f'<div class="val">{quality_score:.1f}%</div>'
                f'<div class="lbl">Quality Score '
                f'<span class="dl-chip {health_cls}">{health_label}</span></div></div>',
                unsafe_allow_html=True
            )

        with h2:
            st.markdown(
                f"**Missing data:** {missing_percentage:.2f}% &nbsp;·&nbsp; "
                f"**Duplicates:** {duplicate_percentage:.2f}%"
            )
            st.progress(int(round(quality_score)))
            st.caption(
                "Score = 100 − (missing% + duplicate%) / 2. Higher is healthier."
            )

        st.divider()
        st.subheader("Automatic Insights")

        insights = []

        if missing_values == 0:
            insights.append("✅ No missing values across the dataset.")
        else:
            top_missing = df.isnull().sum().sort_values(ascending=False)
            top_missing = top_missing[top_missing > 0]
            if not top_missing.empty:
                insights.append(
                    f"⚠️ {missing_values:,} missing values "
                    f"({missing_percentage:.2f}%). Heaviest in "
                    f"**{top_missing.index[0]}** ({int(top_missing.iloc[0]):,})."
                )

        if duplicate_rows == 0:
            insights.append("✅ No duplicate rows detected.")
        else:
            insights.append(
                f"⚠️ {duplicate_rows:,} duplicate rows "
                f"({duplicate_percentage:.2f}%)."
            )

        const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
        if const_cols:
            insights.append(
                f"ℹ️ Constant column(s) with no variance: "
                f"{', '.join(map(str, const_cols[:5]))}."
            )

        for c in cat_cols[:8]:
            ratio = df[c].nunique() / max(total_rows, 1)
            if ratio > 0.9:
                insights.append(
                    f"ℹ️ **{c}** looks like an identifier "
                    f"(unique ratio {ratio:.2f})."
                )

        for c in numeric_df.columns[:8]:
            s = numeric_df[c].dropna()
            if not s.empty:
                mean, median = s.mean(), s.median()
                if abs(median) > 0 and abs(mean - median) / abs(median) > 0.5:
                    insights.append(
                        f"📈 **{c}** is skewed (mean {mean:.2f} vs "
                        f"median {median:.2f})."
                    )

        for line in insights:
            st.markdown(f"- {line}")

        if not insights:
            st.info("No notable insights — your dataset looks clean.")

        st.divider()
        st.subheader("Overview Charts")

        oc1, oc2 = st.columns(2)

        with oc1:
            miss_by_col = df.isnull().sum()
            miss_by_col = miss_by_col[miss_by_col > 0].sort_values(ascending=True)
            if not miss_by_col.empty:
                mdf = miss_by_col.reset_index()
                mdf.columns = ["Column", "Missing"]
                fig_miss = px.bar(
                    mdf, x="Missing", y="Column", orientation="h",
                    color="Missing", color_continuous_scale="Reds",
                    title="Missing values by column"
                )
                fig_miss.update_layout(
                    showlegend=False,
                    height=max(280, len(mdf) * 24),
                    margin=dict(l=8, r=8, t=40, b=8)
                )
                st.plotly_chart(fig_miss, use_container_width=True)
            else:
                st.success("No missing values to chart. 🎉")

        with oc2:
            dtype_counts = df.dtypes.astype(str).value_counts().reset_index()
            dtype_counts.columns = ["Type", "Count"]
            fig_dtype = px.pie(
                dtype_counts, names="Type", values="Count",
                title="Column types", hole=0.4
            )
            fig_dtype.update_layout(
                height=320, margin=dict(l=8, r=8, t=40, b=8)
            )
            st.plotly_chart(fig_dtype, use_container_width=True)

        st.divider()
        st.subheader("Numeric Data Summary")

        if not numeric_df.empty:

            n1, n2, n3 = st.columns(3)

            with n1:
                st.metric("Numeric Columns", len(numeric_df.columns))

            with n2:
                numeric_means = numeric_df.mean().dropna()
                st.metric(
                    "Average of Numeric Means",
                    f"{numeric_means.mean():.2f}" if not numeric_means.empty else "N/A"
                )

            with n3:
                st.metric(
                    "Total Numeric Values",
                    f"{numeric_df.count().sum():,}"
                )

            st.dataframe(
                numeric_df.describe().T.round(2),
                use_container_width=True
            )

        else:
            st.info("No numeric columns found in this dataset.")

        st.divider()
        st.subheader("Dataset Preview")

        preview_rows = st.slider(
            "Number of rows to preview",
            min_value=5,
            max_value=50,
            value=10,
            key="dashboard_preview_rows"
        )

        st.dataframe(
            df.head(preview_rows),
            use_container_width=True
        )

        st.caption(
            f"Showing {min(preview_rows, total_rows):,} "
            f"of {total_rows:,} rows."
        )

    else:

        st.info("Upload a file or load a sample dataset to start analyzing your data.")

        if st.session_state.upload_history:
            with st.expander("Recent uploads", expanded=True):
                st.table(pd.DataFrame(st.session_state.upload_history))

# Data Preview
elif page == "Data Preview":

    st.title("Data Preview")
    st.write("Search, hide columns and export your dataset view.")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        st.divider()
        st.subheader("Display Controls")

        ctrl1, ctrl2 = st.columns([2, 3])

        with ctrl1:
            search_term = st.text_input(
                "Search across all columns",
                placeholder="Type to filter rows containing this text...",
                key="preview_search"
            )

        with ctrl2:
            visible_columns = st.multiselect(
                "Columns to display",
                df.columns.tolist(),
                default=df.columns.tolist(),
                key="preview_visible_columns"
            )

        view_df = df.copy()

        if search_term.strip():
            term = search_term.strip()
            mask = df.astype("string").apply(
                lambda col: col.str.contains(term, case=False, na=False)
            ).any(axis=1)
            view_df = view_df[mask]

        if visible_columns:
            view_df = view_df[visible_columns]
        else:
            st.warning("Select at least one column to display.")
            view_df = view_df.iloc[[], :]

        st.divider()
        st.subheader("Dataset View")
        st.caption(
            f"Showing {len(view_df):,} of {len(df):,} rows · "
            f"{len(view_df.columns)} of {len(df.columns)} columns."
        )
        st.dataframe(view_df, use_container_width=True)

        st.divider()
        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": [df[c].nunique() for c in df.columns],
        })

        st.dataframe(column_info, use_container_width=True)

        st.divider()
        st.subheader("Export Current View")

        st.download_button(
            label="Download Current View as CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="datalens_preview_view.csv",
            mime="text/csv",
            key="preview_download_view"
        )

    else:
        st.info("Upload a dataset from the Dashboard first.")

# Data Quality Overview
elif page == "Data Quality Overview":

    st.title("Data Quality Overview")
    st.write("Evaluate the quality and completeness of your dataset.")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        total_rows = len(df)
        total_columns = len(df.columns)
        total_cells = total_rows * total_columns

        missing_count = int(df.isnull().sum().sum())
        duplicate_count = int(df.duplicated().sum())

        missing_percentage = (
            (missing_count / total_cells) * 100
            if total_cells > 0 else 0
        )

        duplicate_percentage = (
            (duplicate_count / total_rows) * 100
            if total_rows > 0 else 0
        )

        quality_score = max(
            0,
            100 - ((missing_percentage + duplicate_percentage) / 2)
        )

        if quality_score >= 90:
            quality_status = "Good"
        elif quality_score >= 70:
            quality_status = "Needs Attention"
        else:
            quality_status = "Poor"

        st.divider()
        st.subheader("Overall Dataset Quality")

        score_col1, score_col2 = st.columns(2)

        with score_col1:
            st.metric("Dataset Quality Score", f"{quality_score:.2f}%")

        with score_col2:
            st.metric("Quality Status", quality_status)

        st.progress(int(round(quality_score)))

        st.caption(
            "Score formula: 100 - average of missing-value "
            "percentage and duplicate-row percentage."
        )

        st.divider()
        st.subheader("Dataset Quality Metrics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Rows", total_rows)

        with col2:
            st.metric("Total Columns", total_columns)

        with col3:
            st.metric("Missing Values", missing_count)

        with col4:
            st.metric("Duplicate Rows", duplicate_count)

        st.divider()
        st.subheader("Missing Values Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Missing Values", missing_count)

        with col2:
            st.metric("Missing Percentage", f"{missing_percentage:.2f}%")

        if missing_count == 0:
            st.success("No missing values found in your dataset.")
        else:
            st.warning(
                f"Your dataset contains {missing_count} missing values."
            )

        st.divider()
        st.subheader("Duplicate Rows Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Duplicate Rows", duplicate_count)

        with col2:
            st.metric(
                "Duplicate Percentage",
                f"{duplicate_percentage:.2f}%"
            )

        if duplicate_count == 0:
            st.success("No duplicate rows found.")
        else:
            st.warning(
                f"Your dataset contains {duplicate_count} duplicate rows."
            )

        st.divider()
        st.subheader("Column-wise Quality Report")

        column_quality = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": [
                (
                    df[column].isnull().sum() / total_rows * 100
                    if total_rows > 0 else 0
                )
                for column in df.columns
            ],
            "Unique Values": [
                df[column].nunique()
                for column in df.columns
            ]
        })

        st.dataframe(column_quality.round(2), use_container_width=True)

        st.divider()
        st.subheader("Data Quality Visualization")

        miss_by_col = df.isnull().sum()
        miss_by_col = miss_by_col[miss_by_col > 0].sort_values(ascending=True)

        if not miss_by_col.empty:
            mdf = miss_by_col.reset_index()
            mdf.columns = ["Column", "Missing"]
            fig_quality = px.bar(
                mdf, x="Missing", y="Column", orientation="h",
                color="Missing", color_continuous_scale="Reds",
                title="Missing values by column"
            )
            fig_quality.update_layout(
                showlegend=False,
                height=max(280, len(mdf) * 24),
                margin=dict(l=8, r=8, t=40, b=8)
            )
            st.plotly_chart(fig_quality, use_container_width=True)
        else:
            st.success("No missing values to visualize.")

        st.divider()
        st.subheader("Data Type Validation")

        type_flags = []

        for column in df.columns:
            series = df[column]
            dtype = str(series.dtype)

            if dtype in ("object", "string"):
                numeric_ratio = (
                    pd.to_numeric(series, errors="coerce").notna().sum()
                    / max(len(series), 1)
                )
                if numeric_ratio >= 0.9:
                    type_flags.append(
                        (column, dtype, "Looks numeric - convert to Float/Int")
                    )
                    continue
                date_ratio = (
                    pd.to_datetime(series, errors="coerce").notna().sum()
                    / max(len(series), 1)
                )
                if date_ratio >= 0.8:
                    type_flags.append(
                        (column, dtype, "Looks like dates - convert to DateTime")
                    )

        if type_flags:
            flag_df = pd.DataFrame(
                type_flags,
                columns=["Column", "Current Type", "Recommendation"]
            )
            st.dataframe(flag_df, use_container_width=True)
        else:
            st.success("No type mismatches detected - dtypes look appropriate.")

        st.divider()
        st.subheader("Unique Value Distribution")

        cardinality = []

        for column in df.columns:
            unique_count = df[column].nunique(dropna=True)
            ratio = unique_count / max(total_rows, 1)
            if ratio > 0.9:
                category = "High (identifier-like)"
            elif ratio > 0.1:
                category = "Medium"
            else:
                category = "Low"
            cardinality.append(
                (column, unique_count, f"{ratio:.2%}", category)
            )

        card_df = pd.DataFrame(
            cardinality,
            columns=["Column", "Unique Values", "Unique Ratio", "Cardinality"]
        )
        st.dataframe(card_df, use_container_width=True)

        st.divider()
        st.subheader("Data Quality Recommendations")

        recommendations = []

        if missing_count > 0:
            recommendations.append(
                "Handle missing values using the Data Cleaning page."
            )

        if duplicate_count > 0:
            recommendations.append(
                "Remove duplicate rows using the Data Cleaning page."
            )

        if missing_count == 0 and duplicate_count == 0:
            recommendations.append(
                "Your dataset has no missing values or duplicate rows."
            )

        for recommendation in recommendations:
            st.info(recommendation)

        st.divider()
        st.subheader("Download Quality Report")

        quality_csv = column_quality.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Quality Report",
            data=quality_csv,
            file_name="datalens_quality_report.csv",
            mime="text/csv"
        )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Smart Insights
elif page == "Smart Insights":

    st.title("Smart Insights")
    st.write(
        "One click, no configuration: the engine scans the loaded "
        "dataset and reports plain-language findings — data health "
        "(missing values, duplicates, constant and identifier columns), "
        "the strongest numeric relationships, skewed distributions, "
        "notable outliers and dominant categories, each with concrete "
        "numbers and a practical next step."
    )

    if st.session_state.df is not None:

        df = st.session_state.df

        if build_insights is None:
            st.error(
                "The Smart Insights module could not be loaded "
                "(datalens/insights.py is missing)."
            )
        else:
            _found = build_insights(df)
            for _item in _found:
                _text = f"**{_item['title']}** — {_item['detail']}"
                if _item["level"] == "warn":
                    st.warning(_text)
                elif _item["level"] == "tip":
                    st.success(_text)
                else:
                    st.info(_text)
            _md = "\n".join(f"- **{i['title']}** — {i['detail']}"
                            for i in _found)
            st.divider()
            st.download_button(
                label="Download Insights as Markdown",
                data=f"# DataLens — Smart Insights\n\n{_md}\n",
                file_name="datalens_smart_insights.md",
                mime="text/markdown",
                key="insights_md_download"
            )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Data Transformation Studio
elif page == "Data Transformation Studio":

    st.title("Data Transformation Studio")
    st.write("Transform, modify and prepare your dataset for analysis.")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        st.divider()
        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", len(df))

        with col2:
            st.metric("Total Columns", len(df.columns))

        with col3:
            st.metric(
                "Numeric Columns",
                len(df.select_dtypes(include="number").columns)
            )

        st.divider()
        st.subheader("1. Rename Columns")

        with st.form("rename_column_form"):

            selected_column = st.selectbox(
                "Select Column",
                df.columns.tolist(),
                key="rename_select"
            )

            new_column_name = st.text_input(
                "Enter New Column Name",
                value=str(selected_column),
                key="rename_new_name"
            )

            rename_submit = st.form_submit_button("Rename Column")

            if rename_submit:

                new_column_name = new_column_name.strip()

                if not new_column_name:
                    st.error("Column name cannot be empty.")

                elif (
                    new_column_name != selected_column
                    and new_column_name in df.columns
                ):
                    st.error("This column name already exists.")

                else:

                    updated_df = st.session_state.df.copy()
                    updated_df = updated_df.rename(
                        columns={selected_column: new_column_name}
                    )

                    st.session_state.df = updated_df
                    st.success("Column renamed successfully!")
                    st.rerun()

        st.divider()
        st.subheader("2. Change Column Data Type")

        with st.form("change_dtype_form"):

            dtype_column = st.selectbox(
                "Select Column",
                df.columns.tolist(),
                key="dtype_column"
            )

            target_dtype = st.selectbox(
                "Select New Data Type",
                ["Integer", "Float", "String", "DateTime", "Category"]
            )

            dtype_submit = st.form_submit_button("Convert Data Type")

            if dtype_submit:

                try:

                    updated_df = st.session_state.df.copy()

                    if target_dtype == "Integer":
                        updated_df[dtype_column] = pd.to_numeric(
                            updated_df[dtype_column],
                            errors="raise"
                        ).astype("Int64")

                    elif target_dtype == "Float":
                        updated_df[dtype_column] = pd.to_numeric(
                            updated_df[dtype_column],
                            errors="raise"
                        ).astype(float)

                    elif target_dtype == "String":
                        updated_df[dtype_column] = (
                            updated_df[dtype_column].astype("string")
                        )

                    elif target_dtype == "DateTime":
                        updated_df[dtype_column] = pd.to_datetime(
                            updated_df[dtype_column],
                            errors="raise"
                        )

                    elif target_dtype == "Category":
                        updated_df[dtype_column] = (
                            updated_df[dtype_column].astype("category")
                        )

                    st.session_state.df = updated_df

                    st.success(
                        f"{dtype_column} converted to "
                        f"{target_dtype} successfully!"
                    )

                    st.rerun()

                except Exception as e:
                    st.error(f"Unable to convert data type: {e}")

        st.divider()
        st.subheader("3. Create Calculated Column")

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if len(numeric_columns) >= 2:

            with st.form("calculated_column_form"):

                calculated_column_name = st.text_input(
                    "New Column Name",
                    placeholder="Example: Total_Sales"
                )

                col1, col2 = st.columns(2)

                with col1:
                    first_column = st.selectbox(
                        "First Numeric Column",
                        numeric_columns
                    )

                with col2:
                    second_column = st.selectbox(
                        "Second Numeric Column",
                        numeric_columns
                    )

                operation = st.selectbox(
                    "Select Operation",
                    [
                        "Addition (+)",
                        "Subtraction (-)",
                        "Multiplication (*)",
                        "Division (/)"
                    ]
                )

                calculate_submit = st.form_submit_button(
                    "Create Calculated Column"
                )

                if calculate_submit:

                    new_name = calculated_column_name.strip()

                    if not new_name:
                        st.error("Please enter a column name.")

                    elif new_name in df.columns:
                        st.error("A column with this name already exists.")

                    else:

                        updated_df = st.session_state.df.copy()

                        try:

                            if operation == "Addition (+)":
                                updated_df[new_name] = (
                                    updated_df[first_column]
                                    + updated_df[second_column]
                                )

                            elif operation == "Subtraction (-)":
                                updated_df[new_name] = (
                                    updated_df[first_column]
                                    - updated_df[second_column]
                                )

                            elif operation == "Multiplication (*)":
                                updated_df[new_name] = (
                                    updated_df[first_column]
                                    * updated_df[second_column]
                                )

                            elif operation == "Division (/)":
                                updated_df[new_name] = (
                                    updated_df[first_column]
                                    / updated_df[second_column].replace(
                                        0, np.nan
                                    )
                                )

                            updated_df[new_name] = updated_df[
                                new_name
                            ].replace([np.inf, -np.inf], np.nan)

                            st.session_state.df = updated_df

                            st.success(
                                f"Calculated column '{new_name}' "
                                "created successfully!"
                            )

                            st.rerun()

                        except Exception as e:
                            st.error(
                                f"Unable to create calculated column: {e}"
                            )

        else:
            st.info(
                "At least two numeric columns are required "
                "to create a calculated column."
            )

        st.divider()
        st.subheader("4. Remove Unnecessary Columns")

        with st.form("drop_columns_form"):

            columns_to_drop = st.multiselect(
                "Select Columns to Remove",
                df.columns.tolist()
            )

            drop_submit = st.form_submit_button(
                "Remove Selected Columns"
            )

            if drop_submit:

                if not columns_to_drop:
                    st.warning("Please select at least one column.")

                elif len(columns_to_drop) == len(df.columns):
                    st.error(
                        "You cannot remove every column from the dataset."
                    )

                else:

                    updated_df = st.session_state.df.drop(
                        columns=columns_to_drop
                    )

                    st.session_state.df = updated_df

                    st.success(
                        f"{len(columns_to_drop)} column(s) "
                        "removed successfully!"
                    )

                    st.rerun()

        st.divider()
        st.subheader("5. Mathematical Transformations")

        if numeric_columns:

            with st.form("math_transform_form"):

                mt_col1, mt_col2 = st.columns(2)

                with mt_col1:
                    math_column = st.selectbox(
                        "Select Numeric Column",
                        numeric_columns,
                        key="math_column"
                    )

                with mt_col2:
                    math_operation = st.selectbox(
                        "Select Transformation",
                        [
                            "Log (ln)",
                            "Square Root",
                            "Square",
                            "Cube",
                            "Absolute",
                            "Reciprocal",
                            "Z-Score (Standardize)",
                            "Min-Max Scale (0-1)"
                        ],
                        key="math_operation"
                    )

                math_new_name = st.text_input(
                    "New Column Name",
                    placeholder="Leave blank to overwrite the source column",
                    key="math_new_name"
                )

                math_submit = st.form_submit_button("Apply Transformation")

                if math_submit:

                    new_name = math_new_name.strip()
                    target_name = new_name if new_name else math_column

                    if new_name and new_name in df.columns and new_name != math_column:
                        st.error("A column with this name already exists.")
                    else:

                        updated_df = st.session_state.df.copy()
                        series = pd.to_numeric(
                            updated_df[math_column], errors="coerce"
                        )

                        try:

                            if math_operation == "Log (ln)":
                                transformed = np.log(series.replace(0, np.nan))

                            elif math_operation == "Square Root":
                                transformed = np.sqrt(series.clip(lower=0))

                            elif math_operation == "Square":
                                transformed = series ** 2

                            elif math_operation == "Cube":
                                transformed = series ** 3

                            elif math_operation == "Absolute":
                                transformed = series.abs()

                            elif math_operation == "Reciprocal":
                                transformed = 1 / series.replace(0, np.nan)

                            elif math_operation == "Z-Score (Standardize)":
                                mean, std = series.mean(), series.std()
                                if std and std != 0:
                                    transformed = (series - mean) / std
                                else:
                                    transformed = series * 0

                            elif math_operation == "Min-Max Scale (0-1)":
                                lo, hi = series.min(), series.max()
                                if hi != lo:
                                    transformed = (series - lo) / (hi - lo)
                                else:
                                    transformed = series * 0

                            updated_df[target_name] = transformed.replace(
                                [np.inf, -np.inf], np.nan
                            )
                            st.session_state.df = updated_df

                            st.success(
                                f"Transformation '{math_operation}' applied "
                                f"to '{target_name}'."
                            )
                            st.rerun()

                        except Exception as e:
                            st.error(f"Unable to apply transformation: {e}")
        else:
            st.info("No numeric columns available for mathematical transformation.")

        st.divider()
        st.subheader("6. Transformed Dataset Preview")

        st.dataframe(
            st.session_state.df,
            use_container_width=True
        )

        st.divider()
        st.subheader("7. Export Transformed Dataset")

        transformed_csv = st.session_state.df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Transformed CSV",
            data=transformed_csv,
            file_name="datalens_transformed_data.csv",
            mime="text/csv"
        )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Data Cleaning 2.0
elif page == "Data Cleaning":

    st.title("Data Cleaning 2.0")
    st.write(
        "Clean missing values, duplicates, empty data and inconsistent text."
    )

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        # Initial dataset statistics
        total_rows_before = len(df)
        total_columns_before = len(df.columns)
        missing_before = int(df.isnull().sum().sum())
        duplicates_before = int(df.duplicated().sum())

        st.divider()
        st.subheader("Dataset Cleaning Overview")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Rows", total_rows_before)

        with col2:
            st.metric("Total Columns", total_columns_before)

        with col3:
            st.metric("Missing Values", missing_before)

        with col4:
            st.metric("Duplicate Rows", duplicates_before)

        st.divider()

        # 1. Duplicate Rows
        st.subheader("1. Duplicate Rows")

        duplicate_rows = df[df.duplicated(keep=False)]

        if duplicates_before > 0:

            st.warning(
                f"{duplicates_before} duplicate rows found."
            )

            with st.expander("Preview Duplicate Rows"):

                st.dataframe(
                    duplicate_rows,
                    use_container_width=True
                )

            if st.button(
                "Remove Duplicate Rows",
                key="clean_remove_duplicates"
            ):

                updated_df = st.session_state.df.drop_duplicates().copy()

                removed_count = (
                    len(st.session_state.df) - len(updated_df)
                )

                st.session_state.df = updated_df

                st.session_state["cleaning_last_action"] = (
                    f"Removed {removed_count} duplicate rows."
                )

                st.success(
                    f"{removed_count} duplicate rows removed."
                )

                st.rerun()

        else:
            st.success("No duplicate rows found.")

        st.divider()

        # 2. Missing Values
        st.subheader("2. Handle Missing Values")

        missing_by_column = df.isnull().sum()

        missing_report = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": missing_by_column.values,
            "Missing Percentage": [
                (
                    df[column].isnull().sum() / len(df) * 100
                    if len(df) > 0 else 0
                )
                for column in df.columns
            ]
        })

        if missing_before > 0:

            st.dataframe(
                missing_report[missing_report["Missing Values"] > 0]
                .round(2),
                use_container_width=True
            )

            missing_columns = [
                column for column in df.columns
                if df[column].isnull().any()
            ]

            with st.form("missing_values_form"):

                selected_missing_columns = st.multiselect(
                    "Select Columns to Clean",
                    missing_columns,
                    default=missing_columns
                )

                missing_method = st.selectbox(
                    "Choose Missing Value Strategy",
                    [
                        "Mean",
                        "Median",
                        "Mode",
                        "Custom Value",
                        "Remove Rows"
                    ]
                )

                custom_value = st.text_input(
                    "Custom Replacement Value",
                    placeholder="Enter a value",
                    help="Used only when Custom Value is selected."
                )

                missing_submit = st.form_submit_button(
                    "Apply Missing Value Cleaning"
                )

                if missing_submit:

                    if not selected_missing_columns:

                        st.warning(
                            "Select at least one column."
                        )

                    else:

                        updated_df = st.session_state.df.copy()

                        try:

                            if missing_method == "Remove Rows":

                                updated_df = updated_df.dropna(
                                    subset=selected_missing_columns
                                )

                            elif missing_method == "Mean":

                                for column in selected_missing_columns:

                                    if pd.api.types.is_numeric_dtype(
                                        updated_df[column]
                                    ):

                                        mean_value = updated_df[
                                            column
                                        ].mean()

                                        if pd.notna(mean_value):

                                            updated_df[column] = (
                                                updated_df[column].fillna(
                                                    mean_value
                                                )
                                            )

                                    else:

                                        st.warning(
                                            f"{column} is not numeric. "
                                            "Mean cannot be applied."
                                        )

                            elif missing_method == "Median":

                                for column in selected_missing_columns:

                                    if pd.api.types.is_numeric_dtype(
                                        updated_df[column]
                                    ):

                                        median_value = updated_df[
                                            column
                                        ].median()

                                        if pd.notna(median_value):

                                            updated_df[column] = (
                                                updated_df[column].fillna(
                                                    median_value
                                                )
                                            )

                                    else:

                                        st.warning(
                                            f"{column} is not numeric. "
                                            "Median cannot be applied."
                                        )

                            elif missing_method == "Mode":

                                for column in selected_missing_columns:

                                    mode_values = updated_df[
                                        column
                                    ].mode(dropna=True)

                                    if not mode_values.empty:

                                        updated_df[column] = (
                                            updated_df[column].fillna(
                                                mode_values.iloc[0]
                                            )
                                        )

                            elif missing_method == "Custom Value":

                                if not custom_value.strip():

                                    st.error(
                                        "Enter a custom replacement value."
                                    )

                                    st.stop()

                                for column in selected_missing_columns:

                                    if pd.api.types.is_numeric_dtype(
                                        updated_df[column]
                                    ):

                                        replacement_value = pd.to_numeric(
                                            custom_value,
                                            errors="coerce"
                                        )

                                        if pd.isna(replacement_value):

                                            st.error(
                                                f"Enter a valid numeric value "
                                                f"for {column}."
                                            )

                                            st.stop()

                                        updated_df[column] = (
                                            updated_df[column].fillna(
                                                replacement_value
                                            )
                                        )

                                    else:

                                        updated_df[column] = (
                                            updated_df[column].fillna(
                                                custom_value
                                            )
                                        )

                            st.session_state.df = updated_df

                            st.session_state["cleaning_last_action"] = (
                                f"Applied {missing_method} strategy "
                                f"to {len(selected_missing_columns)} columns."
                            )

                            st.success(
                                "Missing value cleaning applied successfully!"
                            )

                            st.rerun()

                        except Exception as e:

                            st.error(
                                f"Unable to clean missing values: {e}"
                            )

        else:
            st.success("No missing values found in your dataset.")

        st.divider()

        # 3. Empty Rows
        st.subheader("3. Remove Completely Empty Rows")

        empty_row_count = int(df.isnull().all(axis=1).sum())

        st.metric(
            "Completely Empty Rows",
            empty_row_count
        )

        if empty_row_count > 0:

            if st.button(
                "Remove Empty Rows",
                key="remove_empty_rows"
            ):

                updated_df = st.session_state.df.dropna(
                    how="all"
                ).copy()

                removed_count = len(st.session_state.df) - len(updated_df)

                st.session_state.df = updated_df

                st.session_state["cleaning_last_action"] = (
                    f"Removed {removed_count} completely empty rows."
                )

                st.success(
                    f"{removed_count} empty rows removed."
                )

                st.rerun()

        else:
            st.success("No completely empty rows found.")

        st.divider()

        # 4. Empty Columns
        st.subheader("4. Remove Completely Empty Columns")

        empty_columns = [
            column for column in df.columns
            if df[column].isnull().all()
        ]

        st.metric(
            "Completely Empty Columns",
            len(empty_columns)
        )

        if empty_columns:

            st.write("Empty columns:", ", ".join(map(str, empty_columns)))

            if st.button(
                "Remove Empty Columns",
                key="remove_empty_columns"
            ):

                if len(empty_columns) == len(df.columns):
                    st.error(
                        "You cannot remove every column from the dataset."
                    )

                else:

                    updated_df = st.session_state.df.drop(
                        columns=empty_columns
                    ).copy()

                    st.session_state.df = updated_df

                    st.session_state["cleaning_last_action"] = (
                        f"Removed {len(empty_columns)} empty columns."
                    )

                    st.success(
                        f"{len(empty_columns)} empty columns removed."
                    )

                    st.rerun()

        else:
            st.success("No completely empty columns found.")

        st.divider()

        # 5. Text Cleaning
        st.subheader("5. Text Cleaning")

        text_columns = df.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()

        if text_columns:

            with st.form("text_cleaning_form"):

                selected_text_columns = st.multiselect(
                    "Select Text Columns",
                    text_columns
                )

                text_operation = st.selectbox(
                    "Choose Text Cleaning Operation",
                    [
                        "Trim Extra Spaces",
                        "Convert to Lowercase",
                        "Convert to Uppercase",
                        "Convert to Title Case"
                    ]
                )

                text_submit = st.form_submit_button(
                    "Apply Text Cleaning"
                )

                if text_submit:

                    if not selected_text_columns:

                        st.warning(
                            "Select at least one text column."
                        )

                    else:

                        updated_df = st.session_state.df.copy()

                        try:

                            for column in selected_text_columns:

                                # Convert selected column to pandas string
                                # so missing values remain missing.

                                text_series = updated_df[column].astype(
                                    "string"
                                )

                                if text_operation == "Trim Extra Spaces":

                                    updated_df[column] = (
                                        text_series.str.strip()
                                        .str.replace(
                                            r"\s+",
                                            " ",
                                            regex=True
                                        )
                                    )

                                elif text_operation == "Convert to Lowercase":

                                    updated_df[column] = (
                                        text_series.str.lower()
                                    )

                                elif text_operation == "Convert to Uppercase":

                                    updated_df[column] = (
                                        text_series.str.upper()
                                    )

                                elif text_operation == "Convert to Title Case":

                                    updated_df[column] = (
                                        text_series.str.title()
                                    )

                            st.session_state.df = updated_df

                            st.session_state["cleaning_last_action"] = (
                                f"{text_operation} applied to "
                                f"{len(selected_text_columns)} columns."
                            )

                            st.success(
                                "Text cleaning applied successfully!"
                            )

                            st.rerun()

                        except Exception as e:

                            st.error(
                                f"Unable to clean text: {e}"
                            )

        else:

            st.info(
                "No text columns found in your dataset."
            )

        st.divider()

        # 6. Outlier Treatment
        st.subheader("6. Outlier Treatment")

        numeric_columns_clean = df.select_dtypes(include=np.number).columns.tolist()

        if numeric_columns_clean:

            with st.form("outlier_treatment_form"):

                ot_col1, ot_col2 = st.columns(2)

                with ot_col1:
                    outlier_column = st.selectbox(
                        "Select Numeric Column",
                        numeric_columns_clean,
                        key="clean_outlier_column"
                    )

                with ot_col2:
                    outlier_method = st.selectbox(
                        "Detection Method",
                        ["IQR (1.5x)", "Z-Score (>3)"],
                        key="clean_outlier_method"
                    )

                outlier_action = st.selectbox(
                    "Treatment",
                    ["Cap to bounds (winsorize)", "Remove outlier rows"],
                    key="clean_outlier_action"
                )

                outlier_submit = st.form_submit_button("Apply Outlier Treatment")

                if outlier_submit:

                    updated_df = st.session_state.df.copy()
                    series = pd.to_numeric(
                        updated_df[outlier_column], errors="coerce"
                    )

                    try:

                        if outlier_method == "IQR (1.5x)":
                            q1 = series.quantile(0.25)
                            q3 = series.quantile(0.75)
                            iqr = q3 - q1
                            lower = q1 - 1.5 * iqr
                            upper = q3 + 1.5 * iqr

                            if outlier_action == "Cap to bounds (winsorize)":
                                updated_df[outlier_column] = series.clip(
                                    lower=lower, upper=upper
                                )
                                treated = int(
                                    ((series < lower) | (series > upper)).sum()
                                )
                                msg = (
                                    f"Capped {treated} outlier(s) in "
                                    f"{outlier_column} to "
                                    f"[{lower:.2f}, {upper:.2f}]."
                                )
                            else:
                                mask = (series >= lower) & (series <= upper)
                                updated_df = updated_df[mask]
                                msg = (
                                    f"Removed "
                                    f"{len(st.session_state.df) - len(updated_df)} "
                                    f"outlier row(s) from {outlier_column}."
                                )

                        else:  # Z-Score
                            mean = series.mean()
                            std = series.std()
                            if std and std != 0:
                                z = (series - mean) / std
                            else:
                                z = series * 0

                            if outlier_action == "Cap to bounds (winsorize)":
                                lower = mean - 3 * std
                                upper = mean + 3 * std
                                updated_df[outlier_column] = series.clip(
                                    lower=lower, upper=upper
                                )
                                treated = int((z.abs() > 3).sum())
                                msg = (
                                    f"Capped {treated} outlier(s) in "
                                    f"{outlier_column} (|z|>3)."
                                )
                            else:
                                mask = z.abs() <= 3
                                updated_df = updated_df[mask]
                                msg = (
                                    f"Removed "
                                    f"{len(st.session_state.df) - len(updated_df)} "
                                    f"outlier row(s) from {outlier_column} (|z|>3)."
                                )

                        st.session_state.df = updated_df
                        st.session_state["cleaning_last_action"] = msg
                        st.success(msg)
                        st.rerun()

                    except Exception as e:
                        st.error(f"Unable to apply outlier treatment: {e}")
        else:
            st.info("No numeric columns available for outlier treatment.")

        st.divider()

        # 7. Cleaning Summary
        st.subheader("7. Cleaning Summary")

        current_df = st.session_state.df.copy()

        total_rows_after = len(current_df)
        total_columns_after = len(current_df.columns)
        missing_after = int(current_df.isnull().sum().sum())
        duplicates_after = int(current_df.duplicated().sum())

        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:

            st.markdown("**Before Cleaning**")

            st.metric("Rows", total_rows_before)
            st.metric("Columns", total_columns_before)
            st.metric("Missing Values", missing_before)
            st.metric("Duplicate Rows", duplicates_before)

        with summary_col2:

            st.markdown("**Current Dataset**")

            st.metric(
                "Rows",
                total_rows_after,
                delta=total_rows_after - total_rows_before
            )

            st.metric(
                "Columns",
                total_columns_after,
                delta=total_columns_after - total_columns_before
            )

            st.metric(
                "Missing Values",
                missing_after,
                delta=missing_after - missing_before,
                delta_color="inverse"
            )

            st.metric(
                "Duplicate Rows",
                duplicates_after,
                delta=duplicates_after - duplicates_before,
                delta_color="inverse"
            )

        if "cleaning_last_action" in st.session_state:

            st.info(
                f"Last cleaning operation: "
                f"{st.session_state.cleaning_last_action}"
            )

        st.divider()
        st.subheader("8. Cleaned Dataset Preview")

        st.dataframe(
            current_df.head(20),
            use_container_width=True
        )

        st.caption(
            f"Showing up to 20 rows from {len(current_df)} total rows."
        )

        st.divider()
        st.subheader("9. Download Cleaned Dataset")

        cleaned_csv = current_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Cleaned CSV",
            data=cleaned_csv,
            file_name="datalens_cleaned_data.csv",
            mime="text/csv"
        )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Data Filtering 2.0
elif page == "Data Filtering":

    st.title("Data Filtering 2.0")
    st.write(
        "Apply advanced filters using text, numeric and date conditions."
    )

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        st.divider()
        st.subheader("1. Filter Configuration")

        # Identify column types
        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        # Detect date-like columns without modifying the original dataset
        date_columns = []

        for column in df.columns:

            if column in numeric_columns:
                continue

            converted_dates = pd.to_datetime(
                df[column],
                errors="coerce"
            )

            valid_dates = converted_dates.notna().sum()

            if valid_dates > 0 and (
                valid_dates / max(len(df), 1)
            ) >= 0.8:
                date_columns.append(column)

        text_columns = [
            column for column in df.columns
            if column not in numeric_columns
            and column not in date_columns
        ]

        st.caption(
            f"Detected {len(numeric_columns)} numeric, "
            f"{len(text_columns)} text/category and "
            f"{len(date_columns)} date-like columns."
        )

        # Store filter conditions
        if "filter_conditions" not in st.session_state:
            st.session_state.filter_conditions = []

        if "filter_logic" not in st.session_state:
            st.session_state.filter_logic = "AND"

        if "filter_reset_counter" not in st.session_state:
            st.session_state.filter_reset_counter = 0

        # Reset filters
        if st.button(
            "Reset All Filters",
            key="reset_all_filters"
        ):

            st.session_state.filter_conditions = []
            st.session_state.filter_logic = "AND"
            st.session_state.filter_reset_counter += 1

            st.rerun()

        st.divider()
        st.subheader("2. Add Filter Conditions")

        filter_type = st.selectbox(
            "Select Filter Type",
            [
                "Text / Category Filter",
                "Numeric Range Filter",
                "Date Range Filter"
            ],
            key="filter_type"
        )

        available_columns = []

        if filter_type == "Text / Category Filter":
            available_columns = text_columns

        elif filter_type == "Numeric Range Filter":
            available_columns = numeric_columns

        elif filter_type == "Date Range Filter":
            available_columns = date_columns

        if available_columns:

            selected_column = st.selectbox(
                "Select Column",
                available_columns,
                key="filter_column"
            )

            if filter_type == "Text / Category Filter":

                unique_values = (
                    df[selected_column]
                    .dropna()
                    .unique()
                    .tolist()
                )

                selected_values = st.multiselect(
                    "Select Values",
                    unique_values,
                    key="filter_text_values"
                )

                if st.button(
                    "Add Text Filter",
                    key="add_text_filter"
                ):

                    if not selected_values:
                        st.warning("Select at least one value.")

                    else:

                        st.session_state.filter_conditions.append({
                            "type": "text",
                            "column": selected_column,
                            "values": selected_values
                        })

                        st.success("Text filter added!")
                        st.rerun()

            elif filter_type == "Numeric Range Filter":

                numeric_series = pd.to_numeric(
                    df[selected_column],
                    errors="coerce"
                ).dropna()

                if not numeric_series.empty:

                    minimum = float(numeric_series.min())
                    maximum = float(numeric_series.max())

                    if minimum == maximum:
                        st.info(
                            f"All valid values in this column are "
                            f"{minimum}."
                        )

                    else:

                        selected_range = st.slider(
                            "Select Numeric Range",
                            min_value=minimum,
                            max_value=maximum,
                            value=(minimum, maximum),
                            key="filter_numeric_range"
                        )

                        if st.button(
                            "Add Numeric Filter",
                            key="add_numeric_filter"
                        ):

                            st.session_state.filter_conditions.append({
                                "type": "numeric",
                                "column": selected_column,
                                "minimum": selected_range[0],
                                "maximum": selected_range[1]
                            })

                            st.success("Numeric filter added!")
                            st.rerun()

                else:
                    st.warning(
                        "This column has no valid numeric values."
                    )

            elif filter_type == "Date Range Filter":

                converted_dates = pd.to_datetime(
                    df[selected_column],
                    errors="coerce"
                )

                valid_dates = converted_dates.dropna()

                if not valid_dates.empty:

                    minimum_date = valid_dates.min().date()
                    maximum_date = valid_dates.max().date()

                    date_range = st.date_input(
                        "Select Date Range",
                        value=(minimum_date, maximum_date),
                        min_value=minimum_date,
                        max_value=maximum_date,
                        key="filter_date_range"
                    )

                    if st.button(
                        "Add Date Filter",
                        key="add_date_filter"
                    ):

                        if len(date_range) == 2:

                            st.session_state.filter_conditions.append({
                                "type": "date",
                                "column": selected_column,
                                "start": date_range[0],
                                "end": date_range[1]
                            })

                            st.success("Date filter added!")
                            st.rerun()

                        else:
                            st.warning(
                                "Please select both start and end dates."
                            )

                else:
                    st.warning(
                        "No valid dates found in this column."
                    )

        else:

            st.info(
                f"No columns available for {filter_type.lower()}."
            )

        st.divider()
        st.subheader("3. Active Filter Conditions")

        conditions = st.session_state.filter_conditions

        if conditions:

            filter_logic = st.radio(
                "Combine Multiple Conditions Using",
                ["AND", "OR"],
                horizontal=True,
                key="filter_logic_selector"
            )

            st.session_state.filter_logic = filter_logic

            for index, condition in enumerate(conditions):

                with st.container(border=True):

                    col1, col2 = st.columns([5, 1])

                    with col1:

                        st.markdown(
                            f"**Condition {index + 1}: "
                            f"{condition['column']}**"
                        )

                        if condition["type"] == "text":

                            st.caption(
                                "Text filter: "
                                + ", ".join(
                                    map(str, condition["values"])
                                )
                            )

                        elif condition["type"] == "numeric":

                            st.caption(
                                f"Numeric range: "
                                f"{condition['minimum']} to "
                                f"{condition['maximum']}"
                            )

                        elif condition["type"] == "date":

                            st.caption(
                                f"Date range: {condition['start']} "
                                f"to {condition['end']}"
                            )

                    with col2:

                        if st.button(
                            "Remove",
                            key=f"remove_filter_{index}"
                        ):

                            st.session_state.filter_conditions.pop(index)
                            st.rerun()

        else:

            st.info(
                "No active filters. Add a condition above to filter data."
            )

        # Apply filters
        filtered_df = df.copy()

        if conditions:

            condition_results = []

            for condition in conditions:

                column = condition["column"]

                if column not in df.columns:
                    continue

                if condition["type"] == "text":

                    result = df[column].isin(
                        condition["values"]
                    )

                elif condition["type"] == "numeric":

                    numeric_series = pd.to_numeric(
                        df[column],
                        errors="coerce"
                    )

                    result = (
                        (numeric_series >= condition["minimum"])
                        & (numeric_series <= condition["maximum"])
                    )

                elif condition["type"] == "date":

                    date_series = pd.to_datetime(
                        df[column],
                        errors="coerce"
                    )

                    result = (
                        (date_series.dt.date >= condition["start"])
                        & (date_series.dt.date <= condition["end"])
                    )

                else:
                    continue

                condition_results.append(
                    result.fillna(False)
                )

            if condition_results:

                if st.session_state.filter_logic == "AND":

                    combined_result = condition_results[0]

                    for result in condition_results[1:]:
                        combined_result = combined_result & result

                else:

                    combined_result = condition_results[0]

                    for result in condition_results[1:]:
                        combined_result = combined_result | result

                filtered_df = df[combined_result].copy()

        st.divider()
        st.subheader("4. Filtering Results")

        original_rows = len(df)
        filtered_rows = len(filtered_df)
        removed_rows = original_rows - filtered_rows

        retained_percentage = (
            filtered_rows / original_rows * 100
            if original_rows > 0 else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Original Rows", f"{original_rows:,}")

        with col2:
            st.metric("Filtered Rows", f"{filtered_rows:,}")

        with col3:
            st.metric("Removed Rows", f"{removed_rows:,}")

        with col4:
            st.metric(
                "Rows Retained",
                f"{retained_percentage:.2f}%"
            )

        st.progress(int(round(retained_percentage)))

        if filtered_df.empty:
            st.warning(
                "No rows match the selected filter conditions."
            )
        else:
            st.success(
                f"{filtered_rows:,} rows match your filter conditions."
            )

        st.divider()
        st.subheader("5. Filtered Dataset Preview")

        preview_rows = st.slider(
            "Number of rows to preview",
            min_value=5,
            max_value=50,
            value=10,
            key="filtered_preview_rows"
        )

        st.dataframe(
            filtered_df.head(preview_rows),
            use_container_width=True
        )

        st.caption(
            f"Showing {min(preview_rows, filtered_rows):,} "
            f"of {filtered_rows:,} filtered rows."
        )

        st.divider()
        st.subheader("6. Export Filtered Dataset")

        filtered_csv = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Filtered CSV",
            data=filtered_csv,
            file_name="datalens_filtered_data.csv",
            mime="text/csv",
            key="download_filtered_csv"
        )

        st.divider()
        st.subheader("7. Saved Filter Presets")

        if "filter_presets" not in st.session_state:
            st.session_state.filter_presets = {}

        preset_col1, preset_col2 = st.columns([2, 3])

        with preset_col1:

            preset_name = st.text_input(
                "Preset name",
                placeholder="e.g. High-value customers",
                key="filter_preset_name"
            )

            if st.button(
                "Save Current Filters",
                key="save_filter_preset",
                use_container_width=True
            ):

                name = preset_name.strip()

                if not name:
                    st.warning("Enter a preset name.")
                elif not st.session_state.filter_conditions:
                    st.warning("No active filters to save.")
                else:
                    st.session_state.filter_presets[name] = {
                        "conditions": list(st.session_state.filter_conditions),
                        "logic": st.session_state.filter_logic,
                    }
                    st.success(f"Preset '{name}' saved.")
                    st.rerun()

        with preset_col2:

            if st.session_state.filter_presets:
                preset_names = list(st.session_state.filter_presets.keys())
                chosen = st.selectbox(
                    "Load a preset", preset_names, key="filter_preset_select"
                )

                load_col, del_col = st.columns(2)

                with load_col:
                    if st.button(
                        "Load", key="load_filter_preset", use_container_width=True
                    ):
                        preset = st.session_state.filter_presets[chosen]
                        st.session_state.filter_conditions = list(
                            preset["conditions"]
                        )
                        st.session_state.filter_logic = preset["logic"]
                        st.success(f"Loaded preset '{chosen}'.")
                        st.rerun()

                with del_col:
                    if st.button(
                        "Delete", key="delete_filter_preset",
                        use_container_width=True
                    ):
                        st.session_state.filter_presets.pop(chosen, None)
                        st.rerun()
            else:
                st.info("No saved presets yet.")

    else:

        st.info("Upload a dataset from the Dashboard first.")


# Visualizations 2.0
elif page == "Visualizations":

    st.title("Visualizations")
    st.write(
        "Create interactive charts and explore patterns in your dataset."
    )

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        st.divider()
        st.subheader("Create Interactive Charts")

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        all_columns = df.columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category", "string", "bool"]
        ).columns.tolist()

        chart_types = [
            "Bar Chart",
            "Line Chart",
            "Scatter Plot",
            "Pie Chart",
            "Area Chart",
            "Histogram",
            "Box Plot",
            "Violin Plot"
        ]

        chart_type = st.selectbox(
            "Select Chart Type",
            chart_types,
            key="visualization_chart_type"
        )

        st.divider()
        st.subheader("Chart Appearance")

        appearance_col1, appearance_col2 = st.columns(2)

        with appearance_col1:

            chart_title = st.text_input(
                "Chart Title",
                value=f"{chart_type} - DataLens",
                key="visualization_title"
            )

        with appearance_col2:

            color_palette = st.selectbox(
                "Choose Color Palette",
                [
                    "Plotly",
                    "D3",
                    "G10",
                    "Set1",
                    "Pastel",
                    "Bold",
                    "Dark24",
                    "Safe"
                ],
                key="visualization_palette"
            )

        palette_options = {
            "Plotly": px.colors.qualitative.Plotly,
            "D3": px.colors.qualitative.D3,
            "G10": px.colors.qualitative.G10,
            "Set1": px.colors.qualitative.Set1,
            "Pastel": px.colors.qualitative.Pastel,
            "Bold": px.colors.qualitative.Bold,
            "Dark24": px.colors.qualitative.Dark24,
            "Safe": px.colors.qualitative.Safe
        }

        selected_palette = palette_options[color_palette]

        fig = None

        if chart_type == "Bar Chart":

            if numeric_columns:

                col1, col2 = st.columns(2)

                with col1:
                    x_column = st.selectbox(
                        "Select X-axis",
                        all_columns,
                        key="bar_x"
                    )

                with col2:
                    y_column = st.selectbox(
                        "Select Y-axis",
                        numeric_columns,
                        key="bar_y"
                    )

                color_options = ["None"] + [
                    col for col in categorical_columns
                    if col not in [x_column, y_column]
                ]

                color_column = st.selectbox(
                    "Group Bars By (Optional)",
                    color_options,
                    key="bar_color"
                )

                x_label = st.text_input(
                    "X-axis Label",
                    value=str(x_column),
                    key="bar_xlabel"
                )

                y_label = st.text_input(
                    "Y-axis Label",
                    value=str(y_column),
                    key="bar_ylabel"
                )

                fig = px.bar(
                    df,
                    x=x_column,
                    y=y_column,
                    color=None if color_column == "None" else color_column,
                    title=chart_title,
                    labels={
                        x_column: x_label,
                        y_column: y_label
                    },
                    color_discrete_sequence=selected_palette
                )

            else:
                st.warning(
                    "Bar Chart requires at least one numeric column."
                )

        elif chart_type == "Line Chart":

            if numeric_columns:

                col1, col2 = st.columns(2)

                with col1:
                    x_column = st.selectbox(
                        "Select X-axis",
                        all_columns,
                        key="line_x"
                    )

                with col2:
                    y_column = st.selectbox(
                        "Select Y-axis",
                        numeric_columns,
                        key="line_y"
                    )

                color_options = ["None"] + [
                    col for col in categorical_columns
                    if col not in [x_column, y_column]
                ]

                color_column = st.selectbox(
                    "Group Lines By (Optional)",
                    color_options,
                    key="line_color"
                )

                x_label = st.text_input(
                    "X-axis Label",
                    value=str(x_column),
                    key="line_xlabel"
                )

                y_label = st.text_input(
                    "Y-axis Label",
                    value=str(y_column),
                    key="line_ylabel"
                )

                fig = px.line(
                    df,
                    x=x_column,
                    y=y_column,
                    color=None if color_column == "None" else color_column,
                    title=chart_title,
                    labels={
                        x_column: x_label,
                        y_column: y_label
                    },
                    color_discrete_sequence=selected_palette,
                    markers=True
                )

            else:
                st.warning(
                    "Line Chart requires at least one numeric column."
                )

        elif chart_type == "Scatter Plot":

            if len(numeric_columns) >= 2:

                col1, col2 = st.columns(2)

                with col1:
                    x_column = st.selectbox(
                        "Select X-axis",
                        numeric_columns,
                        key="scatter_x"
                    )

                y_options = [
                    col for col in numeric_columns
                    if col != x_column
                ]

                with col2:
                    y_column = st.selectbox(
                        "Select Y-axis",
                        y_options,
                        key="scatter_y"
                    )

                color_options = ["None"] + categorical_columns

                color_column = st.selectbox(
                    "Color Points By (Optional)",
                    color_options,
                    key="scatter_color"
                )

                x_label = st.text_input(
                    "X-axis Label",
                    value=str(x_column),
                    key="scatter_xlabel"
                )

                y_label = st.text_input(
                    "Y-axis Label",
                    value=str(y_column),
                    key="scatter_ylabel"
                )

                fig = px.scatter(
                    df,
                    x=x_column,
                    y=y_column,
                    color=None if color_column == "None" else color_column,
                    title=chart_title,
                    labels={
                        x_column: x_label,
                        y_column: y_label
                    },
                    color_discrete_sequence=selected_palette,
                    hover_data=all_columns
                )

            else:
                st.warning(
                    "Scatter Plot requires at least two numeric columns."
                )

        elif chart_type == "Pie Chart":

            pie_column = st.selectbox(
                "Select Column",
                all_columns,
                key="pie_column"
            )

            top_n = st.slider(
                "Number of Categories to Display",
                min_value=3,
                max_value=20,
                value=10,
                key="pie_top_n"
            )

            pie_data = (
                df[pie_column]
                .astype("string")
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .reset_index()
            )

            pie_data.columns = [pie_column, "Count"]

            if len(pie_data) > top_n:

                top_data = pie_data.head(top_n).copy()
                other_count = pie_data.iloc[top_n:]["Count"].sum()

                if other_count > 0:

                    other_row = pd.DataFrame({
                        pie_column: ["Other"],
                        "Count": [other_count]
                    })

                    pie_data = pd.concat(
                        [top_data, other_row],
                        ignore_index=True
                    )

                else:
                    pie_data = top_data

            fig = px.pie(
                pie_data,
                names=pie_column,
                values="Count",
                title=chart_title,
                color_discrete_sequence=selected_palette,
                hole=0.25
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

        elif chart_type == "Area Chart":

            if numeric_columns:

                col1, col2 = st.columns(2)

                with col1:
                    x_column = st.selectbox(
                        "Select X-axis",
                        all_columns,
                        key="area_x"
                    )

                with col2:
                    y_column = st.selectbox(
                        "Select Y-axis",
                        numeric_columns,
                        key="area_y"
                    )

                color_options = ["None"] + [
                    col for col in categorical_columns
                    if col not in [x_column, y_column]
                ]

                color_column = st.selectbox(
                    "Group Area By (Optional)",
                    color_options,
                    key="area_color"
                )

                x_label = st.text_input(
                    "X-axis Label",
                    value=str(x_column),
                    key="area_xlabel"
                )

                y_label = st.text_input(
                    "Y-axis Label",
                    value=str(y_column),
                    key="area_ylabel"
                )

                fig = px.area(
                    df,
                    x=x_column,
                    y=y_column,
                    color=None if color_column == "None" else color_column,
                    title=chart_title,
                    labels={
                        x_column: x_label,
                        y_column: y_label
                    },
                    color_discrete_sequence=selected_palette
                )

            else:
                st.warning(
                    "Area Chart requires at least one numeric column."
                )

        elif chart_type == "Histogram":

            if numeric_columns:

                selected_column = st.selectbox(
                    "Select Numeric Column",
                    numeric_columns,
                    key="histogram_column"
                )

                bins = st.slider(
                    "Number of Bins",
                    min_value=5,
                    max_value=100,
                    value=20,
                    key="histogram_bins"
                )

                fig = px.histogram(
                    df,
                    x=selected_column,
                    nbins=bins,
                    title=chart_title,
                    color_discrete_sequence=selected_palette
                )

                fig.update_layout(
                    xaxis_title=selected_column,
                    yaxis_title="Frequency"
                )

            else:
                st.warning(
                    "Histogram requires at least one numeric column."
                )

        elif chart_type == "Box Plot":

            if numeric_columns:

                selected_column = st.selectbox(
                    "Select Numeric Column",
                    numeric_columns,
                    key="box_column"
                )

                group_options = ["None"] + [
                    col for col in categorical_columns
                    if col != selected_column
                ]

                group_column = st.selectbox(
                    "Group By Category (Optional)",
                    group_options,
                    key="box_group"
                )

                fig = px.box(
                    df,
                    y=selected_column,
                    x=None if group_column == "None" else group_column,
                    color=None if group_column == "None" else group_column,
                    title=chart_title,
                    color_discrete_sequence=selected_palette,
                    points="outliers"
                )

                fig.update_layout(
                    yaxis_title=selected_column
                )

            else:
                st.warning(
                    "Box Plot requires at least one numeric column."
                )

        elif chart_type == "Violin Plot":

            if numeric_columns:

                selected_column = st.selectbox(
                    "Select Numeric Column",
                    numeric_columns,
                    key="violin_column"
                )

                group_options = ["None"] + [
                    col for col in categorical_columns
                    if col != selected_column
                ]

                group_column = st.selectbox(
                    "Group By Category (Optional)",
                    group_options,
                    key="violin_group"
                )

                fig = px.violin(
                    df,
                    y=selected_column,
                    x=None if group_column == "None" else group_column,
                    color=None if group_column == "None" else group_column,
                    box=True,
                    points="outliers",
                    title=chart_title,
                    color_discrete_sequence=selected_palette
                )

                fig.update_layout(
                    yaxis_title=selected_column
                )

            else:
                st.warning(
                    "Violin Plot requires at least one numeric column."
                )

        if fig is not None:

            fig.update_layout(
                title_x=0.5,
                margin=dict(l=20, r=20, t=60, b=30),
                legend_title_text="Category"
            )

            st.divider()
            st.subheader("Chart Preview")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()
            st.subheader("Export Chart")

            if st.button(
                "Prepare PNG Download",
                key="prepare_chart_png"
            ):

                try:

                    png_data = fig.to_image(
                        format="png",
                        width=1200,
                        height=700,
                        scale=2
                    )

                    st.session_state.chart_png = png_data

                    st.success("Chart image prepared successfully!")

                except Exception as e:

                    st.error(
                        "PNG export requires Kaleido. "
                        "Install it using: pip install kaleido"
                    )

                    st.caption(f"Export error: {e}")

            if "chart_png" in st.session_state:

                st.download_button(
                    label="Download Chart as PNG",
                    data=st.session_state.chart_png,
                    file_name="datalens_chart.png",
                    mime="image/png",
                    key="download_chart_png"
                )

            st.divider()
            st.subheader("Chart Gallery")

            if "chart_gallery" not in st.session_state:
                st.session_state.chart_gallery = {}

            gal_col1, gal_col2 = st.columns([2, 3])

            with gal_col1:

                gallery_name = st.text_input(
                    "Name this chart",
                    placeholder="e.g. Sales by region",
                    key="gallery_name"
                )

                if st.button(
                    "Save to Gallery",
                    key="save_to_gallery",
                    use_container_width=True
                ):

                    name = gallery_name.strip()

                    if not name:
                        st.warning("Enter a chart name.")
                    else:
                        try:
                            thumb = fig.to_image(
                                format="png",
                                width=700,
                                height=420,
                                scale=1
                            )
                            st.session_state.chart_gallery[name] = {
                                "type": chart_type,
                                "title": chart_title,
                                "image": thumb,
                            }
                            st.success(f"Saved '{name}' to gallery.")
                            st.rerun()
                        except Exception as chart_err:
                            st.error("Saving to gallery requires Kaleido.")
                            st.caption(f"Error: {chart_err}")

            with gal_col2:

                if st.session_state.chart_gallery:
                    st.caption(
                        f"{len(st.session_state.chart_gallery)} chart(s) saved."
                    )
                else:
                    st.caption("No saved charts yet.")

            if st.session_state.chart_gallery:

                for gname, gitem in list(
                    st.session_state.chart_gallery.items()
                ):

                    with st.expander(f"{gname} ({gitem['type']})"):

                        st.image(
                            gitem["image"],
                            caption=gitem["title"],
                            use_container_width=True
                        )

                        g_c1, g_c2 = st.columns(2)

                        with g_c1:
                            st.download_button(
                                "Download",
                                data=gitem["image"],
                                file_name=f"{gname}.png",
                                mime="image/png",
                                key=f"gallery_dl_{gname}"
                            )

                        with g_c2:
                            if st.button("Remove", key=f"gallery_rm_{gname}"):
                                st.session_state.chart_gallery.pop(
                                    gname, None
                                )
                                st.rerun()

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Statistical Summary 2.0
elif page == "Statistical Summary":

    st.title("Statistical Summary 2.0")
    st.write(
        "Explore detailed statistical properties, distributions "
        "and numerical patterns in your dataset."
    )

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        numeric_df = df.select_dtypes(include=np.number)

        if not numeric_df.empty:

            # 1. Dataset Statistics Overview
            st.divider()
            st.subheader("1. Dataset Statistics Overview")

            total_numeric_columns = len(numeric_df.columns)
            total_numeric_values = int(numeric_df.count().sum())
            total_missing_values = int(numeric_df.isnull().sum().sum())

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Numeric Columns",
                    total_numeric_columns
                )

            with col2:
                st.metric(
                    "Numeric Values",
                    f"{total_numeric_values:,}"
                )

            with col3:
                st.metric(
                    "Missing Numeric Values",
                    f"{total_missing_values:,}"
                )

            with col4:
                st.metric(
                    "Dataset Rows",
                    f"{len(df):,}"
                )

            # 2. Complete Descriptive Statistics
            st.divider()
            st.subheader("2. Descriptive Statistics")

            summary = numeric_df.describe().T

            summary["Median"] = numeric_df.median()

            # Handle datasets where every numeric value is missing.
            mode_values = numeric_df.mode(dropna=True)

            if not mode_values.empty:
                summary["Mode"] = mode_values.iloc[0]
            else:
                summary["Mode"] = np.nan

            summary["Variance"] = numeric_df.var()
            summary["Range"] = numeric_df.max() - numeric_df.min()
            summary["IQR"] = (
                numeric_df.quantile(0.75)
                - numeric_df.quantile(0.25)
            )
            summary["Skewness"] = numeric_df.skew()
            summary["Kurtosis"] = numeric_df.kurt()

            summary = summary.rename(columns={
                "count": "Count",
                "mean": "Mean",
                "std": "Standard Deviation",
                "min": "Minimum",
                "25%": "25th Percentile",
                "50%": "50th Percentile",
                "75%": "75th Percentile",
                "max": "Maximum"
            })

            summary = summary.round(3)

            st.dataframe(
                summary,
                use_container_width=True
            )

            st.caption(
                "Skewness measures distribution asymmetry. "
                "Kurtosis describes distribution tail characteristics."
            )

            # 3. Individual Column Analysis
            st.divider()
            st.subheader("3. Detailed Column Analysis")

            selected_column = st.selectbox(
                "Choose Numeric Column",
                numeric_df.columns.tolist(),
                key="statistics_selected_column"
            )

            selected_data = numeric_df[selected_column].dropna()

            if not selected_data.empty:

                mean_value = selected_data.mean()
                median_value = selected_data.median()
                mode_values = selected_data.mode()

                mode_value = (
                    mode_values.iloc[0]
                    if not mode_values.empty else np.nan
                )

                minimum_value = selected_data.min()
                maximum_value = selected_data.max()
                std_value = selected_data.std()
                variance_value = selected_data.var()

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Mean",
                        f"{mean_value:,.3f}"
                    )

                with col2:
                    st.metric(
                        "Median",
                        f"{median_value:,.3f}"
                    )

                with col3:
                    st.metric(
                        "Mode",
                        f"{mode_value:,.3f}"
                        if pd.notna(mode_value) else "N/A"
                    )

                col4, col5, col6 = st.columns(3)

                with col4:
                    st.metric(
                        "Minimum",
                        f"{minimum_value:,.3f}"
                    )

                with col5:
                    st.metric(
                        "Maximum",
                        f"{maximum_value:,.3f}"
                    )

                with col6:
                    st.metric(
                        "Standard Deviation",
                        f"{std_value:,.3f}"
                        if pd.notna(std_value) else "N/A"
                    )

                col7, col8, col9 = st.columns(3)

                with col7:
                    st.metric(
                        "Variance",
                        f"{variance_value:,.3f}"
                        if pd.notna(variance_value) else "N/A"
                    )

                with col8:
                    st.metric(
                        "Range",
                        f"{maximum_value - minimum_value:,.3f}"
                    )

                with col9:
                    st.metric(
                        "Total Valid Values",
                        f"{len(selected_data):,}"
                    )

                # 4. Percentile Analysis
                st.divider()
                st.subheader("4. Percentile Analysis")

                available_percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]

                chosen_percentiles = st.multiselect(
                    "Select Percentiles",
                    available_percentiles,
                    default=[10, 25, 50, 75, 90],
                    key="stats_percentiles"
                )

                if chosen_percentiles:

                    chosen_sorted = sorted(chosen_percentiles)
                    q_values = [p / 100 for p in chosen_sorted]

                    percentile_values = selected_data.quantile(q_values)

                    percentile_df = pd.DataFrame({
                        "Percentile": [
                            f"{p}th Percentile" for p in chosen_sorted
                        ],
                        "Value": percentile_values.values
                    })

                    st.dataframe(
                        percentile_df.round(3),
                        use_container_width=True
                    )

                else:

                    st.info("Select at least one percentile to display.")

                q1 = selected_data.quantile(0.25)
                q3 = selected_data.quantile(0.75)
                iqr = q3 - q1

                st.info(
                    f"Interquartile Range (IQR): {iqr:,.3f}. "
                    "IQR represents the spread of the middle 50% "
                    "of the data."
                )

                # 5. Distribution Analysis
                st.divider()
                st.subheader("5. Distribution Analysis")

                distribution_col1, distribution_col2 = st.columns(2)

                with distribution_col1:

                    skewness = selected_data.skew()

                    st.metric(
                        "Skewness",
                        f"{skewness:,.3f}"
                        if pd.notna(skewness) else "N/A"
                    )

                    if pd.isna(skewness):
                        st.caption("Not enough data to calculate skewness.")

                    elif skewness > 0.5:
                        st.caption("The distribution is positively skewed.")

                    elif skewness < -0.5:
                        st.caption("The distribution is negatively skewed.")

                    else:
                        st.caption("The distribution is approximately symmetric.")

                with distribution_col2:

                    kurtosis = selected_data.kurtosis()

                    st.metric(
                        "Kurtosis",
                        f"{kurtosis:,.3f}"
                        if pd.notna(kurtosis) else "N/A"
                    )

                    st.caption(
                        "Kurtosis is calculated using pandas excess kurtosis."
                    )

                # 6. Data Distribution Visualizations
                st.divider()
                st.subheader("6. Data Distribution Visualizations")

                chart_col1, chart_col2 = st.columns(2)

                # Use a DataFrame column as Plotly input.
                distribution_data = pd.DataFrame({
                    selected_column: selected_data
                })

                with chart_col1:

                    histogram_fig = px.histogram(
                        distribution_data,
                        x=selected_column,
                        nbins=30,
                        title=f"Distribution of {selected_column}",
                        labels={
                            selected_column: selected_column,
                            "count": "Frequency"
                        },
                        color_discrete_sequence=["#6366f1"]
                    )

                    histogram_fig.update_layout(
                        title_x=0.5,
                        showlegend=False
                    )

                    st.plotly_chart(
                        histogram_fig,
                        use_container_width=True
                    )

                with chart_col2:

                    box_fig = px.box(
                        distribution_data,
                        y=selected_column,
                        title=f"Box Plot of {selected_column}",
                        color_discrete_sequence=["#14b8a6"],
                        points="outliers"
                    )

                    box_fig.update_layout(
                        title_x=0.5,
                        showlegend=False,
                        yaxis_title=selected_column
                    )

                    st.plotly_chart(
                        box_fig,
                        use_container_width=True
                    )

            else:

                st.warning(
                    "The selected column does not contain valid numeric values."
                )

            # 7. Column-wise Comparison
            st.divider()
            st.subheader("7. Column-wise Statistical Comparison")

            comparison_metric = st.selectbox(
                "Choose Metric for Comparison",
                [
                    "Mean",
                    "Median",
                    "Standard Deviation",
                    "Variance",
                    "Minimum",
                    "Maximum",
                    "Range",
                    "Skewness",
                    "Kurtosis"
                ],
                key="statistics_comparison_metric"
            )

            comparison_functions = {
                "Mean": numeric_df.mean(),
                "Median": numeric_df.median(),
                "Standard Deviation": numeric_df.std(),
                "Variance": numeric_df.var(),
                "Minimum": numeric_df.min(),
                "Maximum": numeric_df.max(),
                "Range": numeric_df.max() - numeric_df.min(),
                "Skewness": numeric_df.skew(),
                "Kurtosis": numeric_df.kurt()
            }

            comparison_data = comparison_functions[
                comparison_metric
            ].dropna().reset_index()

            comparison_data.columns = [
                "Column",
                "Value"
            ]

            if not comparison_data.empty:

                comparison_fig = px.bar(
                    comparison_data,
                    x="Column",
                    y="Value",
                    title=f"{comparison_metric} Comparison",
                    color="Column",
                    text_auto=".2f"
                )

                comparison_fig.update_layout(
                    title_x=0.5,
                    showlegend=False
                )

                st.plotly_chart(
                    comparison_fig,
                    use_container_width=True
                )

                st.dataframe(
                    comparison_data.round(3),
                    use_container_width=True
                )

            else:

                st.info(
                    "No valid values available for this comparison."
                )

            # 8. Automatic Statistical Insights
            st.divider()
            st.subheader("8. Automatic Statistical Insights")

            insights = []

            for column in numeric_df.columns:

                series = numeric_df[column].dropna()

                if series.empty:
                    continue

                mean_v = series.mean()
                median_v = series.median()
                skew_v = series.skew() if series.nunique() > 1 else 0.0
                kurt_v = series.kurtosis() if series.nunique() > 1 else 0.0
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                lo = q1 - 1.5 * iqr
                hi = q3 + 1.5 * iqr
                outliers = int(((series < lo) | (series > hi)).sum())

                parts = []

                if pd.notna(skew_v):

                    if skew_v > 1:
                        parts.append(f"strongly right-skewed ({skew_v:+.2f})")
                    elif skew_v > 0.5:
                        parts.append(f"right-skewed ({skew_v:+.2f})")
                    elif skew_v < -1:
                        parts.append(f"strongly left-skewed ({skew_v:+.2f})")
                    elif skew_v < -0.5:
                        parts.append(f"left-skewed ({skew_v:+.2f})")
                    else:
                        parts.append(f"roughly symmetric ({skew_v:+.2f})")

                if pd.notna(mean_v) and pd.notna(median_v):

                    ref = max(abs(mean_v), abs(median_v), 1e-9)
                    diff = mean_v - median_v

                    if abs(diff) > 0.1 * ref:
                        direction = "above" if diff > 0 else "below"
                        parts.append(
                            f"mean {direction} median "
                            f"(mean {mean_v:.2f} vs median {median_v:.2f})"
                        )

                if outliers > 0:
                    pct = outliers / len(series) * 100
                    parts.append(f"{outliers} IQR outlier(s) ({pct:.1f}%)")

                if pd.notna(kurt_v) and kurt_v > 3:
                    parts.append(f"heavy-tailed (kurtosis {kurt_v:.2f})")

                if not parts:
                    parts.append("well-behaved, no notable anomalies")

                insights.append({
                    "Column": column,
                    "Mean": round(mean_v, 3) if pd.notna(mean_v) else None,
                    "Median": round(median_v, 3) if pd.notna(median_v) else None,
                    "Skewness": round(skew_v, 3) if pd.notna(skew_v) else None,
                    "Outliers (IQR)": outliers,
                    "Insight": "; ".join(parts),
                })

            insights_df = pd.DataFrame(insights)

            st.dataframe(insights_df, use_container_width=True)

            st.caption(
                "Heuristic insights: skew direction, mean-vs-median shift, "
                "IQR outlier count and tail weight."
            )

            # 9. Download Statistical Report
            st.divider()
            st.subheader("9. Download Statistical Report")

            summary_csv = summary.to_csv().encode("utf-8")

            st.download_button(
                label="Download Statistical Summary CSV",
                data=summary_csv,
                file_name="datalens_statistical_summary.csv",
                mime="text/csv",
                key="download_statistical_summary"
            )

        else:

            st.warning(
                "No numeric columns found in this dataset. "
                "Statistical Summary requires numeric data."
            )

    else:

        st.info("Upload a dataset from the Dashboard first.")


# Correlation Analysis 2.0
elif page == "Correlation Analysis":

    st.title("Correlation Analysis 2.0")
    st.write(
        "Discover relationships, patterns and dependencies "
        "between numerical columns."
    )

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        numeric_df = df.select_dtypes(include=np.number)

        if len(numeric_df.columns) >= 2:

            st.divider()
            st.subheader("1. Correlation Configuration")

            col1, col2 = st.columns(2)

            with col1:

                method = st.selectbox(
                    "Choose Correlation Method",
                    ["pearson", "spearman", "kendall"],
                    key="correlation_method"
                )

            with col2:

                threshold = st.slider(
                    "Minimum Correlation Strength",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.5,
                    step=0.05,
                    key="correlation_threshold"
                )

            correlation_matrix = numeric_df.corr(
                method=method
            )

            st.caption(
                f"Using {method.title()} correlation "
                f"across {len(numeric_df.columns)} numeric columns."
            )

            st.divider()

            # 2. Correlation Overview
            st.subheader("2. Correlation Overview")

            correlation_values = []

            columns = correlation_matrix.columns.tolist()

            for i in range(len(columns)):

                for j in range(i + 1, len(columns)):

                    value = correlation_matrix.iloc[i, j]

                    if pd.notna(value):

                        correlation_values.append({
                            "Column 1": columns[i],
                            "Column 2": columns[j],
                            "Correlation": value,
                            "Absolute Correlation": abs(value)
                        })

            correlation_pairs = pd.DataFrame(
                correlation_values
            )

            if not correlation_pairs.empty:

                strongest_positive = correlation_pairs[
                    correlation_pairs["Correlation"] > 0
                ]

                strongest_negative = correlation_pairs[
                    correlation_pairs["Correlation"] < 0
                ]

                overview_col1, overview_col2, overview_col3 = (
                    st.columns(3)
                )

                with overview_col1:

                    st.metric(
                        "Numeric Columns",
                        len(numeric_df.columns)
                    )

                with overview_col2:

                    st.metric(
                        "Column Relationships",
                        len(correlation_pairs)
                    )

                with overview_col3:

                    strong_relationships = correlation_pairs[
                        correlation_pairs["Absolute Correlation"]
                        >= threshold
                    ]

                    st.metric(
                        "Strong Relationships",
                        len(strong_relationships)
                    )

                st.divider()

                # 3. Correlation Matrix
                st.subheader("3. Correlation Matrix")

                st.dataframe(
                    correlation_matrix.style.format("{:.3f}").apply(
                        diverging_heatmap_css,
                        axis=None,
                        vmin=-1,
                        vmax=1
                    ),
                    use_container_width=True
                )

                st.caption(
                    "Values range from -1 to +1. "
                    "Values near +1 indicate positive correlation, "
                    "while values near -1 indicate negative correlation."
                )

                st.divider()

                # 4. Correlation Heatmap
                st.subheader("4. Correlation Heatmap")

                heatmap_fig = px.imshow(
                    correlation_matrix,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    aspect="auto",
                    title=f"{method.title()} Correlation Heatmap"
                )

                heatmap_fig.update_layout(
                    title_x=0.5,
                    height=600,
                    coloraxis_colorbar_title="Correlation"
                )

                st.plotly_chart(
                    heatmap_fig,
                    use_container_width=True
                )

                st.divider()

                # 5. Strongest Correlation Relationships
                st.subheader("5. Strongest Correlation Relationships")

                positive_pairs = correlation_pairs[
                    correlation_pairs["Correlation"] > 0
                ].sort_values(
                    "Correlation",
                    ascending=False
                )

                negative_pairs = correlation_pairs[
                    correlation_pairs["Correlation"] < 0
                ].sort_values(
                    "Correlation",
                    ascending=True
                )

                positive_col, negative_col = st.columns(2)

                with positive_col:

                    st.markdown("**Strongest Positive Relationships**")

                    if not positive_pairs.empty:

                        st.dataframe(
                            positive_pairs.head(5)[
                                ["Column 1", "Column 2", "Correlation"]
                            ].round(3),
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "No positive relationships found."
                        )

                with negative_col:

                    st.markdown("**Strongest Negative Relationships**")

                    if not negative_pairs.empty:

                        st.dataframe(
                            negative_pairs.head(5)[
                                ["Column 1", "Column 2", "Correlation"]
                            ].round(3),
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "No negative relationships found."
                        )

                st.divider()

                # 6. Correlation Strength Classification
                st.subheader("6. Correlation Strength Analysis")

                def classify_correlation(value):

                    absolute_value = abs(value)

                    if absolute_value >= 0.8:
                        return "Very Strong"

                    elif absolute_value >= 0.6:
                        return "Strong"

                    elif absolute_value >= 0.4:
                        return "Moderate"

                    elif absolute_value >= 0.2:
                        return "Weak"

                    else:
                        return "Very Weak"

                classified_pairs = correlation_pairs.copy()

                classified_pairs["Strength"] = (
                    classified_pairs["Correlation"]
                    .apply(classify_correlation)
                )

                classified_pairs["Direction"] = (
                    classified_pairs["Correlation"]
                    .apply(
                        lambda value:
                        "Positive" if value > 0 else
                        "Negative" if value < 0 else
                        "No Direction"
                    )
                )

                classified_pairs["Correlation"] = (
                    classified_pairs["Correlation"].round(3)
                )

                st.dataframe(
                    classified_pairs.sort_values(
                        "Absolute Correlation",
                        ascending=False
                    ).drop(
                        columns=["Absolute Correlation"]
                    ),
                    use_container_width=True
                )

                st.divider()

                # 7. Individual Column Pair Analysis
                st.subheader("7. Individual Column Pair Analysis")

                pair_col1, pair_col2 = st.columns(2)

                with pair_col1:

                    first_column = st.selectbox(
                        "Select First Column",
                        numeric_df.columns.tolist(),
                        key="correlation_first_column"
                    )

                with pair_col2:

                    second_column = st.selectbox(
                        "Select Second Column",
                        [
                            column
                            for column in numeric_df.columns
                            if column != first_column
                        ],
                        key="correlation_second_column"
                    )

                pair_data = df[
                    [first_column, second_column]
                ].dropna()

                if len(pair_data) >= 2:

                    pair_correlation = pair_data[
                        first_column
                    ].corr(
                        pair_data[second_column],
                        method=method
                    )

                    pair_col1, pair_col2, pair_col3 = st.columns(3)

                    with pair_col1:

                        st.metric(
                            "Correlation Coefficient",
                            f"{pair_correlation:.4f}"
                            if pd.notna(pair_correlation)
                            else "N/A"
                        )

                    with pair_col2:

                        st.metric(
                            "Valid Data Points",
                            f"{len(pair_data):,}"
                        )

                    with pair_col3:

                        st.metric(
                            "Relationship Strength",
                            classify_correlation(pair_correlation)
                            if pd.notna(pair_correlation)
                            else "N/A"
                        )

                    scatter_fig = px.scatter(
                        pair_data,
                        x=first_column,
                        y=second_column,
                        title=(
                            f"{first_column} vs {second_column}"
                        ),
                        opacity=0.75
                    )

                    # Add a linear trendline without requiring statsmodels.
                    if (
                        pair_data[first_column].nunique() > 1
                        and pair_data[second_column].nunique() > 1
                    ):

                        x_values = pair_data[first_column].to_numpy(
                            dtype=float
                        )

                        y_values = pair_data[second_column].to_numpy(
                            dtype=float
                        )

                        slope, intercept = np.polyfit(
                            x_values,
                            y_values,
                            1
                        )

                        trend_x = np.linspace(
                            x_values.min(),
                            x_values.max(),
                            100
                        )

                        trend_y = slope * trend_x + intercept

                        scatter_fig.add_scatter(
                            x=trend_x,
                            y=trend_y,
                            mode="lines",
                            name="Trendline"
                        )

                    scatter_fig.update_layout(
                        title_x=0.5
                    )

                    st.plotly_chart(
                        scatter_fig,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "At least two valid paired observations "
                        "are required for this analysis."
                    )

                st.divider()

                # 8. Filter Strong Relationships
                st.subheader("8. Filter Strong Relationships")

                filtered_pairs = correlation_pairs[
                    correlation_pairs["Absolute Correlation"]
                    >= threshold
                ].sort_values(
                    "Absolute Correlation",
                    ascending=False
                )

                if not filtered_pairs.empty:

                    st.success(
                        f"{len(filtered_pairs)} relationships found "
                        f"with absolute correlation >= {threshold:.2f}."
                    )

                    st.dataframe(
                        filtered_pairs[
                            ["Column 1", "Column 2", "Correlation"]
                        ].round(3),
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No relationships match the selected threshold."
                    )

                st.divider()

                # 9. Correlation Interpretation
                st.subheader("9. Correlation Interpretation")

                def interpret_strength(abs_val):
                    if abs_val >= 0.8:
                        return "very strong"
                    if abs_val >= 0.6:
                        return "strong"
                    if abs_val >= 0.4:
                        return "moderate"
                    if abs_val >= 0.2:
                        return "weak"
                    return "very weak"

                interp_rows = []

                top_pairs = correlation_pairs.sort_values(
                    "Absolute Correlation", ascending=False
                ).head(8)

                for _, row in top_pairs.iterrows():

                    c1 = row["Column 1"]
                    c2 = row["Column 2"]
                    val = row["Correlation"]

                    direction = (
                        "positive" if val > 0
                        else "negative" if val < 0
                        else "no"
                    )
                    strength = interpret_strength(abs(val))

                    if val > 0:
                        move = f"as {c1} increases, {c2} tends to increase"
                    elif val < 0:
                        move = f"as {c1} increases, {c2} tends to decrease"
                    else:
                        move = f"{c1} and {c2} show no linear relationship"

                    flag = ""
                    if abs(val) >= 0.8:
                        flag = (
                            " - beware multicollinearity if both "
                            "are model predictors"
                        )

                    interp_rows.append({
                        "Column 1": c1,
                        "Column 2": c2,
                        "Correlation": round(val, 3),
                        "Interpretation": f"{strength} {direction}; {move}{flag}.",
                    })

                st.dataframe(
                    pd.DataFrame(interp_rows),
                    use_container_width=True
                )

                st.caption(
                    "Interpretations describe linear association only and "
                    "do not imply causation."
                )
                st.divider()

                # 10. Download Correlation Report
                st.subheader("10. Download Correlation Report")

                report_df = classified_pairs.drop(
                    columns=["Absolute Correlation"]
                )

                correlation_csv = report_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Correlation Report",
                    data=correlation_csv,
                    file_name="datalens_correlation_report.csv",
                    mime="text/csv",
                    key="download_correlation_report"
                )

            else:

                st.warning(
                    "Unable to calculate correlations. "
                    "Check whether your numeric columns contain "
                    "enough valid data."
                )

        else:

            st.warning(
                "Correlation Analysis requires at least "
                "two numeric columns."
            )

    else:

        st.info(
            "Upload a dataset from the Dashboard first."
        )


# Outlier Detection 2.0
elif page == "Outlier Detection":

    st.title("Outlier Detection")
    st.write("Identify unusual values in your numerical dataset.")

    # Initialize the dataset locally before using it.
    if st.session_state.df is not None:

        df = st.session_state.df.copy()
        numeric_df = df.select_dtypes(include=np.number)

        if numeric_df.empty:
            st.warning("No numerical columns available for outlier detection.")

        else:
            st.subheader("Detection Settings")

            col1, col2 = st.columns(2)

            with col1:
                method = st.selectbox(
                    "Detection Method",
                    ["IQR", "Z-Score"],
                    key="outlier_method"
                )

            with col2:
                selected_column = st.selectbox(
                    "Select Column",
                    numeric_df.columns,
                    key="outlier_selected_column"
                )

            if method == "IQR":
                multiplier = st.slider(
                    "IQR Multiplier",
                    min_value=1.0,
                    max_value=3.0,
                    value=1.5,
                    step=0.1,
                    key="outlier_iqr_multiplier"
                )

            else:
                threshold = st.slider(
                    "Z-Score Threshold",
                    min_value=1.0,
                    max_value=5.0,
                    value=3.0,
                    step=0.1,
                    key="outlier_zscore_threshold"
                )

            def detect_outliers(series):

                clean_series = series.dropna()

                if clean_series.empty:
                    return pd.Series(False, index=series.index)

                if method == "IQR":

                    Q1 = clean_series.quantile(0.25)
                    Q3 = clean_series.quantile(0.75)

                    IQR = Q3 - Q1

                    lower_limit = Q1 - multiplier * IQR
                    upper_limit = Q3 + multiplier * IQR

                    return (
                        (series < lower_limit) |
                        (series > upper_limit)
                    ).fillna(False)

                else:

                    mean = clean_series.mean()
                    std = clean_series.std()

                    if pd.isna(std) or std == 0:
                        return pd.Series(False, index=series.index)

                    z_scores = (series - mean) / std

                    return (
                        z_scores.abs() > threshold
                    ).fillna(False)

            # Detect outliers in selected column
            selected_outliers = detect_outliers(
                numeric_df[selected_column]
            )

            outlier_count = int(selected_outliers.sum())
            total_values = int(numeric_df[selected_column].notna().sum())

            outlier_percentage = (
                (outlier_count / total_values) * 100
                if total_values > 0 else 0
            )

            st.divider()

            st.subheader("Selected Column Analysis")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Values", total_values)
            col2.metric("Outliers Found", outlier_count)
            col3.metric("Outlier Percentage", f"{outlier_percentage:.2f}%")

            # Calculate limits for selected column
            clean_values = numeric_df[selected_column].dropna()

            if method == "IQR" and not clean_values.empty:

                Q1 = clean_values.quantile(0.25)
                Q3 = clean_values.quantile(0.75)
                IQR = Q3 - Q1

                lower_limit = Q1 - multiplier * IQR
                upper_limit = Q3 + multiplier * IQR

                st.write(f"Lower Limit: **{lower_limit:.3f}**")
                st.write(f"Upper Limit: **{upper_limit:.3f}**")

            elif method == "Z-Score" and not clean_values.empty:

                mean = clean_values.mean()
                std = clean_values.std()

                st.write(f"Mean: **{mean:.3f}**")
                st.write(f"Standard Deviation: **{std:.3f}**")

            # Visualize the selected column distribution with outlier bounds
            st.divider()
            st.subheader("Selected Column Distribution")

            if not clean_values.empty:

                box_fig = px.box(
                    pd.DataFrame({selected_column: clean_values}),
                    y=selected_column,
                    title=f"Box Plot of {selected_column}",
                    color_discrete_sequence=["#0ea5e9"],
                    points="outliers",
                )

                if method == "IQR":
                    box_fig.add_hline(
                        y=lower_limit,
                        line_dash="dash",
                        line_color="red",
                        annotation_text=f"lower {lower_limit:.2f}"
                    )
                    box_fig.add_hline(
                        y=upper_limit,
                        line_dash="dash",
                        line_color="red",
                        annotation_text=f"upper {upper_limit:.2f}"
                    )
                else:
                    box_fig.add_hline(
                        y=mean - 3 * std,
                        line_dash="dash",
                        line_color="red",
                        annotation_text="mean - 3sigma"
                    )
                    box_fig.add_hline(
                        y=mean + 3 * std,
                        line_dash="dash",
                        line_color="red",
                        annotation_text="mean + 3sigma"
                    )

                box_fig.update_layout(
                    title_x=0.5,
                    showlegend=False,
                    height=380
                )

                st.plotly_chart(box_fig, use_container_width=True)

            else:

                st.info("No valid values to plot for this column.")

            # Outlier records
            st.divider()

            st.subheader("Detected Outlier Records")

            outlier_records = df.loc[selected_outliers].copy()

            if outlier_records.empty:
                st.success("No outliers detected in this column.")

            else:
                st.dataframe(
                    outlier_records,
                    use_container_width=True
                )

                csv = outlier_records.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Outlier Records",
                    data=csv,
                    file_name="outlier_records.csv",
                    mime="text/csv"
                )

            # Column-wise analysis
            st.divider()

            st.subheader("All Numerical Columns Analysis")

            column_results = []

            for column in numeric_df.columns:

                column_mask = detect_outliers(numeric_df[column])

                total = int(numeric_df[column].notna().sum())
                count = int(column_mask.sum())

                percentage = (
                    (count / total) * 100
                    if total > 0 else 0
                )

                column_results.append({
                    "Column": column,
                    "Total Values": total,
                    "Outliers": count,
                    "Outlier Percentage": round(percentage, 2)
                })

            outlier_summary = pd.DataFrame(column_results)

            st.dataframe(
                outlier_summary,
                use_container_width=True,
                hide_index=True
            )

            # Outlier distribution chart
            st.divider()

            st.subheader("Outlier Distribution")

            fig = px.bar(
                outlier_summary,
                x="Column",
                y="Outliers",
                color="Outliers",
                title="Outliers Across Numerical Columns",
                text="Outliers"
            )

            fig.update_layout(
                xaxis_title="Numerical Columns",
                yaxis_title="Number of Outliers"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Download report
            st.divider()

            st.subheader("Download Analysis Report")

            report_csv = outlier_summary.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Outlier Analysis Report",
                data=report_csv,
                file_name="outlier_analysis_report.csv",
                mime="text/csv"
            )

    else:

        st.info("Upload a dataset from the Dashboard first.")


# Report Generation
elif page == "Report Generation":

    st.title("Report Generation")
    st.write("Export your dataset and analysis reports.")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()
        numeric_df = df.select_dtypes(include=np.number)

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", len(df))

        with col2:
            st.metric("Total Columns", len(df.columns))

        with col3:
            st.metric("Missing Values", int(df.isnull().sum().sum()))

        st.divider()
        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(column_info, use_container_width=True)

        st.divider()
        st.subheader("Statistical Summary")

        if not numeric_df.empty:

            statistics = numeric_df.describe().T.round(2)

            st.dataframe(
                statistics,
                use_container_width=True
            )

        else:

            statistics = pd.DataFrame()

            st.info(
                "No numeric columns available for statistical analysis."
            )

        st.divider()
        st.subheader("1. Export CSV")

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="datalens_dataset.csv",
            mime="text/csv"
        )

        st.divider()
        st.subheader("2. Export Excel")

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            df.to_excel(
                writer,
                sheet_name="Dataset",
                index=False
            )

            column_info.to_excel(
                writer,
                sheet_name="Column Information",
                index=False
            )

            if not statistics.empty:

                statistics.to_excel(
                    writer,
                    sheet_name="Statistics"
                )

            missing_info = pd.DataFrame({
                "Column": df.columns,
                "Missing Values": df.isnull().sum().values
            })

            missing_info.to_excel(
                writer,
                sheet_name="Missing Values",
                index=False
            )

        excel_buffer.seek(0)

        st.download_button(
            label="Download Excel Report",
            data=excel_buffer.getvalue(),
            file_name="datalens_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        st.divider()
        st.subheader("3. Export PDF Report")

        st.markdown("**Report Options**")

        opt_col1, opt_col2, opt_col3 = st.columns(3)

        with opt_col1:
            include_overview = st.checkbox(
                "Dataset Overview", value=True, key="pdf_opt_overview"
            )
            include_columns = st.checkbox(
                "Column Information", value=True, key="pdf_opt_columns"
            )

        with opt_col2:
            include_statistics = st.checkbox(
                "Statistical Summary", value=True, key="pdf_opt_statistics"
            )
            include_missing = st.checkbox(
                "Missing Values", value=True, key="pdf_opt_missing"
            )

        with opt_col3:
            include_chart = st.checkbox(
                "Include Distribution Chart", value=False, key="pdf_opt_chart"
            )

        if st.button("Generate PDF Report", key="generate_pdf_report"):

            try:

                pdf_buffer = io.BytesIO()

                document = SimpleDocTemplate(
                    pdf_buffer,
                    pagesize=landscape(A4),
                    rightMargin=30,
                    leftMargin=30,
                    topMargin=30,
                    bottomMargin=30
                )

                styles = getSampleStyleSheet()
                story = []

                story.append(
                    Paragraph(
                        "DataLens - Dataset Analysis Report",
                        styles["Title"]
                    )
                )

                story.append(Spacer(1, 15))

                if include_overview:

                    story.append(
                        Paragraph("Dataset Overview", styles["Heading2"])
                    )

                    overview_data = [
                        ["Metric", "Value"],
                        ["Total Rows", str(len(df))],
                        ["Total Columns", str(len(df.columns))],
                        ["Missing Values", str(int(df.isnull().sum().sum()))],
                        ["Duplicate Rows", str(int(df.duplicated().sum()))]
                    ]

                    story.append(create_pdf_table(overview_data))
                    story.append(Spacer(1, 18))

                if include_columns:

                    story.append(
                        Paragraph("Column Information", styles["Heading2"])
                    )

                    column_data = [
                        ["Column Name", "Data Type", "Missing Values"]
                    ]

                    for _, row in column_info.iterrows():

                        column_data.append([
                            str(row["Column Name"])[:40],
                            str(row["Data Type"]),
                            str(row["Missing Values"])
                        ])

                    story.append(create_pdf_table(column_data))
                    story.append(Spacer(1, 18))

                if include_statistics and not statistics.empty:

                    story.append(
                        Paragraph("Statistical Summary", styles["Heading2"])
                    )

                    stats_data = [
                        ["Column"] +
                        [str(column) for column in statistics.columns]
                    ]

                    for index, row in statistics.iterrows():

                        stats_data.append(
                            [str(index)] +
                            [str(value) for value in row.tolist()]
                        )

                    story.append(create_pdf_table(stats_data))
                    story.append(Spacer(1, 18))

                if include_missing:

                    story.append(
                        Paragraph("Missing Values by Column", styles["Heading2"])
                    )

                    miss_data = [["Column", "Missing", "Missing %"]]

                    for column in df.columns:
                        count = int(df[column].isnull().sum())
                        pct = count / max(len(df), 1) * 100
                        miss_data.append([
                            str(column)[:40],
                            str(count),
                            f"{pct:.1f}%"
                        ])

                    story.append(create_pdf_table(miss_data))
                    story.append(Spacer(1, 18))

                if include_chart and not numeric_df.empty:

                    chart_col = numeric_df.columns[0]

                    chart_fig = px.histogram(
                        df,
                        x=chart_col,
                        nbins=25,
                        title=f"Distribution of {chart_col}",
                        color_discrete_sequence=["#6366f1"]
                    )

                    chart_fig.update_layout(
                        title_x=0.5,
                        height=420,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )

                    try:

                        png_bytes = chart_fig.to_image(
                            format="png", width=900, height=420, scale=1
                        )

                        chart_image = Image(
                            io.BytesIO(png_bytes),
                            width=7 * inch,
                            height=3.27 * inch
                        )

                        story.append(
                            Paragraph(
                                "Distribution Chart", styles["Heading2"]
                            )
                        )
                        story.append(chart_image)
                        story.append(Spacer(1, 18))

                    except Exception:

                        story.append(
                            Paragraph(
                                "Distribution chart could not be rendered "
                                "(Kaleido required).",
                                styles["Italic"]
                            )
                        )
                        story.append(Spacer(1, 18))

                story.append(
                    Paragraph(
                        "Generated using DataLens - CSV Data Analysis Platform",
                        styles["Italic"]
                    )
                )

                document.build(story)

                pdf_buffer.seek(0)

                st.session_state.pdf_report = pdf_buffer.getvalue()

                st.success("PDF report generated successfully!")

            except Exception as e:

                st.error(
                    f"Unable to generate PDF report: {e}"
                )

        if "pdf_report" in st.session_state:

            st.download_button(
                label="Download PDF Report",
                data=st.session_state.pdf_report,
                file_name="datalens_report.pdf",
                mime="application/pdf",
                key="download_pdf_report"
            )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Data Profiling
elif page == "Data Profiling":

    st.title("Data Profiling")
    st.write(
        "An automated, ydata-style profile of every column - types, "
        "missingness, uniqueness, distributions and quality warnings."
    )

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        def infer_type(series):
            if pd.api.types.is_bool_dtype(series):
                return "Boolean"
            if pd.api.types.is_datetime64_any_dtype(series):
                return "Datetime"
            if pd.api.types.is_numeric_dtype(series):
                return "Numeric"
            n_unique = series.nunique(dropna=True)
            n_rows = len(series)
            if n_rows > 0 and n_unique / n_rows > 0.5:
                return "Text"
            return "Categorical"

        # 1. Dataset overview
        st.divider()
        st.subheader("1. Dataset Overview")

        n_rows, n_cols = df.shape
        mem_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
        dup_rows = int(df.duplicated().sum())
        total_cells = int(df.size)
        missing_cells = int(df.isnull().sum().sum())
        missing_pct = (
            missing_cells / total_cells * 100 if total_cells else 0
        )
        completeness = 100 - missing_pct

        type_counts = (
            df.apply(infer_type, axis=0).value_counts().to_dict()
        )

        ov1, ov2, ov3, ov4 = st.columns(4)
        ov1.metric("Rows", f"{n_rows:,}")
        ov2.metric("Columns", n_cols)
        ov3.metric("Memory", f"{mem_mb:.2f} MB")
        ov4.metric("Duplicate Rows", f"{dup_rows:,}")

        ov5, ov6, ov7, ov8 = st.columns(4)
        ov5.metric("Total Cells", f"{total_cells:,}")
        ov6.metric("Missing Cells", f"{missing_cells:,}")
        ov7.metric("Missing %", f"{missing_pct:.2f}%")
        ov8.metric("Completeness", f"{completeness:.2f}%")

        type_summary = ", ".join(
            f"{t}: {c}"
            for t, c in sorted(type_counts.items(), key=lambda x: -x[1])
        )
        st.caption(f"Column types - {type_summary}.")

        # 2. Column type distribution
        st.divider()
        st.subheader("2. Column Type Distribution")

        if type_counts:
            type_df = pd.DataFrame({
                "Type": list(type_counts.keys()),
                "Count": list(type_counts.values()),
            })
            type_fig = px.bar(
                type_df,
                x="Type",
                y="Count",
                color="Type",
                title="Columns by Inferred Type",
                text="Count",
            )
            type_fig.update_layout(
                title_x=0.5, showlegend=False, height=360
            )
            st.plotly_chart(type_fig, use_container_width=True)

        # 3. Per-column profile
        st.divider()
        st.subheader("3. Per-Column Profile")

        profile_rows = []

        for column in df.columns:

            series = df[column]
            col_type = infer_type(series)
            count = int(series.count())
            missing = int(series.isnull().sum())
            missing_pct_c = (
                missing / len(series) * 100 if len(series) else 0
            )
            unique = int(series.nunique(dropna=True))
            sample_vals = (
                series.dropna().astype(str).unique()[:3].tolist()
            )
            sample_str = " | ".join(sample_vals)

            row = {
                "Column": str(column),
                "Type": col_type,
                "Count": count,
                "Missing": missing,
                "Missing %": round(missing_pct_c, 2),
                "Unique": unique,
                "Sample Values": sample_str[:80],
            }

            if col_type == "Numeric":
                s = series.dropna()
                if not s.empty:
                    row.update({
                        "Mean": round(float(s.mean()), 3),
                        "Std": (
                            round(float(s.std()), 3)
                            if pd.notna(s.std()) else None
                        ),
                        "Min": round(float(s.min()), 3),
                        "Q1": round(float(s.quantile(0.25)), 3),
                        "Median": round(float(s.median()), 3),
                        "Q3": round(float(s.quantile(0.75)), 3),
                        "Max": round(float(s.max()), 3),
                    })
            elif col_type in ("Categorical", "Boolean", "Text"):
                vc = series.dropna().value_counts()
                if not vc.empty:
                    top_val = vc.index[0]
                    top_freq = int(vc.iloc[0])
                    top_pct = (
                        top_freq / count * 100 if count else 0
                    )
                    row.update({
                        "Top Value": str(top_val)[:40],
                        "Top Freq": top_freq,
                        "Top %": round(top_pct, 2),
                    })

            profile_rows.append(row)

        profile_df = pd.DataFrame(profile_rows)

        st.dataframe(profile_df, use_container_width=True)

        # 4. Quality warnings
        st.divider()
        st.subheader("4. Quality Warnings")

        warnings = []

        for column in df.columns:

            series = df[column]
            unique = series.nunique(dropna=True)
            missing = series.isnull().sum()
            missing_pct_c = (
                missing / len(series) * 100 if len(series) else 0
            )
            col_type = infer_type(series)

            if unique <= 1 and missing < len(series):
                warnings.append({
                    "Column": str(column),
                    "Severity": "High",
                    "Issue": "Constant column (single unique value).",
                })

            if (
                len(series) > 10
                and unique / len(series) > 0.95
                and col_type == "Text"
            ):
                warnings.append({
                    "Column": str(column),
                    "Severity": "Medium",
                    "Issue": (
                        "Near-unique text column - possible ID "
                        "or free-text field."
                    ),
                })

            if missing_pct_c > 50:
                warnings.append({
                    "Column": str(column),
                    "Severity": "High",
                    "Issue": f"More than 50% missing ({missing_pct_c:.1f}%).",
                })

        if dup_rows > 0:
            warnings.append({
                "Column": "(dataset)",
                "Severity": "Medium",
                "Issue": f"{dup_rows} duplicate row(s) found.",
            })

        if warnings:
            warnings_df = pd.DataFrame(warnings)
            st.dataframe(warnings_df, use_container_width=True)
        else:
            st.success("No quality warnings detected.")

        # 5. Download profile report
        st.divider()
        st.subheader("5. Download Profile Report")

        overview_df = pd.DataFrame({
            "Metric": [
                "Rows", "Columns", "Memory (MB)", "Duplicate Rows",
                "Total Cells", "Missing Cells", "Missing %",
                "Completeness %",
            ],
            "Value": [
                n_rows, n_cols, round(mem_mb, 4), dup_rows,
                total_cells, missing_cells, round(missing_pct, 2),
                round(completeness, 2),
            ],
        })

        profile_csv = profile_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Profile CSV",
            data=profile_csv,
            file_name="datalens_profile.csv",
            mime="text/csv",
            key="download_profile_csv",
        )

        profile_xlsx = io.BytesIO()

        with pd.ExcelWriter(
            profile_xlsx, engine="openpyxl"
        ) as writer:

            overview_df.to_excel(
                writer, sheet_name="Overview", index=False
            )
            profile_df.to_excel(
                writer, sheet_name="Per-Column", index=False
            )

            if warnings:
                pd.DataFrame(warnings).to_excel(
                    writer, sheet_name="Warnings", index=False
                )

        profile_xlsx.seek(0)

        st.download_button(
            label="Download Profile Excel",
            data=profile_xlsx.getvalue(),
            file_name="datalens_profile.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            key="download_profile_xlsx",
        )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Dashboard Builder
elif page == "Dashboard Builder":

    st.title("Custom Dashboard Builder")
    st.write(
        "Compose your own dashboard from reusable widgets - KPI cards, "
        "charts, tables and summary stats - arranged in a configurable "
        "grid. Save, reload, export and import layouts."
    )

    if st.session_state.df is not None:

        df = st.session_state.df

        numeric_cols = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
        ]
        categorical_cols = [
            c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c])
        ]
        all_cols = list(df.columns)

        def _opts(cols):
            return cols if cols else ["(none available)"]

        def _is_placeholder(value):
            return value == "(none available)"

        WIDGET_TYPES = [
            "KPI Card", "Bar Chart", "Line Chart", "Pie Chart",
            "Scatter Chart", "Histogram", "Data Table", "Summary Stats",
        ]

        # Maps each widget type to the config keys that must hold real
        # column names (used by the add-time validation below).
        COLUMN_KEYS = {
            "KPI Card": ["column"],
            "Bar Chart": ["x"],
            "Line Chart": ["x", "y"],
            "Pie Chart": ["category"],
            "Scatter Chart": ["x", "y"],
            "Histogram": ["column"],
            "Data Table": [],
            "Summary Stats": [],
        }

        def render_custom_widget(spec, data):
            wtype = spec["type"]
            cfg = spec.get("config", {})
            title = spec.get("title", wtype)

            if wtype == "KPI Card":
                col = cfg.get("column")
                agg = cfg.get("agg", "count")
                if col not in data.columns:
                    st.warning(f"Column '{col}' not found.")
                    return
                s = data[col].dropna()
                if s.empty:
                    st.metric(title, "N/A")
                    return
                if agg == "count":
                    st.metric(title, f"{int(s.count()):,}")
                else:
                    st.metric(title, f"{float(getattr(s, agg)()):,.2f}")
                return

            st.markdown(f"**{title}**")

            try:

                if wtype == "Bar Chart":
                    x = cfg.get("x")
                    y = cfg.get("y")
                    agg = cfg.get("agg", "sum")
                    if x not in data.columns:
                        st.warning(f"Column '{x}' not found.")
                        return
                    if agg == "count":
                        adf = (
                            data[x].value_counts()
                            .rename("count").reset_index()
                        )
                        yname = "count"
                    else:
                        if y not in data.columns:
                            st.warning(f"Column '{y}' not found.")
                            return
                        adf = data.groupby(x, as_index=False)[y].agg(agg)
                        yname = y
                    fig = px.bar(adf, x=x, y=yname)
                    fig.update_layout(height=300, margin=dict(t=10, b=10))
                    st.plotly_chart(fig, use_container_width=True)

                elif wtype == "Line Chart":
                    x = cfg.get("x")
                    y = cfg.get("y")
                    if x not in data.columns or y not in data.columns:
                        st.warning("Configured column(s) missing.")
                        return
                    pdf = data[[x, y]].dropna().sort_values(x)
                    fig = px.line(pdf, x=x, y=y)
                    fig.update_layout(height=300, margin=dict(t=10, b=10))
                    st.plotly_chart(fig, use_container_width=True)

                elif wtype == "Pie Chart":
                    cat = cfg.get("category")
                    if cat not in data.columns:
                        st.warning(f"Column '{cat}' not found.")
                        return
                    if cfg.get("value") is None:
                        vdf = (
                            data[cat].value_counts()
                            .rename("count").reset_index()
                        )
                        vname = "count"
                    else:
                        vc = cfg["value"]
                        agg = cfg.get("agg", "sum")
                        if vc not in data.columns:
                            st.warning(f"Column '{vc}' not found.")
                            return
                        vdf = data.groupby(cat, as_index=False)[vc].agg(agg)
                        vname = vc
                    fig = px.pie(vdf, names=cat, values=vname)
                    fig.update_layout(height=300, margin=dict(t=10, b=10))
                    st.plotly_chart(fig, use_container_width=True)

                elif wtype == "Scatter Chart":
                    x = cfg.get("x")
                    y = cfg.get("y")
                    color = cfg.get("color")
                    if x not in data.columns or y not in data.columns:
                        st.warning("Configured column(s) missing.")
                        return
                    use_color = bool(color) and color in data.columns
                    cols = [x, y] + ([color] if use_color else [])
                    sdf = data[cols].dropna()
                    fig = px.scatter(
                        sdf, x=x, y=y,
                        color=color if use_color else None,
                    )
                    fig.update_layout(height=300, margin=dict(t=10, b=10))
                    st.plotly_chart(fig, use_container_width=True)

                elif wtype == "Histogram":
                    col = cfg.get("column")
                    bins = cfg.get("bins", 20)
                    if col not in data.columns:
                        st.warning(f"Column '{col}' not found.")
                        return
                    fig = px.histogram(data, x=col, nbins=bins)
                    fig.update_layout(height=300, margin=dict(t=10, b=10))
                    st.plotly_chart(fig, use_container_width=True)

                elif wtype == "Data Table":
                    cols = [
                        c for c in cfg.get("columns", [])
                        if c in data.columns
                    ]
                    limit = cfg.get("limit", 50)
                    if not cols:
                        st.warning("No valid columns selected.")
                        return
                    st.dataframe(
                        data[cols].head(limit),
                        use_container_width=True,
                    )

                elif wtype == "Summary Stats":
                    cols = [
                        c for c in cfg.get("columns", [])
                        if c in data.columns
                    ]
                    if not cols:
                        st.warning("No valid columns selected.")
                        return
                    st.dataframe(
                        data[cols].describe(),
                        use_container_width=True,
                    )

            except Exception as exc:
                st.warning(f"Could not render this widget: {exc}")

        # 1. Layout & saved dashboards
        st.divider()
        st.subheader("1. Layout & Saved Dashboards")

        cols_per_row = st.slider(
            "Columns per row", 1, 4, 2, key="cw_cols_per_row"
        )

        if st.session_state.custom_widgets:
            if st.button("Clear all widgets", key="cw_clear_btn"):
                st.session_state.custom_widgets = []
                st.rerun()

        save_name = st.text_input(
            "Save current layout as",
            placeholder="layout name",
            key="cw_save_name",
        )
        if st.button("Save layout", key="cw_save_btn"):
            name = save_name.strip()
            if not name:
                st.warning("Enter a layout name.")
            else:
                st.session_state.custom_dashboards[name] = [
                    dict(w) for w in st.session_state.custom_widgets
                ]
                st.success(f"Saved layout '{name}'.")
                st.session_state.pop("cw_save_name", None)
                st.rerun()

        if st.session_state.custom_dashboards:
            lnames = list(st.session_state.custom_dashboards.keys())
            chosen_layout = st.selectbox(
                "Saved layouts", lnames, key="cw_load_select"
            )
            lc1, lc2 = st.columns(2)
            if lc1.button(
                "Load", key="cw_load_btn", use_container_width=True
            ):
                st.session_state.custom_widgets = [
                    dict(w)
                    for w in st.session_state.custom_dashboards[chosen_layout]
                ]
                st.rerun()
            if lc2.button(
                "Delete", key="cw_del_layout_btn", use_container_width=True
            ):
                st.session_state.custom_dashboards.pop(chosen_layout, None)
                st.session_state.pop("cw_load_select", None)
                st.rerun()
        else:
            st.caption("No saved layouts yet.")

        with st.expander("Export / Import layout (JSON)"):

            layout_json = json.dumps(
                st.session_state.custom_widgets, indent=2
            )
            st.download_button(
                label="Export layout (JSON)",
                data=layout_json,
                file_name="datalens_layout.json",
                mime="application/json",
                key="cw_export_btn",
            )

            imported = st.text_area(
                "Paste layout JSON to import",
                height=120,
                key="cw_import_area",
            )
            if st.button(
                "Import layout",
                key="cw_import_btn",
                disabled=not imported.strip(),
            ):
                try:
                    parsed = json.loads(imported)
                    if not isinstance(parsed, list):
                        raise ValueError(
                            "JSON must be a list of widgets."
                        )
                    st.session_state.custom_widgets = parsed
                    st.success(f"Imported {len(parsed)} widget(s).")
                    st.session_state.pop("cw_import_area", None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Invalid JSON: {exc}")

        # 2. Add widget
        st.divider()
        st.subheader("2. Add Widget")

        widget_type = st.selectbox(
            "Widget type", WIDGET_TYPES, key="cw_add_type"
        )
        widget_title = st.text_input(
            "Widget title",
            placeholder="leave blank to use the type name",
            key="cw_add_title",
        )

        config = {}

        if widget_type == "KPI Card":
            c = st.selectbox(
                "Numeric column", _opts(numeric_cols), key="cw_kpi_col"
            )
            a = st.selectbox(
                "Aggregation",
                ["sum", "mean", "min", "max", "count"],
                key="cw_kpi_agg",
            )
            config = {"column": c, "agg": a}

        elif widget_type == "Bar Chart":
            x = st.selectbox(
                "Category (x)", all_cols, key="cw_bar_x"
            )
            a = st.selectbox(
                "Aggregation", ["sum", "mean", "count"], key="cw_bar_agg"
            )
            y = None
            if a != "count":
                y = st.selectbox(
                    "Value (y, numeric)",
                    _opts(numeric_cols),
                    key="cw_bar_y",
                )
            config = {"x": x, "y": y, "agg": a}

        elif widget_type == "Line Chart":
            x = st.selectbox("X axis", all_cols, key="cw_line_x")
            y = st.selectbox(
                "Y axis (numeric)", _opts(numeric_cols), key="cw_line_y"
            )
            config = {"x": x, "y": y}

        elif widget_type == "Pie Chart":
            cat = st.selectbox(
                "Category", all_cols, key="cw_pie_cat"
            )
            val = st.selectbox(
                "Value", ["Count"] + numeric_cols, key="cw_pie_val"
            )
            if val == "Count":
                config = {"category": cat, "value": None, "agg": "count"}
            else:
                a = st.selectbox(
                    "Aggregation", ["sum", "mean"], key="cw_pie_agg"
                )
                config = {"category": cat, "value": val, "agg": a}

        elif widget_type == "Scatter Chart":
            x = st.selectbox(
                "X (numeric)", _opts(numeric_cols), key="cw_scatter_x"
            )
            y = st.selectbox(
                "Y (numeric)", _opts(numeric_cols), key="cw_scatter_y"
            )
            color = st.selectbox(
                "Color (optional)",
                ["None"] + categorical_cols,
                key="cw_scatter_color",
            )
            config = {
                "x": x, "y": y,
                "color": None if color == "None" else color,
            }

        elif widget_type == "Histogram":
            c = st.selectbox(
                "Numeric column", _opts(numeric_cols), key="cw_hist_col"
            )
            b = st.slider("Bins", 5, 50, 20, key="cw_hist_bins")
            config = {"column": c, "bins": b}

        elif widget_type == "Data Table":
            cs = st.multiselect("Columns", all_cols, key="cw_table_cols")
            lim = st.slider("Row limit", 5, 500, 50, key="cw_table_limit")
            config = {"columns": cs, "limit": lim}

        elif widget_type == "Summary Stats":
            cs = st.multiselect(
                "Numeric columns", numeric_cols, key="cw_summary_cols"
            )
            config = {"columns": cs}

        if st.button("Add widget", key="cw_add_btn", type="primary"):
            col_keys = list(COLUMN_KEYS.get(widget_type, []))
            bad = any(_is_placeholder(config.get(k)) for k in col_keys)
            if widget_type == "Bar Chart" and config.get("agg") != "count":
                bad = bad or _is_placeholder(config.get("y"))
            if (
                widget_type == "Pie Chart"
                and config.get("value") is not None
            ):
                bad = bad or _is_placeholder(config.get("value"))
            if widget_type in ("Data Table", "Summary Stats"):
                bad = bad or not config.get("columns")
            if bad:
                st.warning("Please select valid columns for this widget.")
            else:
                st.session_state.custom_widget_counter += 1
                wid = f"w{st.session_state.custom_widget_counter}"
                st.session_state.custom_widgets.append({
                    "id": wid,
                    "type": widget_type,
                    "title": widget_title.strip() or widget_type,
                    "config": config,
                })
                st.success(f"Added {widget_type}.")
                st.session_state.pop("cw_add_title", None)
                st.rerun()

        # 3. Current widgets
        st.divider()
        st.subheader("3. Current Widgets")

        if st.session_state.custom_widgets:

            for i, spec in enumerate(st.session_state.custom_widgets):
                m1, m2, m3, m4 = st.columns([5, 1, 1, 1])
                m1.markdown(
                    f"**{i + 1}.** {spec['title']}  \n_{spec['type']}_"
                )
                if m2.button(
                    "Up", key=f"cw_up_{spec['id']}", use_container_width=True
                ):
                    if i > 0:
                        w = st.session_state.custom_widgets
                        w[i], w[i - 1] = w[i - 1], w[i]
                        st.rerun()
                if m3.button(
                    "Down", key=f"cw_down_{spec['id']}",
                    use_container_width=True
                ):
                    w = st.session_state.custom_widgets
                    if i < len(w) - 1:
                        w[i], w[i + 1] = w[i + 1], w[i]
                        st.rerun()
                if m4.button(
                    "Del", key=f"cw_del_{spec['id']}", use_container_width=True
                ):
                    st.session_state.custom_widgets.pop(i)
                    st.rerun()
        else:
            st.caption("No widgets added yet.")

        # 4. Rendered dashboard
        st.divider()
        st.subheader("4. Your Custom Dashboard")

        if st.session_state.custom_widgets:
            widgets = st.session_state.custom_widgets
            for i in range(0, len(widgets), cols_per_row):
                chunk = widgets[i:i + cols_per_row]
                grid_cols = st.columns(cols_per_row)
                for spec, col in zip(chunk, grid_cols):
                    with col:
                        render_custom_widget(spec, df)
        else:
            st.info(
                "No widgets yet. Add some above to build your dashboard."
            )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# AI Data Assistant
elif page == "AI Data Assistant":

    st.title("AI Data Assistant")
    st.write(
        "Ask a question about your data in plain English and the assistant "
        "translates it into a pandas operation - returning a metric, table "
        "or chart. No external service; everything runs locally on your "
        "loaded dataset."
    )

    if st.session_state.df is not None:

        df = st.session_state.df

        if interpret_query is None:
            st.error(
                "The assistant interpreter module could not be loaded "
                "(datalens/assistant.py is missing)."
            )
        else:

            with st.expander(
                "Tips & example questions", expanded=False
            ):

                st.markdown(
                    "**Aggregation by group** - "
                    "`average <numeric> by <category>`, "
                    "`sum of <numeric> per <category>`"
                )
                st.markdown(
                    "**Simple aggregation** - "
                    "`average <numeric>`, `max <numeric>`, "
                    "`median <numeric>`"
                )
                st.markdown(
                    "**Counts** - `count by <category>`, "
                    "`how many rows`, `how many rows by <category>`"
                )
                st.markdown(
                    "**Ranking** - `top 10 by <numeric>`, "
                    "`bottom 5 by <numeric>`"
                )
                st.markdown(
                    "**Filter** - `rows where <column> > <value>`, "
                    "`<column> = <value>`"
                )
                st.markdown(
                    "**Explore** - `distribution of <category>`, "
                    "`sort by <column>`, `describe`, `correlation`"
                )

                st.caption(
                    "Available columns: "
                    + ", ".join(f"`{c}`" for c in df.columns)
                )

            with st.form("assistant_form", clear_on_submit=False):

                query = st.text_input(
                    "Ask a question about your data",
                    placeholder="e.g. average sales by region",
                    key="assistant_query_input",
                )
                submitted = st.form_submit_button(
                    "Run query", type="primary"
                )

            if submitted and query.strip():
                try:
                    st.session_state.assistant_result = interpret_query(
                        query.strip(), df
                    )
                except Exception as exc:
                    st.session_state.assistant_result = {
                        "intent": "error",
                        "explanation": f"The query failed: {exc}",
                        "table": None, "metric": None,
                        "chart": None, "chart_table": None,
                    }

            result = st.session_state.get("assistant_result")

            if result:

                st.divider()
                st.subheader("Result")

                tag = result.get("intent", "unknown")
                st.caption(f"Interpreted intent: {tag}")
                st.write(result.get("explanation", ""))

                if result.get("metric") is not None:
                    st.metric("Result", result["metric"])

                table = result.get("table")
                if table is not None and not table.empty:
                    st.dataframe(table, use_container_width=True)
                    st.download_button(
                        label="Download result (CSV)",
                        data=table.to_csv().encode("utf-8"),
                        file_name="assistant_result.csv",
                        mime="text/csv",
                        key="assistant_download_csv",
                    )

                chart = result.get("chart")
                ctable = result.get("chart_table")
                if chart is not None and ctable is not None \
                        and not ctable.empty:
                    x_col = ctable.columns[0]
                    y_col = ctable.columns[1]
                    if chart == "bar":
                        fig = px.bar(ctable, x=x_col, y=y_col)
                    else:
                        fig = px.pie(ctable, names=x_col, values=y_col)
                    fig.update_layout(height=380)
                    st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Predictive Analytics
elif page == "Predictive Analytics":

    st.title("Predictive Analytics")
    st.write(
        "Forecast a numeric column, fit a regression between two "
        "columns, or flag outliers - all computed locally with "
        "numpy/pandas. No external API; the models are deliberately "
        "simple (linear / polynomial trend, IQR / z-score), so treat "
        "them as directional, not certified predictions."
    )

    if st.session_state.df is not None:

        df = st.session_state.df

        if not _predictive_ok:
            st.error(
                "The predictive analytics module could not be loaded "
                "(datalens/predictive.py is missing)."
            )
        else:

            numeric_cols = [
                c for c in df.columns
                if pd.to_numeric(df[c], errors="coerce").notna().sum() >= 3
            ]

            tab_fc, tab_rg, tab_ol = st.tabs(
                ["Forecast", "Regression", "Outliers"]
            )

            # ---------------- Forecast ----------------
            with tab_fc:
                if len(numeric_cols) == 0:
                    st.info("No numeric columns with at least 3 values.")
                else:
                    fc_col = st.selectbox(
                        "Column to forecast (row order = time axis)",
                        numeric_cols, key="pred_fc_col",
                    )
                    _fc_labels = {
                        "linear": "Linear (degree 1)",
                        "poly2": "Quadratic (degree 2)",
                        "poly3": "Cubic (degree 3)",
                        "moving_avg": "Moving average (flat)",
                    }
                    fc_method = st.selectbox(
                        "Trend model",
                        list(_fc_labels.keys()),
                        format_func=lambda m: _fc_labels[m],
                        key="pred_fc_method",
                    )
                    fc_h = st.slider(
                        "Forecast horizon (periods)",
                        1, 30, 5, key="pred_fc_horizon",
                    )
                    if st.button("Run forecast", key="pred_fc_btn",
                                 type="primary"):
                        st.session_state.pred_fc_result = forecast_column(
                            df[fc_col], fc_h, fc_method
                        )
                    res = st.session_state.get("pred_fc_result")
                    if res:
                        if "error" in res:
                            st.error(res["error"])
                        else:
                            c1, c2, c3 = st.columns(3)
                            c1.metric("R\u00b2", f"{res['r2']:.3f}")
                            c2.metric("Residual \u03c3",
                                      f"{res['residual_std']:.3f}")
                            c3.metric("Horizon", res["horizon"])
                            fig = px.line(
                                res["full"], x="period",
                                y=["actual", "forecast"],
                            )
                            band = res["band"]
                            fig.add_scatter(
                                x=band["period"], y=band["upper"],
                                name="upper band", line_dash="dot",
                            )
                            fig.add_scatter(
                                x=band["period"], y=band["lower"],
                                name="lower band", line_dash="dot",
                            )
                            fig.update_layout(height=420)
                            st.plotly_chart(fig, use_container_width=True)
                            st.dataframe(
                                res["forecast"],
                                use_container_width=True,
                            )
                            st.download_button(
                                "Download forecast (CSV)",
                                data=res["forecast"].to_csv()
                                .encode("utf-8"),
                                file_name="forecast.csv",
                                mime="text/csv", key="pred_fc_dl",
                            )

            # ---------------- Regression ----------------
            with tab_rg:
                if len(numeric_cols) < 2:
                    st.info("Need at least 2 numeric columns.")
                else:
                    rg_x = st.selectbox(
                        "X (predictor)", numeric_cols, key="pred_rg_x",
                    )
                    rg_y_idx = 1 if len(numeric_cols) > 1 else 0
                    rg_y = st.selectbox(
                        "Y (response)", numeric_cols,
                        index=rg_y_idx, key="pred_rg_y",
                    )
                    if st.button("Fit regression", key="pred_rg_btn",
                                 type="primary"):
                        st.session_state.pred_rg_result = (
                            linear_regression(df, rg_x, rg_y)
                        )
                    res = st.session_state.get("pred_rg_result")
                    if res:
                        if "error" in res:
                            st.error(res["error"])
                        else:
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Slope", f"{res['slope']:.3f}")
                            c2.metric("Intercept",
                                      f"{res['intercept']:.3f}")
                            c3.metric("R\u00b2", f"{res['r2']:.3f}")
                            c4.metric("Rows", res["n"])
                            fig = px.scatter(
                                res["scatter"], x=res["x_col"],
                                y=res["y_col"],
                            )
                            fig.add_scatter(
                                x=res["scatter"][res["x_col"]],
                                y=res["scatter"]["fitted"],
                                mode="lines", name="fitted",
                            )
                            fig.update_layout(height=420)
                            st.plotly_chart(fig, use_container_width=True)
                            x_new = st.number_input(
                                f"Predict {res['y_col']} for "
                                f"{res['x_col']} =",
                                value=float(
                                    res["scatter"][res["x_col"]].mean()
                                ),
                                key="pred_rg_xnew",
                            )
                            y_hat = predict_value(res, x_new)
                            st.metric(
                                f"Predicted {res['y_col']}",
                                f"{y_hat:.3f}",
                            )

            # ---------------- Outliers ----------------
            with tab_ol:
                if len(numeric_cols) == 0:
                    st.info("No numeric columns.")
                else:
                    ol_col = st.selectbox(
                        "Column", numeric_cols, key="pred_ol_col",
                    )
                    _ol_labels = {
                        "iqr": "IQR (1.5\u00d7)",
                        "zscore": "Z-score (|z|>3)",
                    }
                    ol_method = st.selectbox(
                        "Method",
                        list(_ol_labels.keys()),
                        format_func=lambda m: _ol_labels[m],
                        key="pred_ol_method",
                    )
                    if st.button("Detect outliers", key="pred_ol_btn",
                                 type="primary"):
                        st.session_state.pred_ol_result = detect_outliers(
                            df[ol_col], ol_method
                        )
                    res = st.session_state.get("pred_ol_result")
                    if res:
                        if "error" in res:
                            st.error(res["error"])
                        else:
                            c1, c2, c3 = st.columns(3)
                            c1.metric("Outliers", res["count"])
                            c2.metric("Lower bound",
                                      f"{res['lower']:.3f}")
                            c3.metric("Upper bound",
                                      f"{res['upper']:.3f}")
                            vals = pd.to_numeric(
                                df[ol_col], errors="coerce"
                            ).reset_index()
                            vals.columns = ["row", "value"]
                            vals["outlier"] = res["mask"].to_numpy()
                            fig = px.scatter(
                                vals, x="row", y="value",
                                color="outlier",
                                color_discrete_map={
                                    True: "crimson", False: "steelblue",
                                },
                            )
                            fig.add_hline(y=res["lower"], line_dash="dot")
                            fig.add_hline(y=res["upper"], line_dash="dot")
                            fig.update_layout(height=420)
                            st.plotly_chart(fig, use_container_width=True)
                            if res["count"] > 0:
                                flagged_df = df.loc[res["mask"]]
                                st.dataframe(
                                    flagged_df, use_container_width=True
                                )
                                st.download_button(
                                    "Download flagged rows (CSV)",
                                    data=flagged_df.to_csv()
                                    .encode("utf-8"),
                                    file_name="outliers.csv",
                                    mime="text/csv", key="pred_ol_dl",
                                )
                            else:
                                st.success("No outliers detected.")

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Cluster Segmentation
elif page == "Cluster Segmentation":

    st.title("Cluster Segmentation")
    st.write(
        "Group rows with similar values using k-means clustering. "
        "Pick the numeric columns to cluster on, choose how many "
        "clusters (k), and the page fits them locally with numpy - "
        "no sklearn, no external API. An elbow chart suggests a value "
        "of k; results show a colored scatter, the cluster centers, "
        "and a per-cluster profile."
    )

    if st.session_state.df is not None:

        df = st.session_state.df

        if not _clustering_ok:
            st.error(
                "The clustering module could not be loaded "
                "(datalens/clustering.py is missing)."
            )
        else:

            numeric_cols = [
                c for c in df.columns
                if pd.to_numeric(df[c], errors="coerce").notna().sum() >= 2
            ]
            if len(numeric_cols) < 2:
                st.info("Need at least 2 numeric columns to cluster.")
            else:

                sel = st.multiselect(
                    "Columns to cluster on",
                    numeric_cols,
                    default=numeric_cols[:2],
                    key="clu_cols",
                )
                standardize_on = st.checkbox(
                    "Standardize columns before clustering "
                    "(recommended when scales differ)",
                    value=True, key="clu_std",
                )

                if len(sel) >= 2:

                    sub = (df[sel].apply(pd.to_numeric,
                                         errors="coerce").dropna())
                    k_cap = min(10, max(2, len(sub)))
                    X = sub.to_numpy(dtype=float)

                    sk = suggest_k(X, k_max=k_cap)
                    curve = sk["curve"]
                    curve_map = dict(curve)
                    suggested = max(2, min(sk["suggested"], k_cap))

                    if curve:
                        elbow_df = pd.DataFrame(
                            curve, columns=["k", "inertia"]
                        )
                        fig_el = px.line(
                            elbow_df, x="k", y="inertia",
                            markers=True, title="Elbow: inertia vs k",
                        )
                        fig_el.add_scatter(
                            x=[suggested], y=[curve_map.get(suggested)],
                            mode="markers",
                            marker=dict(size=14, color="crimson",
                                        symbol="x"),
                            name="suggested k",
                        )
                        fig_el.update_layout(height=320)
                        st.plotly_chart(fig_el, use_container_width=True)
                        st.caption(
                            f"Suggested k = {suggested} "
                            f"(elbow of the inertia curve)."
                        )
                    else:
                        st.info(
                            "Not enough usable rows in the selected "
                            "columns for an elbow chart."
                        )

                    if k_cap > 2:
                        k_val = st.slider(
                            "Number of clusters (k)",
                            2, k_cap, suggested, key="clu_k",
                        )
                    else:
                        k_val = 2
                        st.caption(
                            "Number of clusters (k): 2 (needs more "
                            "usable rows to explore larger k)."
                        )

                    if st.button("Run clustering", key="clu_btn",
                                 type="primary"):
                        st.session_state.clu_result = cluster_dataframe(
                            df, sel, k_val,
                            standardize=standardize_on,
                        )
                    res = st.session_state.get("clu_result")
                    if res:
                        if "error" in res:
                            st.error(res["error"])
                        else:
                            c1, c2, c3 = st.columns(3)
                            c1.metric("Clusters", res["k"])
                            c2.metric("Rows used", res["rows_used"])
                            c3.metric("Dropped", res["dropped"])

                            plot_df = df.loc[res["row_index"]].copy()
                            plot_df["_cluster"] = [
                                "Cluster %d" % (l + 1)
                                for l in res["labels"]
                            ]
                            x_col, y_col = sel[0], sel[1]
                            fig = px.scatter(
                                plot_df, x=x_col, y=y_col,
                                color="_cluster",
                                title=f"Clusters on {x_col} vs {y_col}"
                                + (" (clustering on all selected)"
                                   if len(sel) > 2 else ""),
                            )
                            centers = res["centers"]
                            fig.add_scatter(
                                x=centers[:, 0], y=centers[:, 1],
                                mode="markers",
                                marker=dict(size=14, color="black",
                                            symbol="x"),
                                name="centers",
                            )
                            fig.update_layout(height=440)
                            st.plotly_chart(fig, use_container_width=True)
                            if len(sel) > 2:
                                st.caption(
                                    "Clustering used all %d selected "
                                    "columns; the scatter shows the "
                                    "first two." % len(sel)
                                )

                            sub_clean = (df.loc[res["row_index"]][sel]
                                         .apply(pd.to_numeric,
                                                errors="coerce"))
                            prof = profile_clusters(
                                sub_clean, sel, res["labels"],
                            )
                            st.subheader("Cluster profile")
                            st.dataframe(
                                prof, use_container_width=True
                            )

                            labeled = df.copy()
                            labeled["cluster"] = np.nan
                            labeled.loc[res["row_index"], "cluster"] = (
                                res["labels"] + 1
                            )
                            st.download_button(
                                "Download dataset + cluster labels (CSV)",
                                data=labeled.to_csv().encode("utf-8"),
                                file_name="clustered.csv",
                                mime="text/csv", key="clu_dl",
                            )
                else:
                    st.info("Select at least 2 columns to cluster.")

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Dimensionality Reduction
elif page == "Dimensionality Reduction":

    st.title("Dimensionality Reduction")
    st.write(
        "Project many numeric columns onto a few principal components "
        "with PCA (eigendecomposition of the covariance matrix, pure "
        "numpy - no sklearn, no external API). Standardization is "
        "recommended when scales differ. The page shows a scree chart "
        "with the cumulative share of variance, a PC1 vs PC2 scatter "
        "(optionally colored by a low-cardinality column), the "
        "explained-variance table, and the component loadings."
    )

    if st.session_state.df is not None:

        df = st.session_state.df

        if not _pca_ok:
            st.error(
                "The PCA module could not be loaded "
                "(datalens/pca.py is missing)."
            )
        else:

            numeric_cols = [
                c for c in df.columns
                if pd.to_numeric(df[c], errors="coerce").notna().sum() >= 2
            ]
            if len(numeric_cols) < 2:
                st.info("Need at least 2 numeric columns.")
            else:

                sel = st.multiselect(
                    "Columns to include",
                    numeric_cols,
                    default=numeric_cols[:min(4, len(numeric_cols))],
                    key="pca_cols",
                )
                standardize_on = st.checkbox(
                    "Standardize columns before PCA (recommended)",
                    value=True, key="pca_std",
                )

                if len(sel) >= 2:

                    n_cap = min(len(sel), 10)
                    if n_cap > 2:
                        n_comp = st.slider(
                            "Number of components", 2, n_cap,
                            min(2, n_cap), key="pca_k",
                        )
                    else:
                        n_comp = 2
                        st.caption(
                            "Number of components: 2 (select more "
                            "columns to explore further components)."
                        )

                    low_card = [
                        c for c in df.columns
                        if c not in sel
                        and df[c].nunique(dropna=True) <= 20
                    ]
                    color_col = st.selectbox(
                        "Color scatter by (optional)",
                        ["(none)"] + low_card,
                        key="pca_color",
                    )

                    if st.button("Run PCA", key="pca_btn",
                                 type="primary"):
                        st.session_state.pca_result = pca_dataframe(
                            df, sel, n_comp,
                            standardize=standardize_on,
                        )
                    res = st.session_state.get("pca_result")
                    if res:
                        if "error" in res:
                            st.error(res["error"])
                        else:
                            fit = res["fit"]
                            evr_sum = float(
                                np.sum(fit["explained_variance_ratio"])
                            )
                            c1, c2, c3 = st.columns(3)
                            c1.metric("Rows used", res["rows_used"])
                            c2.metric("Dropped", res["dropped"])
                            c3.metric("Variance explained",
                                      f"{evr_sum:.1%}")

                            # scree: bars = per-component ratio,
                            # line = cumulative share
                            ev_tbl = explained_variance_table(fit)
                            fig_ev = px.bar(
                                ev_tbl, x="component", y="ratio",
                                title="Scree: variance explained "
                                      "per component",
                            )
                            fig_ev.add_scatter(
                                x=ev_tbl["component"],
                                y=ev_tbl["cumulative"],
                                mode="lines+markers",
                                name="cumulative",
                            )
                            fig_ev.update_layout(height=320)
                            st.plotly_chart(
                                fig_ev, use_container_width=True
                            )

                            # PC1 vs PC2 scatter
                            plot_df = res["scores_df"].copy()
                            if color_col != "(none)":
                                plot_df["_color"] = df.loc[
                                    res["row_index"], color_col
                                ].to_numpy()
                                fig = px.scatter(
                                    plot_df, x="PC1", y="PC2",
                                    color="_color",
                                    title="PC1 vs PC2 "
                                          f"(colored by {color_col})",
                                )
                            else:
                                fig = px.scatter(
                                    plot_df, x="PC1", y="PC2",
                                    title="PC1 vs PC2",
                                )
                            fig.update_layout(height=440)
                            st.plotly_chart(
                                fig, use_container_width=True
                            )

                            st.subheader("Explained variance")
                            st.dataframe(
                                ev_tbl, use_container_width=True
                            )

                            st.subheader(
                                "Loadings (column weights per component)"
                            )
                            st.caption(
                                "Each value is the coordinate (weight) "
                                "of a column on that principal axis; a "
                                "larger absolute weight means the column "
                                "drives that component. Loadings live in "
                                + ("standardized" if res["standardized"]
                                   else "original")
                                + " space."
                            )
                            st.dataframe(
                                loadings_table(fit, sel),
                                use_container_width=True,
                            )

                            export = df.loc[res["row_index"], sel].copy()
                            for pc_col in res["scores_df"].columns:
                                export[pc_col] = (
                                    res["scores_df"][pc_col].to_numpy()
                                )
                            if color_col != "(none)":
                                export[color_col] = df.loc[
                                    res["row_index"], color_col
                                ].to_numpy()
                            st.download_button(
                                "Download PCA scores (CSV)",
                                data=export.to_csv().encode("utf-8"),
                                file_name="pca_scores.csv",
                                mime="text/csv", key="pca_dl",
                            )
                else:
                    st.info("Select at least 2 columns.")

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Scenario Lab
elif page == "Scenario Lab":

    st.title("Scenario Lab")
    st.write(
        "Define a what-if formula over your dataset's columns (for "
        "example `price * qty - cost` or `(price - cost) / price * "
        "100`), then shift any used column by a percentage and see how "
        "the result moves. Formulas run through a safe arithmetic "
        "interpreter (no eval, no external API) supporting `+ - * / "
        "// % **`, parentheses, numbers, column names, and "
        "`abs/min/max/round`."
    )

    if st.session_state.df is not None:

        df = st.session_state.df

        if not _scenario_ok:
            st.error(
                "The scenario module could not be loaded "
                "(datalens/scenario.py is missing)."
            )
        else:

            numeric_cols = [
                c for c in df.columns
                if pd.to_numeric(df[c], errors="coerce").notna().sum() >= 1
            ]
            if not numeric_cols:
                st.info("Need at least 1 numeric column.")
            else:

                default_formula = (
                    f"{numeric_cols[0]} * {numeric_cols[1]}"
                    if len(numeric_cols) >= 2
                    else f"{numeric_cols[0]} * 2"
                )
                formula = st.text_input(
                    "Formula",
                    value=default_formula,
                    key="scn_formula",
                )
                with st.expander("Formula syntax help"):
                    st.write(
                        "Operators: `+ - * / // % **`, unary minus, "
                        "parentheses, normal precedence. Plain numbers "
                        "and column names are allowed, plus `abs(x)`, "
                        "`min(a, b)`, `max(a, b)` and `round(x, n)`. "
                        "Example: `(price - cost) / price * 100`."
                    )

                chk = validate_formula(formula, list(df.columns))

                if "error" in chk:
                    st.error(chk["error"])
                else:
                    st.caption(
                        "Valid formula - uses columns: "
                        + (", ".join(chk["used_columns"]) or "(none)")
                    )
                    shifts = {}
                    if chk["used_columns"]:
                        st.markdown("**Scenario shifts (percent change)**")
                        for c in chk["used_columns"]:
                            shifts[c] = st.number_input(
                                c,
                                min_value=-90.0,
                                max_value=300.0,
                                value=0.0,
                                step=5.0,
                                key=f"scn_shift_{c}",
                            )

                    if st.button("Run scenario", key="scn_btn",
                                 type="primary"):
                        st.session_state.scn_result = run_scenario(
                            df, formula, shifts
                        )
                    res = st.session_state.get("scn_result")
                    if res:
                        if "error" in res:
                            st.error(res["error"])
                        else:
                            if res["base_nonfinite"] or res[
                                    "scen_nonfinite"]:
                                st.warning(
                                    f"{res['base_nonfinite']} base row(s) "
                                    f"and {res['scen_nonfinite']} "
                                    "scenario row(s) produced non-finite "
                                    "values (e.g. division by zero); "
                                    "they are excluded from the stats."
                                )
                            mean_row = res["summary"][
                                res["summary"]["stat"] == "mean"
                            ].iloc[0]
                            c1, c2, c3 = st.columns(3)
                            c1.metric(
                                "Base mean",
                                f"{mean_row['base']:,.2f}"
                                if np.isfinite(mean_row["base"])
                                else "n/a",
                            )
                            c2.metric(
                                "Scenario mean",
                                f"{mean_row['scenario']:,.2f}"
                                if np.isfinite(mean_row["scenario"])
                                else "n/a",
                            )
                            c3.metric(
                                "Mean change",
                                f"{mean_row['pct_change']:+.1f}%"
                                if np.isfinite(mean_row["pct_change"])
                                else "n/a",
                            )

                            st.subheader("Base vs scenario")
                            st.dataframe(
                                res["summary"],
                                use_container_width=True,
                            )

                            base_f = res["base"].dropna()
                            scen_f = res["scenario"].dropna()
                            if len(base_f) and len(scen_f):
                                hist_df = pd.concat([
                                    pd.DataFrame({
                                        "value": base_f.to_numpy(),
                                        "series": "Base",
                                    }),
                                    pd.DataFrame({
                                        "value": scen_f.to_numpy(),
                                        "series": "Scenario",
                                    }),
                                ])
                                fig = px.histogram(
                                    hist_df, x="value", color="series",
                                    barmode="overlay", nbins=40,
                                    opacity=0.65,
                                    title="Result distribution: "
                                          "base vs scenario",
                                )
                                fig.update_layout(height=400)
                                st.plotly_chart(
                                    fig, use_container_width=True
                                )

                            export = pd.DataFrame({
                                c: pd.to_numeric(
                                    df[c], errors="coerce"
                                ).to_numpy()
                                for c in res["used_columns"]
                            })
                            export["base"] = res["base"].to_numpy()
                            export["scenario"] = (
                                res["scenario"].to_numpy()
                            )
                            st.download_button(
                                "Download scenario results (CSV)",
                                data=export.to_csv().encode("utf-8"),
                                file_name="scenario_results.csv",
                                mime="text/csv", key="scn_dl",
                            )

    else:
        st.info("Upload a dataset from the Dashboard first.")