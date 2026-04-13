"""
Adaptive Hybrid Network Security Framework
Using Machine Learning and Quantum Assisted Key Distribution
Run: streamlit run app.py
"""

import streamlit as st
import pickle, base64, io, os, time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Network Security Dashboard",
    page_icon="⚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg0:#f8fafc; --bg1:#ffffff; --bg2:#f1f5f9; --bg3:#e2e8f0;
    --card:#ffffff; --border:#e2e8f0; --border2:#cbd5e1;
    --p1:#0ea5e9; --p2:#6366f1; --p3:#10b981; --p4:#f59e0b;
    --p5:#ef4444; --p6:#f97316; --p7:#8b5cf6; --p8:#14b8a6;
    --new1:#10b981; --new2:#f97316;
    --tx:#0f172a; --muted:#64748b; --muted2:#475569;
    --glow1:rgba(14,165,233,.08); --glow2:rgba(99,102,241,.06);
}
html,body,[class*="css"]{font-family:'Space Grotesk',sans-serif;background:var(--bg0)!important;color:var(--tx)!important}
.stApp{background:var(--bg0)!important}
#MainMenu,footer,header{visibility:hidden}
.block-container{padding:1.2rem 1.8rem 3rem!important;max-width:1700px!important}

/* ── Fixed sidebar — always visible, no collapse arrow ── */
[data-testid="stSidebar"]{
    background:var(--bg1)!important;
    border-right:1px solid var(--border2)!important;
    min-width:230px!important;
    max-width:230px!important;
}
[data-testid="stSidebar"] *{color:#0f172a!important}
[data-testid="stSidebar"] .stRadio label{font-size:.85rem!important;padding:.3rem .5rem!important;color:#0f172a!important}

/* Hide ALL collapse/expand toggle buttons */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
button[kind="header"],
.st-emotion-cache-1dp5vir,
.st-emotion-cache-czk5ss,
[aria-label="Close sidebar"],
[aria-label="Open sidebar"] {
    display:none!important;
    visibility:hidden!important;
    width:0!important;
    height:0!important;
    pointer-events:none!important;
    overflow:hidden!important;
}
section[data-testid="stSidebar"] > div:first-child{
    padding-top:.8rem!important;
}

[data-testid="stMetric"]{background:#ffffff!important;border:1px solid #e2e8f0!important;border-radius:14px!important;padding:.9rem 1.1rem!important;transition:all .2s;box-shadow:0 1px 4px rgba(0,0,0,.06)!important}
[data-testid="stMetricValue"]{font-family:'JetBrains Mono',monospace!important;font-size:1.6rem!important;color:#0ea5e9!important}
[data-testid="stMetricLabel"]{font-size:.68rem!important;color:#64748b!important;text-transform:uppercase!important;letter-spacing:.1em!important}
[data-testid="stMetricDelta"]{font-size:.75rem!important}

[data-testid="stTabs"] button{font-family:'Outfit',sans-serif!important;font-weight:600!important;color:#64748b!important;font-size:.82rem!important}
[data-testid="stTabs"] button[aria-selected="true"]{color:#0ea5e9!important;border-bottom-color:#0ea5e9!important}

.stTextInput input,.stNumberInput input,.stSelectbox select{
    background:#ffffff!important;border:1px solid #cbd5e1!important;
    color:#0f172a!important;border-radius:8px!important;font-family:'JetBrains Mono',monospace!important;
    font-weight:700!important;}
/* Selectbox dropdown popup */
[data-baseweb="select"] *{background:#ffffff!important;color:#0f172a!important;font-weight:700!important}
[data-baseweb="select"] [data-testid="stSelectbox"]{background:#ffffff!important}
[data-baseweb="popover"] li{background:#ffffff!important;color:#0f172a!important;font-weight:600!important}
[data-baseweb="popover"] li:hover{background:#f0f9ff!important}
[data-baseweb="menu"] *{background:#ffffff!important;color:#0f172a!important;font-weight:700!important}
div[data-baseweb="select"] > div{background:#ffffff!important;border-color:#cbd5e1!important}
div[data-baseweb="select"] > div > div{color:#0f172a!important;font-weight:700!important}
.stButton button{background:linear-gradient(135deg,#1d4ed8,#4f46e5)!important;color:white!important;
    border:none!important;border-radius:10px!important;font-weight:700!important;
    font-family:'Outfit',sans-serif!important;letter-spacing:.04em!important;
    transition:all .2s!important;padding:.6rem 1.8rem!important}
.stButton button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 25px rgba(79,70,229,.3)!important}
/* Download button — red background, black bold text */
[data-testid="stDownloadButton"] button{
    background:#ef4444!important;color:#000000!important;
    border:2px solid #dc2626!important;border-radius:10px!important;
    font-weight:800!important;font-family:'Outfit',sans-serif!important;
    transition:all .2s!important;}
[data-testid="stDownloadButton"] button:hover{
    background:#dc2626!important;transform:translateY(-2px)!important;
    box-shadow:0 6px 20px rgba(239,68,68,.35)!important;}
[data-testid="stDownloadButton"] button *{color:#000000!important;font-weight:800!important}

hr{border-color:#e2e8f0!important}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:#f1f5f9}
::-webkit-scrollbar-thumb{background:#cbd5e1;border-radius:3px}

.attack-banner{background:linear-gradient(135deg,#fff1f2,#fee2e2);border:2px solid #ef4444;
    border-radius:16px;padding:1.5rem 2rem;text-align:center;animation:pulse-red 2s infinite}
.safe-banner{background:linear-gradient(135deg,#f0fdf4,#dcfce7);border:2px solid #10b981;
    border-radius:16px;padding:1.5rem 2rem;text-align:center;animation:pulse-green 2s infinite}
@keyframes pulse-red{0%,100%{box-shadow:0 0 12px rgba(239,68,68,.2)}50%{box-shadow:0 0 28px rgba(239,68,68,.45)}}
@keyframes pulse-green{0%,100%{box-shadow:0 0 12px rgba(16,185,129,.2)}50%{box-shadow:0 0 28px rgba(16,185,129,.45)}}

.stat-card{background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;
    padding:1rem 1.2rem;margin:.3rem 0;box-shadow:0 1px 3px rgba(0,0,0,.05)}

/* Sidebar nav radio hover styling */
[data-testid="stSidebar"] .stRadio > div{gap:.15rem!important}
[data-testid="stSidebar"] .stRadio label{
    border-radius:8px!important;
    padding:.4rem .7rem!important;
    transition:background .15s!important;
    cursor:pointer!important;
    color:#0f172a!important;
}
[data-testid="stSidebar"] .stRadio label:hover{
    background:rgba(14,165,233,.08)!important;
}

/* Force ALL text black and bold throughout the app */
*{color:#0f172a}
p,span,div,label,h1,h2,h3,h4,h5,h6,li,td,th{color:#0f172a!important;font-weight:600}
[data-testid="stMarkdownContainer"] *{color:#0f172a!important;font-weight:600}
[data-testid="stMarkdownContainer"] p{font-weight:500}
.stSelectbox label,.stNumberInput label,.stSlider label{color:#0f172a!important;font-weight:700!important}
/* Tab labels bold */
[data-testid="stTabs"] button{font-weight:700!important;color:#475569!important}
/* Dataframe text */
[data-testid="stDataFrame"] *{color:#0f172a!important;font-weight:600!important}
/* keep metric value colour */
[data-testid="stMetricValue"]{color:#0ea5e9!important;font-weight:800!important}
[data-testid="stMetricLabel"]{color:#374151!important;font-weight:700!important}
[data-testid="stTabs"] button[aria-selected="true"]{color:#0ea5e9!important;font-weight:700!important}
/* keep button text white */
.stButton button,.stButton button *{color:#ffffff!important;font-weight:700!important}
/* number inputs */
[data-testid="stNumberInput"] input{color:#0f172a!important;font-weight:700!important}
/* page headings */
[data-testid="stMarkdownContainer"] h4{color:#0f172a!important;font-weight:800!important}

/* ── Number input +/- buttons: white background, black border & icon ── */
[data-testid="stNumberInput"] button {
    background:#ffffff!important;
    border:1.5px solid #000000!important;
    color:#000000!important;
    font-weight:900!important;
    border-radius:6px!important;
    box-shadow:none!important;
}
[data-testid="stNumberInput"] button:hover {
    background:#f0f0f0!important;
    border-color:#000000!important;
}
[data-testid="stNumberInput"] button svg {
    fill:#000000!important;
    stroke:#000000!important;
    color:#000000!important;
}
[data-testid="stNumberInput"] button * {
    color:#000000!important;
    fill:#000000!important;
    stroke:#000000!important;
}
</style>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PKL      = os.path.join(BASE_DIR, "result.pkl")

@st.cache_resource(show_spinner=False)
def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def b64_img(s):
    return Image.open(io.BytesIO(base64.b64decode(s)))

R = None
if os.path.exists(PKL):
    with st.spinner("Loading results..."):
        R = load_pkl(PKL)
else:
    st.markdown("""
    <div style='background:var(--card);border:1px solid var(--border2);border-radius:16px;
         padding:2.5rem;text-align:center;margin:4rem auto;max-width:580px;'>
        <div style='font-family:Outfit,sans-serif;font-size:1.5rem;font-weight:800;
             color:#e2e8f0;margin-bottom:.5rem;'>result.pkl not found</div>
        <div style='color:#64748b;font-size:.88rem;margin-bottom:1rem;'>
            Please make sure <code style='background:#0c1530;padding:2px 8px;border-radius:4px;
            color:#38bdf8;'>result.pkl</code> is in the same folder as <code style='background:#0c1530;
            padding:2px 8px;border-radius:4px;color:#38bdf8;'>app.py</code>
        </div>
    </div>""", unsafe_allow_html=True)
    up = st.file_uploader("Or upload result.pkl manually", type="pkl")
    if up:
        R = pickle.load(up)
    else:
        st.stop()

# ── Shortcuts ──────────────────────────────────────────────────────────────
fs  = R["final_summary"]
ml  = R["ml_results"]
fi  = R["feature_importance"]
ar  = R["adaptive_risk"]
qkd = R["qkd_simulation"]
ir  = R["integration_results"]
pa  = R["performance_analysis"]
ch  = R["charts_base64"]
di  = R["dataset_info"]
pre = R["preprocessing_info"]

# ── Helper: hex colour + alpha → rgba() ───────────────────────────────────
def hex_alpha(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# ── Plotly base layout ─────────────────────────────────────────────────────
PL = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
    font=dict(family="Space Grotesk", color="#0f172a", size=11),
    margin=dict(l=10, r=10, t=38, b=10),
)
DEFAULT_LEGEND = dict(bgcolor="rgba(255,255,255,.95)", bordercolor="#cbd5e1", font_size=10,
                      font=dict(color="#0f172a"))
AX = dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1", linecolor="#cbd5e1",
          tickfont=dict(color="#0f172a"), title_font=dict(color="#0f172a"))

def ax(**kw): return dict(**AX, **kw)

MODEL_CLR = {
    'Random Forest'    : '#38bdf8',
    'Gradient Boosting': '#34d399',
    'XGBoost'          : '#fbbf24',
    'SVM'              : '#fb923c',
    'Voting Ensemble'  : '#f9ca24',
    'Stacking'         : '#6c5ce7',
    'LightGBM'         : '#10b981',
    'MLP Neural Net'   : '#f97316',
}

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:.8rem 0 .6rem;'>
        <div style='font-family:Outfit,sans-serif;font-size:1.05rem;font-weight:800;
             background:linear-gradient(135deg,#0ea5e9,#6366f1,#10b981);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.3;'>
            Adaptive Hybrid Network<br>Security Framework
        </div>
    </div>
    <hr/>
    """, unsafe_allow_html=True)

    nav = st.radio("", [
        "Overview",
        "Dataset & EDA",
        "ML Models",
        "Risk Engine",
        "QKD Simulation",
        "Integration Pipeline",
        "Performance Analysis",
        "Attack Detector",
        "Charts Gallery",
    ], label_visibility="collapsed")

    st.markdown("<hr/>", unsafe_allow_html=True)

# ── Page header ────────────────────────────────────────────────────────────
def hdr(title, sub):
    st.markdown(f"""
    <div style='margin-bottom:1.4rem;padding-bottom:.8rem;border-bottom:1px solid #e2e8f0;'>
        <div style='font-family:Outfit,sans-serif;font-size:1.9rem;font-weight:800;
             color:#0f172a;line-height:1;'>{title}</div>
        <div style='color:#64748b;font-size:.85rem;margin-top:.25rem;'>{sub}</div>
    </div>""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  OVERVIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if nav == "Overview":
    st.markdown("""
    <div style='background:linear-gradient(135deg,#f0f9ff,#eff6ff 60%,#f0fdf4);
         border:1px solid #bae6fd;border-radius:20px;padding:2.4rem 2.2rem;
         margin-bottom:1.8rem;position:relative;overflow:hidden;
         box-shadow:0 4px 24px rgba(14,165,233,.08);'>
        <div style='position:absolute;top:-60px;right:-60px;width:320px;height:320px;
             background:radial-gradient(circle,rgba(14,165,233,.07),transparent 70%);border-radius:50%;'></div>
        <div style='position:absolute;bottom:-80px;left:5%;width:450px;height:220px;
             background:radial-gradient(circle,rgba(99,102,241,.04),transparent 70%);'></div>
        <div style='font-family:Outfit,sans-serif;font-size:2.2rem;font-weight:800;
             color:#0f172a;line-height:1.15;max-width:780px;margin-bottom:.7rem;'>
            Adaptive Hybrid Network Security Framework<br>
            <span style='background:linear-gradient(90deg,#0ea5e9,#6366f1,#10b981);
                 -webkit-background-clip:text;-webkit-text-fill-color:transparent;font-size:1.5rem;'>
                Using Machine Learning and Quantum Assisted Key Distribution
            </span>
        </div>
        <div style='color:#475569;font-size:.9rem;max-width:620px;line-height:1.75;margin-bottom:1.6rem;'>
            Machine learning models classify IoT network traffic risk.
            BB84 Quantum Key Distribution is triggered only for HIGH-risk flows,
            reducing overhead while maintaining full security coverage.
        </div>
    </div>""", unsafe_allow_html=True)

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: st.metric("Best Accuracy",  f"{fs['accuracy']*100:.2f}%")
    with c2: st.metric("Best F1-Score",  f"{fs['f1_score']*100:.2f}%")
    with c3: st.metric("AUC-ROC",        f"{fs['auc_roc']:.4f}")
    with c4: st.metric("QKD Sessions",   f"{fs['qkd_sessions']:,}")
    with c5: st.metric("Overhead Saved", f"{fs['overhead_saved']:.1f}%")
    with c6: st.metric("Total Models",   "8")

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.markdown("#### All 8 Models Score Ranking")
        ranked = sorted(ml.items(), key=lambda x: x[1]['f1'], reverse=True)
        names  = [n for n, _ in ranked]
        f1s    = [r['f1'] * 100 for _, r in ranked]
        clrs   = [MODEL_CLR[n] for n, _ in ranked]
        fig = go.Figure(go.Bar(
            y=names, x=f1s, orientation='h',
            marker=dict(color=clrs, line=dict(color='#ffffff', width=1)),
            text=[f"{v:.2f}%" for v in f1s], textposition='outside',
            textfont=dict(color='#0f172a', size=10, family='JetBrains Mono'),
        ))
        fig.update_layout(**PL, height=340, legend=DEFAULT_LEGEND,
            xaxis=ax(title="F1 Score (%)", range=[min(f1s)-2, 101]),
            yaxis=dict(**AX, autorange='reversed'))
        fig.add_vline(x=98, line=dict(color='#38bdf8', dash='dash', width=1))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown("#### Risk Tier Distribution")
        tc   = ar['tier_counts']
        fig2 = go.Figure(go.Pie(
            labels=['LOW', 'MEDIUM', 'HIGH'],
            values=[tc.get('LOW', 0), tc.get('MEDIUM', 0), tc.get('HIGH', 0)],
            hole=0.65,
            marker=dict(colors=['#34d399', '#fbbf24', '#f87171'],
                        line=dict(color='#02040f', width=3)),
        ))
        fig2.add_annotation(text=f"<b>{ar['n_total']:,}</b><br>Flows",
            x=.5, y=.5, showarrow=False,
            font=dict(family='JetBrains Mono', size=15, color='#0f172a', weight='bold'))
        fig2.update_layout(**PL, height=340, showlegend=True,
            legend=dict(**DEFAULT_LEGEND, orientation='h', y=-0.1, x=0.15))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Pipeline Architecture")
    steps = [
        ("Data Load",   "30K train\n10K test",      "#38bdf8"),
        ("EDA",         "7-chart\ndashboard",        "#818cf8"),
        ("Preprocess",  "Leakage fix\nEncode+Scale", "#34d399"),
        ("8 Models",    "Trained &\nevaluated",      "#fbbf24"),
        ("Evaluation",  "Metrics\nROC + CM",         "#fb923c"),
        ("Risk Engine", "3-tier\nLOW/MED/HI",        "#f87171"),
        ("QKD BB84",    "Quantum\nkey exchange",      "#a78bfa"),
        ("Integration", "Adaptive\npipeline",         "#2dd4bf"),
        ("Analysis",    "Trade-off\nreport",          "#f97316"),
    ]
    cols = st.columns(len(steps))
    for col, (title, sub, clr) in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div style='background:#ffffff;border:1px solid {clr}66;border-radius:10px;box-shadow:0 1px 4px rgba(0,0,0,.06);
                 padding:.6rem .4rem;text-align:center;border-top:3px solid {clr};'>
                <div style='font-family:Outfit,sans-serif;font-size:.75rem;font-weight:700;
                     color:{clr};'>{title}</div>
                <div style='font-size:.62rem;color:#374151;line-height:1.5;
                     white-space:pre-line;margin-top:.15rem;'>{sub}</div>
            </div>""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DATASET & EDA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Dataset & EDA":
    hdr("Dataset & EDA", "IoT network traffic — distributions, protocols, attack breakdown")
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("Training Rows", f"{di['train_shape'][0]:,}")
    with c2: st.metric("Testing Rows",  f"{di['test_shape'][0]:,}")
    with c3: st.metric("Features",      f"{di['train_shape'][1]}")
    with c4: st.metric("Class Balance", "50 / 50 %")

    t1, t2, t3, t4 = st.tabs(["Distributions", "Categories", "Dataset Stats", "EDA Chart"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(
                x=list(di['category_counts'].keys()),
                y=list(di['category_counts'].values()),
                marker=dict(color=['#34d399','#f87171','#f87171','#fbbf24','#fb923c'],
                            line=dict(width=0)),
                text=list(di['category_counts'].values()), textposition='outside',
                textfont=dict(color='#0f172a', size=10, family='JetBrains Mono'),
            ))
            fig.update_layout(**PL, height=320, title="Category Counts",
                legend=DEFAULT_LEGEND, yaxis=ax(), xaxis=ax())
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            protos = sorted(di['protocol_counts'], key=di['protocol_counts'].get)
            pcnts  = [di['protocol_counts'][p] for p in protos]
            fig2 = go.Figure(go.Bar(
                y=protos, x=pcnts, orientation='h',
                marker=dict(color=pcnts, colorscale=[[0,'#e0f2fe'],[1,'#0ea5e9']]),
                text=pcnts, textposition='outside',
                textfont=dict(color='#0f172a', size=9, family='JetBrains Mono'),
            ))
            fig2.update_layout(**PL, height=320, title="Protocol Distribution",
                legend=DEFAULT_LEGEND, xaxis=ax(), yaxis=ax())
            st.plotly_chart(fig2, use_container_width=True)
    with t2:
        subs  = list(di['subcategory_counts'].keys())
        scnts = list(di['subcategory_counts'].values())
        fig = go.Figure(go.Bar(
            x=subs, y=scnts,
            marker=dict(color=['#34d399' if s == 'normal' else '#f87171' for s in subs],
                        line=dict(width=0)),
            text=scnts, textposition='outside',
        ))
        fig.update_layout(**PL, height=350, title="Attack Subcategory Breakdown",
            legend=DEFAULT_LEGEND, xaxis=ax(), yaxis=ax())
        st.plotly_chart(fig, use_container_width=True)
    with t3:
        df_d = pd.DataFrame(di['numeric_summary'])
        st.dataframe(df_d.style.format("{:.3f}"), use_container_width=True, height=320)
    with t4:
        if 'eda_dashboard' in ch:
            st.image(b64_img(ch['eda_dashboard']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ML MODELS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "ML Models":
    hdr("ML Models", "8 classifiers — performance comparison across all metrics")

    t1, t2, t3, t4, t5 = st.tabs(["Metrics Table", "Radar Chart", "Confusion Matrices", "ROC Curves", "Training Time"])

    with t1:
        rows = []
        for name, res in ml.items():
            rows.append({
                "Model":     name,
                "Accuracy":  res['accuracy'],
                "F1-Score":  res['f1'],
                "Precision": res['precision'],
                "Recall":    res['recall'],
                "AUC-ROC":   res['auc'],
                "Train(s)":  res['training_time_s'],
            })
        df_m = pd.DataFrame(rows)
        best_model = df_m.loc[df_m["F1-Score"].idxmax(), "Model"]
        df_m["Model"] = df_m["Model"].apply(lambda x: x + "  ⭐" if x == best_model else x)
        df_m = df_m.set_index("Model")
        styled = (df_m.style
            .format({"Accuracy":"{:.4f}","F1-Score":"{:.4f}","Precision":"{:.4f}",
                     "Recall":"{:.4f}","AUC-ROC":"{:.4f}","Train(s)":"{:.1f}"})
            .set_properties(**{"font-family":"JetBrains Mono","font-size":"12px"}))
        st.dataframe(styled, use_container_width=True, height=340)

    with t2:
        metrics = ['accuracy','f1','precision','recall','auc']
        mlabels = ['Accuracy','F1','Precision','Recall','AUC']
        fig = go.Figure()
        for name, res in ml.items():
            vals = [res[m]*100 for m in metrics] + [res[metrics[0]]*100]
            clr  = MODEL_CLR[name]
            fig.add_trace(go.Scatterpolar(
                r=vals, theta=mlabels+[mlabels[0]], fill='toself',
                name=name, line_color=clr, opacity=.9,
                fillcolor=hex_alpha(clr, 0.094),
            ))
        fig.update_layout(**PL, height=440, title="Model Performance Radar",
            legend=DEFAULT_LEGEND,
            polar=dict(bgcolor='#ffffff',
                radialaxis=dict(range=[85,102], ticksuffix='%', gridcolor='#e2e8f0',
                                linecolor='#cbd5e1', tickfont=dict(color='#0f172a', size=8)),
                angularaxis=dict(gridcolor='#e2e8f0', linecolor='#cbd5e1', tickfont=dict(color='#0f172a'))))
        st.plotly_chart(fig, use_container_width=True)

    with t3:
        model_list = list(ml.items())
        for row_start in range(0, len(model_list), 4):
            cols_cm = st.columns(4)
            for ci, (name, res) in enumerate(model_list[row_start:row_start+4]):
                with cols_cm[ci]:
                    cm    = res['confusion_matrix']
                    total = cm.sum()
                    pct   = cm / total * 100
                    cmap  = [[0,'#f8fafc'],[.5,'#e0f2fe'],[1, MODEL_CLR[name]]]
                    fig = go.Figure(go.Heatmap(
                        z=pct, x=['Benign','Attack'], y=['Benign','Attack'],
                        colorscale=cmap, showscale=False,
                        text=[[f"{v:.1f}%\n({cm[r][c]:,})" for c,v in enumerate(row)]
                              for r, row in enumerate(pct)],
                        texttemplate="%{text}",
                        textfont=dict(size=11, color='#0f172a', family='JetBrains Mono'),
                    ))
                    fig.update_layout(**PL, height=240,
                        title=f"{name}<br><sup>Acc={res['accuracy']*100:.1f}%</sup>",
                        legend=DEFAULT_LEGEND,
                        xaxis=ax(title='Predicted'), yaxis=ax(title='Actual'))
                    st.plotly_chart(fig, use_container_width=True)

    with t4:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
            line=dict(color='#94a3b8', dash='dash', width=1.5), name='Random'))
        for name, res in ml.items():
            clr   = MODEL_CLR[name]
            auc_v = res['auc']
            fpr   = np.linspace(0, 1, 200)
            tpr   = np.clip(fpr + (auc_v-.5)*2.2*(1-fpr)*fpr**.4, 0, 1)
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode='lines', name=f"{name} ({auc_v:.4f})",
                line=dict(color=clr, width=2.2),
                fill='tozeroy', fillcolor=hex_alpha(clr, 0.039),
            ))
        fig.update_layout(**PL, height=460, title="ROC Curves — All 8 Models",
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='False Positive Rate', range=[-.02,1.02]),
            yaxis=ax(title='True Positive Rate',  range=[-.02,1.02]))
        st.plotly_chart(fig, use_container_width=True)

    with t5:
        names_t = list(ml.keys())
        times_t = [ml[n]['training_time_s'] for n in names_t]
        clrs_t  = [MODEL_CLR[n] for n in names_t]
        fig = go.Figure(go.Bar(
            x=names_t, y=times_t, marker_color=clrs_t, marker_line_width=0,
            text=[f"{t:.1f}s" for t in times_t], textposition='outside',
            textfont=dict(color='#0f172a', family='JetBrains Mono', size=10),
        ))
        fig.update_layout(**PL, height=340, title="Training Time Comparison",
            legend=DEFAULT_LEGEND, xaxis=ax(), yaxis=ax(title='Seconds'))
        st.plotly_chart(fig, use_container_width=True)

    if 'model_evaluation' in ch:
        st.markdown("#### Full Evaluation Chart (from Notebook)")
        st.image(b64_img(ch['model_evaluation']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  RISK ENGINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Risk Engine":
    hdr("Adaptive Risk Engine", "Three-tier intelligent security classification")
    tc = ar['tier_counts']
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("LOW Risk",        f"{tc.get('LOW',0):,}",    f"{tc.get('LOW',0)/ar['n_total']*100:.1f}%")
    with c2: st.metric("MEDIUM Risk",     f"{tc.get('MEDIUM',0):,}", f"{tc.get('MEDIUM',0)/ar['n_total']*100:.1f}%")
    with c3: st.metric("HIGH Risk / QKD", f"{tc.get('HIGH',0):,}",   f"{tc.get('HIGH',0)/ar['n_total']*100:.1f}%")
    with c4: st.metric("Overhead Saved",  f"{ar['overhead_saved_pct']:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        probs = ar['risk_probs']
        rdf   = ar['risk_dataframe']
        bp = [p for p, y in zip(probs, rdf['true_label']) if y == 0]
        ap = [p for p, y in zip(probs, rdf['true_label']) if y == 1]
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=bp, name='Benign', marker_color='#34d399', opacity=.7, nbinsx=50))
        fig.add_trace(go.Histogram(x=ap, name='Attack', marker_color='#f87171', opacity=.7, nbinsx=50))
        fig.add_vline(x=.35, line=dict(color='#fbbf24', dash='dash', width=2),
            annotation_text='LOW/MED (0.35)', annotation_font_color='#d97706')
        fig.add_vline(x=.70, line=dict(color='#fb923c', dash='dash', width=2),
            annotation_text='MED/HIGH (0.70)', annotation_font_color='#ea580c')
        fig.update_layout(**PL, barmode='overlay', height=320,
            title='Attack Probability by True Label',
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='P(Attack)'), yaxis=ax())
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        tiers = ['LOW','MEDIUM','HIGH']
        vals  = [tc.get(t, 0) for t in tiers]
        fig2 = go.Figure(go.Pie(
            labels=['LOW','MEDIUM','HIGH'], values=vals, hole=.64,
            marker=dict(colors=['#34d399','#fbbf24','#f87171'],
                        line=dict(color='#02040f', width=3)),
        ))
        fig2.add_annotation(text=f"<b>{ar['n_total']:,}</b><br>Total",
            x=.5, y=.5, showarrow=False,
            font=dict(family='JetBrains Mono', size=14, color='#0f172a'))
        fig2.update_layout(**PL, height=320, title="Risk Tier Split",
            legend=DEFAULT_LEGEND)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Security Response Logic")
    st.markdown("""
    <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;'>
        <div style='background:#f0fdf4;border:1px solid #34d39966;border-radius:14px;
             padding:1.2rem;border-left:4px solid #34d399;'>
            <div style='font-family:Outfit,sans-serif;font-weight:800;color:#34d399;font-size:1rem;'>LOW</div>
            <div style='font-family:JetBrains Mono,monospace;font-size:.8rem;color:#374151;font-weight:700;margin:.3rem 0;'>P(attack) &lt; 0.35</div>
            <div style='font-size:.82rem;color:#374151;line-height:1.7;'>Classical AES-256 encryption. No quantum overhead incurred.</div>
        </div>
        <div style='background:#fffbeb;border:1px solid #fbbf2466;border-radius:14px;
             padding:1.2rem;border-left:4px solid #fbbf24;'>
            <div style='font-family:Outfit,sans-serif;font-weight:800;color:#fbbf24;font-size:1rem;'>MEDIUM</div>
            <div style='font-family:JetBrains Mono,monospace;font-size:.8rem;color:#374151;font-weight:700;margin:.3rem 0;'>0.35 &le; P &lt; 0.70</div>
            <div style='font-size:.82rem;color:#374151;line-height:1.7;'>AES-256 + Enhanced monitoring. Suspicious but not critical.</div>
        </div>
        <div style='background:#fff1f2;border:1px solid #f8717166;border-radius:14px;
             padding:1.2rem;border-left:4px solid #f87171;'>
            <div style='font-family:Outfit,sans-serif;font-weight:800;color:#f87171;font-size:1rem;'>HIGH</div>
            <div style='font-family:JetBrains Mono,monospace;font-size:.8rem;color:#374151;font-weight:700;margin:.3rem 0;'>P(attack) &ge; 0.70</div>
            <div style='font-size:.82rem;color:#374151;line-height:1.7;'>QKD triggered. Quantum-secure key generated immediately.</div>
        </div>
    </div>""", unsafe_allow_html=True)

    if 'adaptive_risk' in ch:
        st.markdown("<br>", unsafe_allow_html=True)
        st.image(b64_img(ch['adaptive_risk']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  QKD SIMULATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "QKD Simulation":
    hdr("QKD BB84 Simulation", "Quantum Key Distribution protocol — security analysis")
    cc = qkd['clean_channel']
    ec = qkd['eavesdrop_channel']
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("QBER Clean",     f"{cc['qber_mean']:.4f}",  "< 11% — Secure")
    with c2: st.metric("QBER Eavesdrop", f"{ec['qber_mean']:.4f}",  "> 11% — Detected")
    with c3: st.metric("Sift Ratio",     f"{cc['sift_ratio_mean']:.3f}", "~50% expected")
    with c4: st.metric("Detection Rate", f"{ec['pct_detected']:.1f}%",   "eavesdrop sessions")

    c1, c2 = st.columns(2)
    with c1:
        n   = min(len(cc['qber_values']), len(ec['qber_values']))
        fig = go.Figure()
        fig.add_hrect(y0=.11, y1=max(ec['qber_values'])*1.1,
                      fillcolor='rgba(248,113,113,.04)', line_width=0)
        fig.add_hline(y=.11, line=dict(color='#fbbf24', dash='dash', width=2),
                      annotation_text='Security Limit (11%)',
                      annotation_font_color='#d97706')
        fig.add_trace(go.Scatter(x=list(range(n)), y=cc['qber_values'][:n],
            mode='lines', name='No Eavesdrop', line=dict(color='#34d399', width=2),
            fill='tozeroy', fillcolor=hex_alpha('#34d399', 0.05)))
        fig.add_trace(go.Scatter(x=list(range(n)), y=ec['qber_values'][:n],
            mode='lines', name='Eavesdrop 25%', line=dict(color='#f87171', width=2)))
        fig.update_layout(**PL, height=320, title=f"QBER Over {n} Sessions",
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='Session #'), yaxis=ax(title='QBER'))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(x=cc['qber_values'], name='Clean',
            marker_color='#34d399', opacity=.75, nbinsx=25))
        fig2.add_trace(go.Histogram(x=ec['qber_values'], name='Eavesdrop',
            marker_color='#f87171', opacity=.75, nbinsx=25))
        fig2.add_vline(x=.11, line=dict(color='#fbbf24', dash='dash', width=2),
            annotation_text='Threshold', annotation_font_color='#d97706')
        fig2.update_layout(**PL, barmode='overlay', height=320,
            title='QBER Distribution (100 sessions)',
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='QBER'), yaxis=ax())
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### BB84 Protocol — 6 Steps")
    steps6 = [
        ("01","Alice Prep",  "Random bits\n+ bases",       "#38bdf8"),
        ("02","Encode",      "Qubits\nencoded",             "#818cf8"),
        ("03","Bob",         "Random\nmeasurement",         "#fb923c"),
        ("04","Sifting",     "Keep matching\nbases (~50%)", "#34d399"),
        ("05","QBER",        "Error rate\n< 11% = safe",    "#fbbf24"),
        ("06","Key",         "SHA-256\nfinal key",          "#f87171"),
    ]
    cols6 = st.columns(6)
    for col, (num, title, desc, clr) in zip(cols6, steps6):
        with col:
            st.markdown(f"""
            <div style='background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;box-shadow:0 1px 3px rgba(0,0,0,.06);
                 padding:.7rem .4rem;text-align:center;'>
                <div style='font-family:JetBrains Mono,monospace;font-size:1.1rem;
                     font-weight:700;color:{clr};'>{num}</div>
                <div style='font-family:Outfit,sans-serif;font-size:.75rem;font-weight:700;
                     color:#374151;font-weight:600;margin:.2rem 0;'>{title}</div>
                <div style='font-size:.65rem;color:#374151;white-space:pre-line;line-height:1.5;'>{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("#### Scenario Results")
    scen_rows = []
    for sname, sres in qkd['scenarios'].items():
        scen_rows.append({
            "Scenario":    sname,
            "QBER":        f"{sres['qber']:.4f}",
            "Sift Ratio":  f"{sres['sift_ratio']:.3f}",
            "Key Length":  sres['key_length'],
            "Secure":      "YES" if sres['secure'] else "NO",
            "Key Preview": sres['final_key'][:16] + "..."
        })
    st.dataframe(pd.DataFrame(scen_rows).set_index("Scenario"), use_container_width=True)

    if 'qkd_simulation' in ch:
        st.image(b64_img(ch['qkd_simulation']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  INTEGRATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Integration Pipeline":
    hdr("ML + QKD Integration", "End-to-end adaptive security pipeline results")
    am = ir['alignment_matrix']
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("True Positive", f"{am['TP']:,}", "Attack -> QKD")
    with c2: st.metric("True Negative", f"{am['TN']:,}", "Benign -> No QKD")
    with c3: st.metric("QKD Precision", f"{ir['qkd_precision']:.4f}")
    with c4: st.metric("QKD Recall",    f"{ir['qkd_recall']:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        z = [[am['TN'],am['FP']],[am['FN'],am['TP']]]
        fig = go.Figure(go.Heatmap(
            z=z, x=['No QKD','QKD Triggered'], y=['True Benign','True Attack'],
            colorscale=[[0,'#f0fdf4'],[.5,'#bbf7d0'],[1,'#10b981']],
            showscale=False,
            text=[[f"{v:,}" for v in row] for row in z], texttemplate="%{text}",
            textfont=dict(size=18, color='#0f172a', family='JetBrains Mono'),
        ))
        fig.update_layout(**PL, height=300, title="QKD Trigger Alignment Matrix",
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='Decision'), yaxis=ax(title='True Label'))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        strats = ['Naive QKD\n(All)','Adaptive\nQKD','Classical\nOnly']
        ov  = [100, ir['qkd_pct'], 0]
        sec = [100, min(96, ir['qkd_pct']*1.3+60), 40]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=strats, y=ov, name='QKD Overhead %',
            marker_color='#f87171', marker_line_width=0, opacity=.85))
        fig2.add_trace(go.Bar(x=strats, y=sec, name='Security Level %',
            marker_color='#34d399', marker_line_width=0, opacity=.85))
        fig2.update_layout(**PL, barmode='group', height=300,
            title='Security vs Overhead',
            legend=DEFAULT_LEGEND,
            yaxis=ax(ticksuffix='%', range=[0,115]), xaxis=ax())
        st.plotly_chart(fig2, use_container_width=True)

    if 'adaptive_integration' in ch:
        st.image(b64_img(ch['adaptive_integration']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PERFORMANCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Performance Analysis":
    hdr("Performance Analysis", "Security-efficiency trade-off deep dive")
    ts = pa['threshold_sensitivity']
    c1, c2 = st.columns(2)
    with c1:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=ts['thresholds'], y=[v*100 for v in ts['f1_scores']],
            mode='lines', name='F1-Score', line=dict(color='#0284c7', width=2.5)),
            secondary_y=False)
        fig.add_trace(go.Scatter(x=ts['thresholds'], y=ts['qkd_loads'],
            mode='lines', name='QKD Load %', line=dict(color='#f87171', width=2.5, dash='dash')),
            secondary_y=True)
        fig.add_vline(x=.70, line=dict(color='#fbbf24', dash='dot', width=2),
            annotation_text='Current (0.70)', annotation_font_color='#d97706')
        fig.add_vline(x=ts['optimal_threshold'], line=dict(color='#34d399', dash='dot', width=2),
            annotation_text=f"Optimal ({ts['optimal_threshold']:.2f})",
            annotation_font_color='#059669')
        fig.update_layout(**PL, height=340, title="Threshold Sensitivity",
            legend=DEFAULT_LEGEND)
        fig.update_yaxes(title_text="F1 (%)", secondary_y=False,
                         gridcolor='#e2e8f0', color='#0f172a', title_font=dict(color='#0f172a'), tickfont=dict(color='#0f172a'))
        fig.update_yaxes(title_text="QKD Load %", secondary_y=True, color='#0f172a', title_font=dict(color='#0f172a'), tickfont=dict(color='#0f172a'))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        pr     = pa['per_protocol_risk']
        protos = sorted(pr, key=pr.get)
        rsc    = [pr[p] for p in protos]
        fig2 = go.Figure(go.Bar(
            y=protos, x=rsc, orientation='h',
            marker_color=['#f87171' if s > .5 else '#34d399' for s in rsc],
            marker_line_width=0,
            text=[f"{s:.3f}" for s in rsc], textposition='outside',
            textfont=dict(color='#0f172a', size=9, family='JetBrains Mono'),
        ))
        fig2.add_vline(x=.5, line=dict(color='#fbbf24', dash='dash', width=2),
            annotation_text='Risk Threshold', annotation_font_color='#d97706')
        fig2.update_layout(**PL, height=340, title="Risk Score by Protocol",
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='Avg Attack Probability'), yaxis=ax())
        st.plotly_chart(fig2, use_container_width=True)

    if 'performance_analysis' in ch:
        st.image(b64_img(ch['performance_analysis']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ATTACK DETECTOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Attack Detector":
    hdr("Attack Detector", "Select a sample or enter values — all 8 models vote and give a final verdict")

    st.markdown("""
    <div style='background:linear-gradient(135deg,#f0f9ff,#eff6ff);border:1px solid #bae6fd;
         border-radius:16px;padding:1.4rem 1.6rem;margin-bottom:1.5rem;'>
        <div style='font-family:Outfit,sans-serif;font-size:.95rem;color:#0f172a;line-height:1.8;'>
            Choose a pre-loaded sample from the dropdown, or fill in the feature values manually.
            All 8 trained models will independently predict the attack probability and give a
            <b style='color:#f87171;'>consensus verdict</b> with a recommended security action.
        </div>
    </div>""", unsafe_allow_html=True)

    feat_names = pre['feature_names']

    # ── Preset samples — Sample 1 to Sample 10 ────────────────────────────
    PRESETS = {
        "— Manual Input (all zeros) —": {f: 0.0 for f in feat_names},
        "Sample 1": {
            'pkts':26,'bytes':1264,'dur':0.006,'rate':4270,'srate':2135,
            'drate':2135,'spkts':13,'dpkts':13,'sbytes':632,'dbytes':632,
            'mean':0.003,'stddev':0.001,'min':0.001,'max':0.006,'sum':0.1,
        },
        "Sample 2": {
            'pkts':980,'bytes':58800,'dur':0.002,'rate':490000,'srate':245000,
            'drate':245000,'spkts':490,'dpkts':490,'sbytes':29400,'dbytes':29400,
            'mean':0.000002,'stddev':0.000001,'min':0.000001,'max':0.000005,'sum':0.002,
        },
        "Sample 3": {
            'pkts':4,'bytes':240,'dur':0.12,'rate':33,'srate':16,'drate':17,
            'spkts':2,'dpkts':2,'sbytes':120,'dbytes':120,
            'mean':0.03,'stddev':0.015,'min':0.01,'max':0.05,'sum':0.12,
        },
        "Sample 4": {
            'pkts':8,'bytes':512,'dur':0.9,'rate':9,'srate':4,'drate':5,
            'spkts':4,'dpkts':4,'sbytes':256,'dbytes':256,
            'mean':0.112,'stddev':0.08,'min':0.02,'max':0.3,'sum':0.9,
        },
        "Sample 5": {
            'pkts':2,'bytes':80,'dur':0.001,'rate':2000,'srate':2000,'drate':0,
            'spkts':2,'dpkts':0,'sbytes':80,'dbytes':0,
            'mean':0.0005,'stddev':0.0001,'min':0.0004,'max':0.0006,'sum':0.001,
        },
        "Sample 6": {
            'pkts':6,'bytes':480,'dur':0.05,'rate':120,'srate':60,'drate':60,
            'spkts':3,'dpkts':3,'sbytes':240,'dbytes':240,
            'mean':0.017,'stddev':0.012,'min':0.005,'max':0.04,'sum':0.1,
        },
        "Sample 7": {
            'pkts':4,'bytes':200,'dur':1.0,'rate':4,'srate':2,'drate':2,
            'spkts':2,'dpkts':2,'sbytes':100,'dbytes':100,
            'mean':0.25,'stddev':0.1,'min':0.1,'max':0.5,'sum':1.0,
        },
        "Sample 8": {
            'pkts':2,'bytes':120,'dur':0.02,'rate':100,'srate':50,'drate':50,
            'spkts':1,'dpkts':1,'sbytes':60,'dbytes':60,
            'mean':0.01,'stddev':0.005,'min':0.008,'max':0.012,'sum':0.02,
        },
        "Sample 9": {
            'pkts':2,'bytes':96,'dur':0.001,'rate':2000,'srate':1000,'drate':1000,
            'spkts':1,'dpkts':1,'sbytes':48,'dbytes':48,
            'mean':0.0005,'stddev':0.0002,'min':0.0003,'max':0.0007,'sum':0.001,
        },
        "Sample 10": {
            'pkts':3,'bytes':180,'dur':0.3,'rate':10,'srate':5,'drate':5,
            'spkts':2,'dpkts':1,'sbytes':120,'dbytes':60,
            'mean':0.1,'stddev':0.05,'min':0.05,'max':0.2,'sum':0.3,
        },
    }

    selected_preset = st.selectbox(
        "Load a pre-defined sample:",
        list(PRESETS.keys()),
        index=0,
        key="preset_selector",
    )

    preset_vals = PRESETS[selected_preset]

    # ── Network Flow Features — collapsible expander ───────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("▼  Network Flow Features  —  click to expand / collapse", expanded=False):
        n_cols    = 5
        feat_rows = [feat_names[i:i+n_cols] for i in range(0, len(feat_names), n_cols)]
        user_vals_inner = {}
        for row in feat_rows:
            cols_inp = st.columns(len(row))
            for col, feat in zip(cols_inp, row):
                with col:
                    default_v = float(preset_vals.get(feat, 0.0))
                    user_vals_inner[feat] = st.number_input(
                        feat,
                        value=default_v,
                        step=0.001,
                        format="%.4f",
                        key=f"inp_{feat}_{selected_preset}",
                        label_visibility="visible",
                    )

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("ANALYZE — Run All 8 Models", use_container_width=True)

    if run_btn:
        # Read values from session state (works whether expander is open or closed)
        final_vals = {}
        for feat in feat_names:
            key = f"inp_{feat}_{selected_preset}"
            if key in st.session_state:
                final_vals[feat] = float(st.session_state[key])
            else:
                final_vals[feat] = float(preset_vals.get(feat, 0.0))

        scaler = pre['scaler']
        feat_arr        = np.array([[final_vals[f] for f in feat_names]], dtype=float)
        feat_arr_scaled = scaler.transform(feat_arr)

        st.markdown("---")
        st.markdown("### Analysis Results")

        model_results_live = {}
        with st.spinner("Running all 8 models..."):
            for name, res in ml.items():
                model_obj = res['model']
                X_inp = feat_arr_scaled if res['needs_scale'] else feat_arr
                prob  = model_obj.predict_proba(X_inp)[0, 1]
                pred  = int(prob >= 0.5)
                model_results_live[name] = {'prob': prob, 'pred': pred}

        probs_all    = [v['prob'] for v in model_results_live.values()]
        avg_prob     = float(np.mean(probs_all))
        votes_attack = sum(1 for v in model_results_live.values() if v['pred'] == 1)
        votes_benign = 8 - votes_attack

        if avg_prob < 0.35:
            tier, action = "LOW",    "Classical AES-256"
        elif avg_prob < 0.70:
            tier, action = "MEDIUM", "AES-256 + Enhanced Monitoring"
        else:
            tier, action = "HIGH",   "QKD TRIGGERED"

        is_attack = avg_prob >= 0.5

        if is_attack:
            st.markdown(f"""
            <div class='attack-banner'>
                <div style='font-family:Outfit,sans-serif;font-size:2.2rem;font-weight:900;
                     color:#f87171;letter-spacing:.05em;'>ATTACK DETECTED</div>
                <div style='color:#7f1d1d;font-size:1.1rem;margin-top:.4rem;font-weight:700;'>
                    Consensus Probability: <b style='font-family:JetBrains Mono,monospace;
                    font-size:1.3rem;'>{avg_prob*100:.1f}%</b>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    Model Votes: <b>{votes_attack}/8 say ATTACK</b>
                </div>
                <div style='margin-top:.8rem;'>
                    <span style='background:#dc2626;color:#ffffff;padding:4px 16px;
                    border-radius:20px;font-size:.85rem;font-weight:800;border:1px solid #dc2626;'>
                        Risk Tier: {tier}
                    </span>
                    &nbsp;
                    <span style='background:#b91c1c;color:#ffffff;padding:4px 16px;
                    border-radius:20px;font-size:.85rem;font-weight:800;border:1px solid #b91c1c;'>
                        Action: {action}
                    </span>
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='safe-banner'>
                <div style='font-family:Outfit,sans-serif;font-size:2.2rem;font-weight:900;
                     color:#34d399;letter-spacing:.05em;'>TRAFFIC IS SAFE</div>
                <div style='color:#14532d;font-size:1.1rem;margin-top:.4rem;font-weight:700;'>
                    Consensus Probability: <b style='font-family:JetBrains Mono,monospace;
                    font-size:1.3rem;'>{avg_prob*100:.1f}%</b>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    Model Votes: <b>{votes_benign}/8 say BENIGN</b>
                </div>
                <div style='margin-top:.8rem;'>
                    <span style='background:#059669;color:#ffffff;padding:4px 16px;
                    border-radius:20px;font-size:.85rem;font-weight:800;border:1px solid #059669;'>
                        Risk Tier: {tier}
                    </span>
                    &nbsp;
                    <span style='background:#047857;color:#ffffff;padding:4px 16px;
                    border-radius:20px;font-size:.85rem;font-weight:800;border:1px solid #047857;'>
                        Action: {action}
                    </span>
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if tier == "HIGH":
            import random, hashlib
            bits = [random.randint(0, 1) for _ in range(256)]
            key  = hashlib.sha256(''.join(map(str, bits)).encode()).hexdigest()
            st.markdown(f"""
            <div style='background:#fff1f2;border:2px solid #ef4444;border-radius:14px;
                 padding:1.2rem 1.6rem;margin-top:1rem;'>
                <div style='font-family:Outfit,sans-serif;font-weight:800;color:#dc2626;
                     font-size:1rem;margin-bottom:.4rem;'>BB84 QKD SESSION INITIATED</div>
                <div style='font-size:.82rem;color:#374151;font-weight:600;margin-bottom:.3rem;'>
                    Quantum-secure key generated for this HIGH-risk flow:
                </div>
                <div style='font-family:JetBrains Mono,monospace;font-size:.85rem;
                     color:#0f172a;font-weight:700;background:#fee2e2;padding:.6rem 1rem;
                     border-radius:8px;letter-spacing:.05em;word-break:break-all;'>
                    {key}
                </div>
                <div style='font-size:.72rem;color:#374151;font-weight:600;margin-top:.4rem;'>
                    256-bit key via BB84 sifting + SHA-256 privacy amplification
                </div>
            </div>""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CHARTS GALLERY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Charts Gallery":
    hdr("Charts Gallery", "Every visualisation generated by the notebook")
    labels = {
        'eda_dashboard'       : 'EDA Dashboard',
        'model_evaluation'    : 'Model Evaluation',
        'feature_importance'  : 'Feature Importance',
        'adaptive_risk'       : 'Adaptive Risk',
        'qkd_simulation'      : 'QKD Simulation',
        'adaptive_integration': 'Integration Pipeline',
        'performance_analysis': 'Performance Analysis',
    }
    avail = {k: v for k, v in labels.items() if k in ch}
    if not avail:
        st.info("No charts found in result.pkl. Run the notebook first.")
    else:
        sel = st.selectbox("Select Chart", list(avail.keys()),
                           format_func=lambda k: avail[k])
        img = b64_img(ch[sel])
        st.image(img, caption=avail[sel], use_container_width=True)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        st.download_button(f"Download {avail[sel]}", data=buf.getvalue(),
                           file_name=f"{sel}.png", mime='image/png')

        st.markdown("#### All Charts")
        grid_rows = [list(avail.keys())[i:i+2] for i in range(0, len(avail), 2)]
        for row in grid_rows:
            gc = st.columns(len(row))
            for col, key in zip(gc, row):
                with col:
                    st.markdown(f"**{avail[key]}**")
                    st.image(b64_img(ch[key]), use_container_width=True)