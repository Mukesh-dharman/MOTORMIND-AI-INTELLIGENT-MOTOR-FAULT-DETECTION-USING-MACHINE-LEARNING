import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="MotorMind AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────── GLOBAL CSS ────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;900&family=Rajdhani:wght@300;400;500;600;700&family=Share+Tech+Mono&display=swap');

:root {
    --gold:#ffb300; --gold-dark:#e65c00;
    --neon-green:#39ff14; --neon-red:#ff073a;
    --bg-base:#0d0800; --panel-bg:rgba(255,179,0,0.05);
    --panel-border:rgba(255,179,0,0.30);
    --text-main:#f5e6c8; --text-dim:#b89a5a;
}
html,body,[data-testid="stAppViewContainer"]{
    background:radial-gradient(ellipse at 20% 10%,#1a0e00 0%,#0d0800 55%,#100010 100%) !important;
    color:var(--text-main) !important; font-family:'Rajdhani',sans-serif;
}
[data-testid="stHeader"]{background:transparent !important;}
[data-testid="stSidebar"]{
    background:linear-gradient(180deg,#150900 0%,#0d0800 100%) !important;
    border-right:1px solid var(--panel-border);
}
.sidebar-brand{font-family:'Orbitron',monospace;font-size:1.3rem;font-weight:900;
    color:var(--gold);text-align:center;padding:20px 0 8px;letter-spacing:3px;
    text-shadow:0 0 20px var(--gold),0 0 40px rgba(255,179,0,0.35);}
.sidebar-sub{font-family:'Share Tech Mono',monospace;font-size:0.65rem;
    color:var(--text-dim);text-align:center;letter-spacing:4px;margin-bottom:24px;}
.sidebar-divider{border:none;border-top:1px solid var(--panel-border);margin:12px 0;}
div[data-testid="stButton"]>button{
    width:100%;background:transparent;color:var(--text-dim);
    border:1px solid rgba(255,179,0,0.20);border-radius:6px;
    font-family:'Rajdhani',sans-serif;font-size:1rem;font-weight:600;
    letter-spacing:2px;padding:10px 0;margin-bottom:4px;
    transition:all 0.25s;text-transform:uppercase;}
div[data-testid="stButton"]>button:hover{
    background:rgba(255,179,0,0.10);color:var(--gold);border-color:var(--gold);
    box-shadow:0 0 18px rgba(255,179,0,0.3);transform:translateX(4px);}
.glass-card{background:var(--panel-bg);border:1px solid var(--panel-border);
    border-radius:12px;padding:28px 32px;margin-bottom:20px;
    backdrop-filter:blur(6px);position:relative;overflow:hidden;}
.glass-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
    background:linear-gradient(90deg,transparent,var(--gold),transparent);opacity:0.7;}
.hero-banner{background:linear-gradient(135deg,rgba(255,179,0,0.07) 0%,rgba(13,8,0,0.93) 45%,rgba(230,92,0,0.07) 100%);
    border:1px solid var(--panel-border);border-radius:16px;padding:56px 48px;
    text-align:center;position:relative;overflow:hidden;margin-bottom:32px;}
.hero-title{font-family:'Orbitron',monospace;font-size:3rem;font-weight:900;
    color:#fff;letter-spacing:6px;
    text-shadow:0 0 28px var(--gold),0 0 56px rgba(255,179,0,0.25);margin-bottom:8px;}
.hero-title span{color:var(--gold);}
.hero-subtitle{font-family:'Share Tech Mono',monospace;font-size:0.85rem;
    color:var(--text-dim);letter-spacing:4px;margin-bottom:28px;}
.stat-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px;}
.stat-box{background:rgba(255,179,0,0.04);border:1px solid var(--panel-border);
    border-radius:10px;padding:20px 16px;text-align:center;}
.stat-box .stat-icon{font-size:2rem;display:block;margin-bottom:8px;}
.stat-box .stat-val{font-family:'Orbitron',monospace;font-size:1.6rem;font-weight:700;
    color:var(--gold);display:block;text-shadow:0 0 12px rgba(255,179,0,0.5);}
.stat-box .stat-label{font-size:0.76rem;color:var(--text-dim);
    letter-spacing:2px;text-transform:uppercase;margin-top:4px;}
.section-head{font-family:'Orbitron',monospace;font-size:1.05rem;font-weight:700;
    color:var(--gold);letter-spacing:4px;text-transform:uppercase;
    border-left:3px solid var(--gold-dark);padding-left:14px;
    margin:28px 0 16px;text-shadow:0 0 10px rgba(255,179,0,0.35);}

/* NUMBER INPUTS — always visible white text */
input[type="number"],
div[data-testid="stNumberInput"] input,
div[data-baseweb="input"] input{
    background-color:#1e1200 !important;
    color:#ffffff !important;
    font-family:'Share Tech Mono',monospace !important;
    font-size:1.05rem !important;font-weight:700 !important;
    border:1.5px solid #ffb300 !important;border-radius:6px !important;
    caret-color:#ffb300 !important;
    -webkit-text-fill-color:#ffffff !important;}
input[type="number"]:focus,
div[data-testid="stNumberInput"] input:focus{
    outline:none !important;border-color:#ffe066 !important;
    box-shadow:0 0 0 2px rgba(255,179,0,0.30) !important;
    background-color:#261600 !important;
    -webkit-text-fill-color:#ffffff !important;}
div[data-testid="stNumberInput"] label,
div[data-testid="stNumberInput"] p{
    color:#ffcc55 !important;font-family:'Rajdhani',sans-serif !important;
    font-size:1rem !important;font-weight:600 !important;letter-spacing:1px !important;}
div[data-baseweb="input"] button{
    background:rgba(255,179,0,0.12) !important;color:#ffb300 !important;border:none !important;}
div[data-baseweb="input"] button:hover{background:rgba(255,179,0,0.25) !important;}

/* RADIO buttons */
div[data-testid="stRadio"] label{color:#ffcc55 !important;font-family:'Rajdhani',sans-serif !important;font-size:1rem !important;font-weight:600 !important;}
div[data-testid="stRadio"] div[role="radiogroup"]{gap:12px;}

/* SELECTBOX */
[data-testid="stSelectbox"]>div{background:#1e1200 !important;border:1.5px solid #ffb300 !important;border-radius:6px !important;}
[data-testid="stSelectbox"] label,[data-testid="stSelectbox"] p{color:#ffcc55 !important;font-family:'Rajdhani',sans-serif !important;font-weight:600 !important;}

/* METRICS */
[data-testid="metric-container"]{background:var(--panel-bg) !important;border:1px solid var(--panel-border) !important;border-radius:10px !important;padding:14px !important;}
[data-testid="stMetricValue"]{font-family:'Orbitron',monospace !important;color:var(--gold) !important;}

/* TABS */
[data-baseweb="tab-list"]{background:transparent !important;border-bottom:1px solid var(--panel-border) !important;}
[data-baseweb="tab"]{color:var(--text-dim) !important;font-family:'Rajdhani',sans-serif !important;font-size:1rem !important;font-weight:600 !important;letter-spacing:2px !important;}
[aria-selected="true"]{color:var(--gold) !important;border-bottom:2px solid var(--gold) !important;}

/* SCROLLBAR */
::-webkit-scrollbar{width:5px;}
::-webkit-scrollbar-track{background:#0d0800;}
::-webkit-scrollbar-thumb{background:var(--gold);border-radius:4px;}

label,p{color:var(--text-main) !important;font-family:'Rajdhani',sans-serif !important;}
h1,h2,h3{font-family:'Orbitron',monospace !important;color:var(--gold) !important;}

/* RESULT CARDS */
.result-ok{background:linear-gradient(135deg,rgba(57,255,20,0.10),rgba(0,25,0,0.92));
    border-radius:14px;padding:36px;text-align:center;}
.result-fault{background:linear-gradient(135deg,rgba(255,7,58,0.12),rgba(25,0,0,0.92));
    border-radius:14px;padding:36px;text-align:center;}
.result-label{font-family:'Orbitron',monospace;font-size:2.4rem;
    font-weight:900;letter-spacing:4px;}

/* BLINK OVERLAY */
#blink-overlay{position:fixed;inset:0;z-index:99999;pointer-events:none;opacity:0;}
@keyframes blink-flash{
    0%{opacity:0;}15%{opacity:0.80;}35%{opacity:0.05;}
    55%{opacity:0.65;}75%{opacity:0.02;}100%{opacity:0;}}
.blink-green {background:#39ff14;animation:blink-flash 1.8s ease-out forwards;}
.blink-red   {background:#ff073a;animation:blink-flash 1.8s ease-out forwards;}
.blink-orange{background:#ff6b00;animation:blink-flash 1.8s ease-out forwards;}
.blink-yellow{background:#ffdd00;animation:blink-flash 1.8s ease-out forwards;}
.blink-blue  {background:#00aaff;animation:blink-flash 1.8s ease-out forwards;}
.blink-purple{background:#cc44ff;animation:blink-flash 1.8s ease-out forwards;}

@keyframes alarm-pulse{0%,100%{opacity:1;}50%{opacity:0.2;}}
.alarm-text{animation:alarm-pulse 0.6s infinite;}

.footer-bar{font-family:'Share Tech Mono',monospace;font-size:0.66rem;
    color:rgba(255,179,0,0.3);text-align:center;padding:20px 0 8px;
    letter-spacing:3px;border-top:1px solid rgba(255,179,0,0.1);margin-top:48px;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────── HELPERS ───────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    with open(os.path.join(BASE, "model.pkl"), "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE, "Motor_Condition_Dataset.csv"))

try:
    model, df = load_model(), load_data()
except Exception as e:
    st.error(f"Could not load model.pkl or Motor_Condition_Dataset.csv: {e}. "
             "Keep both files next to app.py and run: pip install -r requirements.txt")
    st.stop()


FEATURES = ["Voltage (V)","Current (A)","Power Factor","Speed (RPM)",
            "Torque (Nm)","Vibration (mm/s)","Temperature (°C)",
            "Noise Level (dB)","Load (%)","Frequency (Hz)"]

CONDITION_COLOR = {
    "Normal":        "#39ff14",
    "Bearing Fault": "#ff073a",
    "Overheating":   "#ff6b00",
    "Misalignment":  "#00aaff",
    "Stator Fault":  "#cc44ff",
    "Rotor Fault":   "#ff073a",
}
CONDITION_BLINK = {
    "Normal":        "blink-green",
    "Bearing Fault": "blink-red",
    "Overheating":   "blink-orange",
    "Misalignment":  "blink-blue",
    "Stator Fault":  "blink-purple",
    "Rotor Fault":   "blink-red",
}

# ─── PRESETS for all 6 conditions ──────────────────────────────────────────
PRESETS = {
    "✅  Normal Operation": {
        "desc":"All sensors within rated limits. Motor running perfectly.",
        "condition":"Normal",
        "Voltage (V)":415.4,"Current (A)":14.8,"Power Factor":0.95,"Speed (RPM)":1436.0,"Torque (Nm)":119.0,"Vibration (mm/s)":2.0,"Temperature (°C)":45.2,"Noise Level (dB)":55.3,"Load (%)":71.0,"Frequency (Hz)":50.0,
    },
    "🔴  Bearing Fault": {
        "desc":"High vibration with raised noise. CRITICAL.",
        "condition":"Bearing Fault",
        "Voltage (V)":412.8,"Current (A)":18.6,"Power Factor":0.86,"Speed (RPM)":1422.0,"Torque (Nm)":124.9,"Vibration (mm/s)":7.4,"Temperature (°C)":60.7,"Noise Level (dB)":67.2,"Load (%)":76.0,"Frequency (Hz)":50.0,
    },
    "🟠  Overheating": {
        "desc":"Motor temperature dangerously high. Cooling system failure.",
        "condition":"Overheating",
        "Voltage (V)":419.9,"Current (A)":21.2,"Power Factor":0.85,"Speed (RPM)":1428.0,"Torque (Nm)":126.1,"Vibration (mm/s)":4.4,"Temperature (°C)":88.5,"Noise Level (dB)":70.3,"Load (%)":92.0,"Frequency (Hz)":50.0,
    },
    "🔵  Misalignment": {
        "desc":"Shaft misalignment. High vibration, torque and noise.",
        "condition":"Misalignment",
        "Voltage (V)":417.0,"Current (A)":19.5,"Power Factor":0.88,"Speed (RPM)":1419.0,"Torque (Nm)":138.6,"Vibration (mm/s)":7.7,"Temperature (°C)":65.1,"Noise Level (dB)":76.4,"Load (%)":77.0,"Frequency (Hz)":50.0,
    },
    "🟣  Stator Fault": {
        "desc":"Stator winding fault. High current & low power factor.",
        "condition":"Stator Fault",
        "Voltage (V)":405.8,"Current (A)":24.1,"Power Factor":0.78,"Speed (RPM)":1408.0,"Torque (Nm)":128.6,"Vibration (mm/s)":3.6,"Temperature (°C)":74.1,"Noise Level (dB)":63.2,"Load (%)":90.0,"Frequency (Hz)":50.0,
    },
    "🔴  Rotor Fault": {
        "desc":"Rotor bar fault. Speed loss & increased vibration.",
        "condition":"Rotor Fault",
        "Voltage (V)":408.1,"Current (A)":19.7,"Power Factor":0.82,"Speed (RPM)":1331.0,"Torque (Nm)":113.2,"Vibration (mm/s)":4.9,"Temperature (°C)":59.1,"Noise Level (dB)":67.0,"Load (%)":81.0,"Frequency (Hz)":50.0,
    },
}

def cyber_fig(w=7, h=4):
    fig, ax = plt.subplots(figsize=(w,h))
    fig.patch.set_facecolor("#0d0800")
    ax.set_facecolor("#120900")
    for spine in ax.spines.values():
        spine.set_edgecolor("#ffb300"); spine.set_linewidth(0.6)
    ax.tick_params(colors="#b89a5a", labelsize=8)
    ax.xaxis.label.set_color("#b89a5a")
    ax.yaxis.label.set_color("#b89a5a")
    ax.title.set_color("#ffb300")
    ax.grid(True, color=(1.0,0.70,0.0,0.10), linestyle="--", linewidth=0.5)
    return fig, ax

# ─────────────────────────── SIDEBAR ───────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand">⚡ MOTORMIND</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">AI · DIAGNOSTICS · v3.0</div>', unsafe_allow_html=True)
    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    pages = ["🏠  Home","🔮  Predict","📊  Dashboard","ℹ️  About"]
    if "page" not in st.session_state:
        st.session_state.page = "🏠  Home"
    for p in pages:
        if st.button(p, key=p):
            st.session_state.page = p
    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;
                color:rgba(255,179,0,0.50);line-height:2;padding:0 8px;">
        MODEL &nbsp;&nbsp;: RandomForest<br>
        DATA &nbsp;&nbsp;&nbsp;: {len(df):,} records<br>
        FAULTS &nbsp;: 5 types<br>
        STATUS &nbsp;: 🟢 ONLINE
    </div>""", unsafe_allow_html=True)

page = st.session_state.page


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ═══════════════════════════════════════════════════════════════════════════
if page == "🏠  Home":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">MOTOR<span>MIND</span></div>
        <div class="hero-subtitle">⚡ INDUSTRIAL AI DIAGNOSTICS PLATFORM ⚡</div>
        <div style="font-family:'Rajdhani',sans-serif;font-size:1.1rem;
                    color:#c8a060;max-width:640px;margin:0 auto;line-height:1.9;">
            Real-time motor health monitoring powered by machine learning.
            Detects 5 fault types — protect your machines, prevent costly downtime.
        </div>
    </div>""", unsafe_allow_html=True)

    total    = len(df)
    n_faults = int((df["Motor Condition"]!="Normal").sum()) if "Motor Condition" in df.columns else 0
    pct_ok   = round((df["Motor Condition"]=="Normal").mean()*100,1) if "Motor Condition" in df.columns else 0

    st.markdown(f"""
    <div class="stat-grid">
        <div class="stat-box"><span class="stat-icon">🗄️</span>
            <span class="stat-val">{total:,}</span><div class="stat-label">Dataset Records</div></div>
        <div class="stat-box"><span class="stat-icon">📡</span>
            <span class="stat-val">{len(FEATURES)}</span><div class="stat-label">Sensor Inputs</div></div>
        <div class="stat-box"><span class="stat-icon">⚠️</span>
            <span class="stat-val">{n_faults:,}</span><div class="stat-label">Fault Records</div></div>
        <div class="stat-box"><span class="stat-icon">✅</span>
            <span class="stat-val">{pct_ok}%</span><div class="stat-label">Normal Rate</div></div>
    </div>""", unsafe_allow_html=True)

    # Fault cards
    fault_cards = [
        ("✅","#39ff14","Normal","All parameters within rated limits. Healthy operation."),
        ("🔴","#ff073a","Bearing Fault","High vibration (about 7 mm/s) and raised noise."),
        ("🟠","#ff6b00","Overheating","High temperature (about 95°C) and heavy load."),
        ("🔵","#00aaff","Misalignment","Strongest vibration (about 8 mm/s) with high torque."),
        ("🟣","#cc44ff","Stator Fault","High current (about 24 A) and low power factor."),
        ("🟡","#ffdd00","Rotor Fault","Broken rotor bars causing speed loss (about 1347 RPM)."),
    ]
    c1,c2,c3 = st.columns(3)
    for i,(icon,color,title,desc) in enumerate(fault_cards):
        with [c1,c2,c3][i%3]:
            st.markdown(f"""
            <div class="glass-card" style="min-height:155px;border-color:{color}44;">
                <div style="font-size:2rem;margin-bottom:8px;">{icon}</div>
                <div style="font-family:'Orbitron',monospace;font-size:0.80rem;
                            color:{color};letter-spacing:2px;margin-bottom:8px;">{title.upper()}</div>
                <div style="font-size:0.93rem;color:#c8a060;line-height:1.7;">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-head">FAULT CONDITION GUIDE</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({
        "Condition":   ["Normal","Bearing Fault","Overheating","Misalignment","Stator Fault","Rotor Fault"],
        "Status":      ["✅","🔴","🟠","🔵","🟣","🟡"],
        "Key Trigger": ["All OK","Vibration ≈7 mm/s","Temp ≈95°C","Vibration ≈8 mm/s, high torque","Current ≈24 A","Speed ≈1347 RPM"],
        "Severity":    ["None","Critical","High","High","Critical","Medium"],
    }), use_container_width=True, hide_index=True)

    st.markdown('<div class="footer-bar">MOTORMIND AI · 6-CLASS MOTOR DIAGNOSTICS · MACHINE LEARNING POWERED</div>',
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════
elif page == "🔮  Predict":

    st.markdown("""
    <div style="font-family:'Orbitron',monospace;font-size:2rem;font-weight:900;
                text-align:center;color:#ffb300;letter-spacing:4px;margin-bottom:4px;
                text-shadow:0 0 20px rgba(255,179,0,0.5);">🔮 FAULT PREDICTOR</div>
    <div style="text-align:center;font-family:'Share Tech Mono',monospace;
                font-size:0.78rem;color:#b89a5a;letter-spacing:4px;margin-bottom:20px;">
        MANUAL INPUT OR AUTO PRESET · 6 CONDITIONS · INSTANT DIAGNOSIS
    </div>""", unsafe_allow_html=True)

    # ── MODE TOGGLE ────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:rgba(255,179,0,0.05);border:1.5px solid rgba(255,179,0,0.40);
                border-radius:12px;padding:16px 24px;margin-bottom:16px;">
    <div style="font-family:'Orbitron',monospace;font-size:0.85rem;color:#ffb300;
                letter-spacing:3px;margin-bottom:10px;">⚙️ SELECT INPUT MODE</div>
    </div>""", unsafe_allow_html=True)

    mode_col, preset_col = st.columns([1,2])
    with mode_col:
        input_mode = st.radio(
            "Mode",
            ["✍️  Manual Entry", "🤖  Auto Preset"],
            index=0,
            label_visibility="collapsed"
        )

    # ── PRESET DEFAULTS ────────────────────────────────────────────────────
    if "🤖" in input_mode:
        with preset_col:
            preset_key = st.selectbox(
                "Choose fault scenario:",
                list(PRESETS.keys()),
                key="preset_sel",
                label_visibility="visible"
            )
        P = PRESETS[preset_key]
        pcolor = CONDITION_COLOR.get(P["condition"], "#ffb300")

        st.markdown(f"""
        <div style="background:rgba(0,0,0,0.4);border:2px solid {pcolor};
                    border-radius:12px;padding:14px 20px;margin-bottom:16px;
                    box-shadow:0 0 28px {pcolor}44;">
            <div style="font-family:'Orbitron',monospace;font-size:1rem;
                        color:{pcolor};letter-spacing:3px;margin-bottom:5px;">{preset_key}</div>
            <div style="font-size:0.95rem;color:#c8a060;">{P['desc']}</div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.68rem;
                        color:rgba(255,179,0,0.5);margin-top:6px;letter-spacing:2px;">
                ✔ VALUES AUTO-LOADED BELOW — YOU CAN STILL EDIT THEM
            </div>
        </div>""", unsafe_allow_html=True)

        dv = P["Voltage (V)"];   dc = P["Current (A)"];  dpf = P["Power Factor"]
        ds = P["Speed (RPM)"];   dt = P["Torque (Nm)"];  dvb = P["Vibration (mm/s)"]
        dT = P["Temperature (°C)"]; dn = P["Noise Level (dB)"]
        dl = P["Load (%)"];      df_ = P["Frequency (Hz)"]
    else:
        dv=415.4; dc=14.8; dpf=0.95; ds=1436.0; dt=119.0
        dvb=2.0;  dT=45.2; dn=55.3;  dl=71.0;   df_=50.0

    # ── SENSOR INPUTS ──────────────────────────────────────────────────────
    st.markdown('<div class="section-head">⚡ SENSOR VALUES</div>', unsafe_allow_html=True)

    is_auto = "🤖" in input_mode

    if is_auto:
        # ── READ-ONLY display cards for Auto Preset ──────────────────────────
        # Values already set by preset block above
        voltage   = float(dv);  current = float(dc);  pf       = float(dpf)
        speed     = float(ds);  torque  = float(dt);  vibration= float(dvb)
        temp      = float(dT);  noise   = float(dn);  load     = float(dl)
        freq      = float(df_)

        sensor_rows = [
            ("🔌", "Voltage",     voltage,   "V",     "364 – 448"),
            ("⚡", "Current",     current,   "A",     "9 – 34"),
            ("📐", "Power Factor",pf,        "",      "0.61 – 1.0"),
            ("🔄", "Speed",       speed,     "RPM",   "1218 – 1528"),
            ("🔧", "Torque",      torque,    "Nm",    "61 – 177"),
            ("📳", "Vibration",   vibration, "mm/s",  "0 – 13"),
            ("🌡️","Temperature", temp,      "°C",    "30 – 119"),
            ("🔊", "Noise Level", noise,     "dB",    "43 – 90"),
            ("⚙️", "Load",        load,      "%",     "37 – 116"),
            ("〰️","Frequency",   freq,      "Hz",    "50"),
        ]
        col1, col2 = st.columns(2)
        for idx, (icon, label, val, unit, rng) in enumerate(sensor_rows):
            display_val = f"{val:.2f}" if label == "Power Factor" else f"{val:.0f}" if label in ("Speed","Load") else f"{val:.1f}"
            with (col1 if idx < 5 else col2):
                st.markdown(f"""
                <div style="background:rgba(255,179,0,0.04);border:1.5px solid rgba(255,179,0,0.28);
                             border-radius:8px;padding:10px 16px;margin-bottom:10px;
                             display:flex;align-items:center;justify-content:space-between;">
                    <div>
                        <div style="font-family:'Rajdhani',sans-serif;font-size:0.82rem;
                                     color:#b89a5a;letter-spacing:1px;">{icon} {label.upper()} <span style="color:#604020;font-size:0.72rem;">[{rng}]</span></div>
                        <div style="font-family:'Orbitron',monospace;font-size:1.3rem;
                                     font-weight:700;color:#ffb300;margin-top:2px;">
                            {display_val} <span style="font-size:0.75rem;color:#b89a5a;">{unit}</span>
                        </div>
                    </div>
                    <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;
                                 color:#39ff1488;letter-spacing:2px;border:1px solid #39ff1444;
                                 padding:3px 8px;border-radius:4px;">AUTO</div>
                </div>""", unsafe_allow_html=True)

    else:
        # ── EDITABLE number inputs for Manual Entry ──────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("---")
            voltage   = st.number_input("🔌 Voltage (V)          [364 – 448]", min_value=0.0, max_value=500.0,  value=float(dv),  step=0.5,  format="%.1f", key="v1")
            current   = st.number_input("⚡ Current (A)           [9 – 34]",   min_value=0.0, max_value=100.0,  value=float(dc),  step=0.1,  format="%.1f", key="v2")
            pf        = st.number_input("📐 Power Factor          [0.61 – 1.0]",min_value=0.0, max_value=1.0,    value=float(dpf), step=0.01, format="%.2f", key="v3")
            torque    = st.number_input("🔧 Torque (Nm)           [61 – 177]",  min_value=0.0, max_value=300.0,  value=float(dt),  step=0.5,  format="%.1f", key="v4")
            vibration = st.number_input("📳 Vibration (mm/s)      [0 – 13]",   min_value=0.0, max_value=50.0,   value=float(dvb), step=0.1,  format="%.1f", key="v5")
        with col2:
            st.markdown("---")
            speed     = st.number_input("🔄 Speed (RPM)           [1218–1528]",min_value=0.0, max_value=3000.0, value=float(ds),  step=1.0,  format="%.0f", key="v6")
            temp      = st.number_input("🌡️ Temperature (°C)     [30 – 119]", min_value=0.0, max_value=200.0,  value=float(dT),  step=0.5,  format="%.1f", key="v7")
            noise     = st.number_input("🔊 Noise Level (dB)      [43 – 90]", min_value=0.0, max_value=150.0,  value=float(dn),  step=0.5,  format="%.1f", key="v8")
            load      = st.number_input("⚙️ Load (%)              [37 – 116]", min_value=0.0, max_value=150.0,  value=float(dl),  step=1.0,  format="%.0f", key="v9")
            freq      = st.number_input("〰️ Frequency (Hz)       [50]",  min_value=0.0, max_value=100.0,  value=float(df_), step=0.1,  format="%.1f", key="v10")

    # ── LIVE GAUGES ────────────────────────────────────────────────────────
    st.markdown('<div class="section-head">📊 LIVE READING STATUS</div>', unsafe_allow_html=True)
    gauges = {"Voltage":(voltage,364,448,"Voltage (V)"),"Current":(current,9,34,"Current (A)"),
              "Temp":(temp,30,119,"Temperature (°C)"),"Vibration":(vibration,0,13,"Vibration (mm/s)"),
              "Load":(load,37,116,"Load (%)"),"Noise":(noise,43,90,"Noise Level (dB)")}
    normal_rows = df[df["Motor Condition"]=="Normal"]
    gcols = st.columns(6)
    for i,(k,(v,lo,hi,column)) in enumerate(gauges.items()):
        pct   = max(0,min((v-lo)/(hi-lo),1.0))
        low, ok, warn = normal_rows[column].quantile([0.005, 0.95, 0.995])
        level = 0 if low <= v <= ok else 1 if low <= v <= warn else 2
        col   = ["#39ff14","#ff6b00","#ff073a"][level]
        stat  = ["OK","WARN","HIGH" if v > warn else "LOW"][level]
        with gcols[i]:
            st.markdown(f"""
            <div style="background:rgba(255,179,0,0.04);border:1px solid rgba(255,179,0,0.20);
                         border-radius:10px;padding:12px 8px;text-align:center;margin-bottom:12px;">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.60rem;
                             color:#b89a5a;letter-spacing:1px;margin-bottom:4px;">{k}</div>
                <div style="font-family:'Orbitron',monospace;font-size:1.15rem;
                             font-weight:800;color:{col};text-shadow:0 0 10px {col}80;">{v:.1f}</div>
                <div style="font-size:0.65rem;color:{col};letter-spacing:2px;margin:3px 0 6px;">{stat}</div>
                <div style="height:5px;background:#1a0e00;border-radius:3px;">
                    <div style="height:5px;width:{pct*100:.0f}%;background:{col};
                                 border-radius:3px;box-shadow:0 0 8px {col}80;"></div>
                </div>
            </div>""", unsafe_allow_html=True)

    # ── PREDICT BUTTON ─────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    _, bcol, _ = st.columns([1,2,1])
    with bcol:
        predict_btn = st.button("🔮  RUN DIAGNOSTIC", use_container_width=True)

    if predict_btn:
        input_df = pd.DataFrame([[voltage,current,pf,speed,torque,vibration,temp,noise,load,freq]],
                                columns=FEATURES)

        # ── Prediction ──
        try:
            prediction = model.predict(input_df)[0]
            proba      = model.predict_proba(input_df)[0]
            confidence = float(max(proba))*100
            classes    = model.classes_
        except Exception as e:
            st.error(f"Model error: {e}")
            st.stop()

        pred_str  = str(prediction).strip()
        is_normal = pred_str.lower() == "normal"
        blink_cls = CONDITION_BLINK.get(pred_str,"blink-red")
        blink_col = CONDITION_COLOR.get(pred_str,"#ff073a")
        icon      = "✅" if is_normal else "⚠️"
        card_cls  = "result-ok" if is_normal else "result-fault"

        advice_map = {
            "Normal":       "Motor operating within normal parameters. Continue routine maintenance.",
            "Bearing Fault":"CRITICAL — Bearing failure detected! Inspect and replace bearings immediately.",
            "Overheating":  "DANGER — Motor overheating! Check cooling system, reduce load immediately.",
            "Misalignment": "WARNING — Shaft misalignment detected. Realign coupling and inspect mounts.",
            "Stator Fault": "CRITICAL — Stator winding fault! Shut down motor, inspect windings immediately.",
            "Rotor Fault":  "WARNING — Rotor fault detected. Inspect rotor bars and end rings.",
        }
        advice = advice_map.get(pred_str, f"{pred_str} — Inspect motor promptly.")

        # ── Sound type — each fault gets its own unique alarm ──────────────
        # 0=Normal(silent) 1=Bearing 2=Overheating 3=Misalignment 4=Stator 5=Rotor
        sound_type_map = {"Normal":0,"Bearing Fault":1,"Overheating":2,
                          "Misalignment":3,"Stator Fault":4,"Rotor Fault":5}
        sound_type = sound_type_map.get(pred_str, 1)

        # ── Inject blink (st.markdown) ─────────────────────────────────────
        st.markdown(f"""
<div id="blink-overlay" class="{blink_cls}"></div>
<script>
(function() {{
  var ov = document.getElementById('blink-overlay');
  if (ov) {{ ov.style.animation='none'; void ov.offsetWidth; ov.className='{blink_cls}'; }}
  var targets = [
    document.querySelector('[data-testid="stAppViewContainer"]'),
    document.querySelector('[data-testid="stMainBlockContainer"]'),
    document.body
  ];
  targets.forEach(function(el) {{
    if (!el) return;
    el.style.transition='box-shadow 0.15s,outline 0.15s';
    el.style.boxShadow='inset 0 0 0px 24px {blink_col}cc';
    el.style.outline='8px solid {blink_col}';
    setTimeout(function(){{el.style.boxShadow='inset 0 0 0px 10px {blink_col}66';el.style.outline='5px solid {blink_col}88';}},220);
    setTimeout(function(){{el.style.boxShadow='inset 0 0 0px 20px {blink_col}aa';el.style.outline='7px solid {blink_col}bb';}},480);
    setTimeout(function(){{el.style.boxShadow='inset 0 0 0px 6px {blink_col}44';el.style.outline='3px solid {blink_col}44';}},780);
    setTimeout(function(){{el.style.boxShadow='none';el.style.outline='none';}},1150);
  }});
}})();
</script>
""", unsafe_allow_html=True)

        # ── Unique loud alarm per fault via st.components (reliable audio) ──
        if not is_normal:
            import streamlit.components.v1 as components
            components.html(f"""
<script>
(function() {{
  try {{
    var actx = new (window.AudioContext || window.webkitAudioContext)();

    function tone(t, f1, f2, dur, vol, wave) {{
      var o = actx.createOscillator(), g = actx.createGain();
      o.connect(g); g.connect(actx.destination);
      o.type = wave || 'sawtooth';
      o.frequency.setValueAtTime(f1, t);
      if (f2 !== f1) o.frequency.linearRampToValueAtTime(f2, t + dur * 0.5);
      g.gain.setValueAtTime(0, t);
      g.gain.linearRampToValueAtTime(vol, t + 0.02);
      g.gain.setValueAtTime(vol, t + dur - 0.04);
      g.gain.linearRampToValueAtTime(0, t + dur);
      o.start(t); o.stop(t + dur + 0.05);
    }}

    var n = actx.currentTime;
    var st = {sound_type};

    if (st === 1) {{
      /* BEARING FAULT — deep industrial klaxon, 6 rapid blasts + rumble */
      for (var i=0;i<6;i++) tone(n+i*0.28,200,900,0.22,0.90,'sawtooth');
      for (var j=0;j<6;j++) tone(n+j*0.28,900,200,0.22,0.80,'sawtooth');
      tone(n,60,60,1.80,0.50,'square');
      tone(n+0.10,90,90,1.60,0.40,'square');

    }} else if (st === 2) {{
      /* OVERHEATING — urgent high-pitched wail, 4 rising sweeps */
      tone(n,      400,2000,0.60,0.95,'sawtooth');
      tone(n+0.70, 400,2200,0.60,0.95,'sawtooth');
      tone(n+1.40, 400,2400,0.65,1.00,'sawtooth');
      tone(n+2.10, 400,2600,0.70,1.00,'sawtooth');
      tone(n,      80, 80,  3.00,0.45,'square');

    }} else if (st === 3) {{
      /* MISALIGNMENT — staccato double-pulse repeating 5x */
      for (var k=0;k<5;k++) {{
        tone(n+k*0.50,      1100,1100,0.18,0.90,'square');
        tone(n+k*0.50+0.22, 800, 800, 0.18,0.85,'square');
      }}
      tone(n,100,100,2.60,0.35,'square');

    }} else if (st === 4) {{
      /* STATOR FAULT — piercing high-frequency warble, 3 bursts */
      for (var m=0;m<3;m++) {{
        tone(n+m*0.70,1800,2800,0.55,0.95,'sawtooth');
        tone(n+m*0.70,1800,2800,0.55,0.85,'square');
      }}
      tone(n,120,120,2.20,0.50,'square');

    }} else if (st === 5) {{
      /* ROTOR FAULT — rhythmic low growl + high yelp alternating 4x */
      for (var r=0;r<4;r++) {{
        tone(n+r*0.55,      150,400, 0.40,0.90,'sawtooth');
        tone(n+r*0.55+0.25, 1200,600,0.22,0.85,'square');
      }}
      tone(n,70,70,2.40,0.55,'square');
    }}

  }} catch(e) {{ console.warn('audio err',e); }}
}})();
</script>
""", height=0)

        # ── RESULT CARD ────────────────────────────────────────────────────
        alarm_line = (
            f'<div class="alarm-text" style="font-family:Share Tech Mono,monospace;'
            f'font-size:0.82rem;color:{blink_col};letter-spacing:3px;margin-top:10px;">'
            f'🔊 ALARM TRIGGERED — IMMEDIATE ACTION REQUIRED</div>'
            if not is_normal else
            '<div style="font-family:Share Tech Mono,monospace;font-size:0.82rem;'
            'color:#39ff14;letter-spacing:3px;margin-top:10px;">🔔 ALL SYSTEMS NORMAL</div>'
        )

        st.markdown(f"""
        <div class="{card_cls}" style="margin-top:22px;
             border:3px solid {blink_col};
             box-shadow:0 0 60px {blink_col}88,0 0 120px {blink_col}33;">
            <div style="font-size:3.5rem;margin-bottom:10px;">{icon}</div>
            <div class="result-label" style="color:{blink_col};text-shadow:0 0 20px {blink_col};">
                {pred_str.upper()}
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.9rem;
                         color:#dde8e0;margin-top:12px;letter-spacing:2px;">
                CONFIDENCE : {confidence:.1f}%
            </div>
            {alarm_line}
            <div style="margin-top:18px;font-size:1.05rem;color:#dde8e0;
                         line-height:1.8;max-width:620px;margin-left:auto;margin-right:auto;">
                {advice}
            </div>
        </div>""", unsafe_allow_html=True)

        # ── INPUT SUMMARY TABLE ─────────────────────────────────────────────
        st.markdown('<div class="section-head" style="margin-top:28px;">📋 INPUT SUMMARY</div>',
                    unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "Parameter":     ["Voltage (V)","Current (A)","Power Factor","Speed (RPM)",
                              "Torque (Nm)","Vibration (mm/s)","Temperature (°C)",
                              "Noise Level (dB)","Load (%)","Frequency (Hz)"],
            "Value Entered": [voltage,current,pf,speed,torque,vibration,temp,noise,load,freq],
            "Normal Range":  ["403–427","11–18","0.90–1.0","1404–1495","97–143",
                              "0.8–3.1","36–54","48–62","51–88","50"],
        }), use_container_width=True, hide_index=True)

        # ── PROBABILITY BARS ────────────────────────────────────────────────
        if classes is not None and hasattr(model,"predict_proba"):
            st.markdown('<div class="section-head">CLASS PROBABILITIES</div>', unsafe_allow_html=True)
            pc = st.columns(len(classes))
            for i,cls in enumerate(classes):
                p   = float(proba[i])*100
                col = CONDITION_COLOR.get(str(cls),"#ffb300")
                with pc[i]:
                    st.markdown(f"""
                    <div style="background:rgba(255,179,0,0.03);border:1px solid {col}44;
                                 border-radius:8px;padding:14px;text-align:center;">
                        <div style="font-family:'Share Tech Mono',monospace;font-size:0.60rem;
                                     color:#b89a5a;letter-spacing:1px;margin-bottom:6px;">{str(cls).upper()}</div>
                        <div style="font-family:'Orbitron',monospace;font-size:1.4rem;
                                     font-weight:700;color:{col};">{p:.1f}%</div>
                        <div style="height:6px;background:#1a0e00;border-radius:3px;margin-top:8px;">
                            <div style="height:6px;width:{min(p,100):.0f}%;background:{col};
                                         border-radius:3px;box-shadow:0 0 10px {col}80;"></div>
                        </div>
                    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="footer-bar">MOTORMIND AI · FAULT PREDICTION ENGINE · 6-CLASS CLASSIFIER</div>',
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3 — DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
elif page == "📊  Dashboard":
    st.markdown("""
    <div style="font-family:'Orbitron',monospace;font-size:2rem;font-weight:900;
                text-align:center;color:#ffb300;letter-spacing:4px;margin-bottom:4px;
                text-shadow:0 0 20px rgba(255,179,0,0.5);">📊 ANALYTICS DASHBOARD</div>
    <div style="text-align:center;font-family:'Share Tech Mono',monospace;font-size:0.78rem;
                color:#b89a5a;letter-spacing:4px;margin-bottom:28px;">
        DATASET INSIGHTS · MODEL PERFORMANCE · SENSOR ANALYSIS
    </div>""", unsafe_allow_html=True)

    tab1,tab2,tab3,tab4 = st.tabs([
        "  🥧  DISTRIBUTION  ","  📈  SENSORS  ","  🔥  CORRELATIONS  ","  🤖  MODELS  "
    ])

    with tab1:
        c1,c2 = st.columns(2)
        with c1:
            st.markdown('<div class="section-head">CONDITION DISTRIBUTION</div>', unsafe_allow_html=True)
            if "Motor Condition" in df.columns:
                counts     = df["Motor Condition"].value_counts()
                fig,ax     = cyber_fig(6,4)
                colors_pie = [CONDITION_COLOR.get(c,"#ffb300") for c in counts.index]
                wedges,texts,autotexts = ax.pie(
                    counts,labels=counts.index,autopct="%1.1f%%",
                    colors=colors_pie,startangle=90,
                    wedgeprops={"edgecolor":"#0d0800","linewidth":2},
                    textprops={"color":"#f5e6c8","fontsize":8})
                for at in autotexts: at.set_color("#0d0800"); at.set_fontweight("bold")
                ax.set_title("Motor Condition Split",color="#ffb300",fontsize=11,pad=14)
                st.pyplot(fig,use_container_width=True); plt.close()
        with c2:
            st.markdown('<div class="section-head">FAULT COUNT</div>', unsafe_allow_html=True)
            if "Motor Condition" in df.columns:
                counts   = df["Motor Condition"].value_counts()
                fig,ax   = cyber_fig(6,4)
                bar_cols = [CONDITION_COLOR.get(c,"#ffb300") for c in counts.index]
                bars = ax.barh(counts.index,counts.values,color=bar_cols,edgecolor="#0d0800",height=0.6)
                for bar,val in zip(bars,counts.values):
                    ax.text(val+2,bar.get_y()+bar.get_height()/2,str(val),va="center",color="#f5e6c8",fontsize=9)
                ax.set_title("Fault Counts",color="#ffb300",fontsize=11)
                ax.set_xlabel("Count",color="#b89a5a")
                st.pyplot(fig,use_container_width=True); plt.close()

        st.markdown('<div class="section-head">DATASET SUMMARY</div>', unsafe_allow_html=True)
        mc = st.columns(5)
        for i,(lbl,val,ico) in enumerate([
            ("Records",f"{len(df):,}","🗄️"),
            ("Features",str(len(FEATURES)),"📡"),
            ("Conditions",str(df["Motor Condition"].nunique()) if "Motor Condition" in df.columns else "6","🏷️"),
            ("Avg Temp °C",f"{df['Temperature (°C)'].mean():.1f}" if "Temperature (°C)" in df.columns else "—","🌡️"),
            ("Avg Load %",f"{df['Load (%)'].mean():.1f}" if "Load (%)" in df.columns else "—","⚙️"),
        ]):
            with mc[i]: st.metric(f"{ico} {lbl}",val)

    with tab2:
        st.markdown('<div class="section-head">SENSOR DISTRIBUTIONS BY CONDITION</div>', unsafe_allow_html=True)
        feat_sel = st.selectbox("Select Feature",FEATURES,key="feat_sel")
        c1,c2 = st.columns(2)
        with c1:
            fig,ax = cyber_fig(6,4)
            if "Motor Condition" in df.columns:
                for cond in df["Motor Condition"].unique():
                    vals = df[df["Motor Condition"]==cond][feat_sel].dropna()
                    ax.hist(vals,bins=30,alpha=0.55,color=CONDITION_COLOR.get(cond,"#ffb300"),label=cond,edgecolor="none")
                ax.legend(framealpha=0,labelcolor="#f5e6c8",fontsize=7)
            ax.set_title(f"{feat_sel} — Histogram",color="#ffb300",fontsize=10)
            ax.set_xlabel(feat_sel,color="#b89a5a",fontsize=9)
            st.pyplot(fig,use_container_width=True); plt.close()
        with c2:
            fig,ax = cyber_fig(6,4)
            if "Motor Condition" in df.columns:
                conds  = list(df["Motor Condition"].unique())
                groups = [df[df["Motor Condition"]==c][feat_sel].dropna() for c in conds]
                bp = ax.boxplot(groups,patch_artist=True,notch=False,medianprops={"color":"#fff","linewidth":2})
                for patch,c in zip(bp["boxes"],conds):
                    patch.set_facecolor(CONDITION_COLOR.get(c,"#ffb300")); patch.set_alpha(0.75)
                ax.set_xticklabels(conds,rotation=15,color="#f5e6c8",fontsize=7)
            ax.set_title(f"{feat_sel} — Box Plot",color="#ffb300",fontsize=10)
            st.pyplot(fig,use_container_width=True); plt.close()

    with tab3:
        st.markdown('<div class="section-head">FEATURE CORRELATION HEATMAP</div>', unsafe_allow_html=True)
        corr = df[FEATURES].dropna().corr()
        fig,ax = plt.subplots(figsize=(10,7))
        fig.patch.set_facecolor("#0d0800"); ax.set_facecolor("#0d0800")
        sns.heatmap(corr,annot=True,fmt=".2f",cmap=sns.diverging_palette(30,250,as_cmap=True),
                    ax=ax,annot_kws={"size":8,"color":"#f5e6c8"},
                    linewidths=0.5,linecolor="#0d0800",cbar_kws={"shrink":0.8})
        ax.set_xticklabels(ax.get_xticklabels(),rotation=35,ha="right",color="#b89a5a",fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(),rotation=0,color="#b89a5a",fontsize=8)
        ax.set_title("Sensor Feature Correlation Matrix",color="#ffb300",fontsize=12,pad=16)
        st.pyplot(fig,use_container_width=True); plt.close()

        st.markdown('<div class="section-head">SCATTER EXPLORER</div>', unsafe_allow_html=True)
        sc1,sc2 = st.columns(2)
        with sc1: feat_x=st.selectbox("X-Axis",FEATURES,index=5,key="sx")
        with sc2: feat_y=st.selectbox("Y-Axis",FEATURES,index=6,key="sy")
        fig,ax = cyber_fig(10,5)
        if "Motor Condition" in df.columns:
            for cond in df["Motor Condition"].unique():
                sub=df[df["Motor Condition"]==cond]
                ax.scatter(sub[feat_x],sub[feat_y],c=CONDITION_COLOR.get(cond,"#ffb300"),
                           alpha=0.45,s=18,label=cond,edgecolors="none")
            ax.legend(framealpha=0,labelcolor="#f5e6c8",fontsize=8)
        ax.set_xlabel(feat_x,color="#b89a5a",fontsize=9)
        ax.set_ylabel(feat_y,color="#b89a5a",fontsize=9)
        ax.set_title(f"{feat_x}  vs  {feat_y}",color="#ffb300",fontsize=10)
        st.pyplot(fig,use_container_width=True); plt.close()

    with tab4:
        st.markdown('<div class="section-head">MODEL ACCURACY COMPARISON</div>', unsafe_allow_html=True)
        model_names=["Logistic Regression","SVM (RBF)","Random Forest"]
        accuracies =[88.3,65.4,95.1]
        fig,ax = cyber_fig(9,4.5)
        bars = ax.bar(model_names,accuracies,color=["#4488ff","#ff4488","#39ff14"],edgecolor="#0d0800",width=0.55)
        for bar,acc in zip(bars,accuracies):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.5,
                    f"{acc:.1f}%",ha="center",color="#fff",fontsize=10,fontweight="bold")
        ax.set_ylim(0,108)
        ax.set_title("Classifier Accuracy on Test Set",color="#ffb300",fontsize=11)
        ax.set_ylabel("Accuracy (%)",color="#b89a5a")
        ax.axhline(y=90,color="#ff6b0066",linestyle="--",linewidth=1.2,label="90% threshold")
        ax.legend(framealpha=0,labelcolor="#b89a5a",fontsize=8)
        st.pyplot(fig,use_container_width=True); plt.close()

        st.markdown('<div class="section-head">DETAILED METRICS</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "Model":model_names,"Accuracy":[f"{a:.1f}%" for a in accuracies],
            "Precision":["0.88","0.59","0.95"],"Recall":["0.88","0.65","0.95"],
            "F1-Score":["0.88","0.60","0.95"],"Recommended":["⚠️","❌","✅"],
        }),use_container_width=True,hide_index=True)

    st.markdown('<div class="footer-bar">MOTORMIND AI · ANALYTICS ENGINE · DATA-DRIVEN RELIABILITY</div>',
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT
# ═══════════════════════════════════════════════════════════════════════════
elif page == "ℹ️  About":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">ABOUT <span>MOTORMIND</span></div>
        <div class="hero-subtitle">⚡ INTELLIGENT MOTOR DIAGNOSTICS · 6-CLASS CLASSIFIER</div>
    </div>""", unsafe_allow_html=True)

    col1,col2 = st.columns([3,2])
    with col1:
        st.markdown("""
        <div class="glass-card">
            <div class="section-head">PROJECT OVERVIEW</div>
            <p style="line-height:1.9;color:#c8a060;font-size:1.05rem;">
                MotorMind AI detects 6 motor states in real time using 10 sensor readings:
                <b style="color:#39ff14">Normal</b>,
                <b style="color:#ff073a">Bearing Fault</b>,
                <b style="color:#ff6b00">Overheating</b>,
                <b style="color:#00aaff">Misalignment</b>,
                <b style="color:#cc44ff">Stator Fault</b>, and
                <b style="color:#ffdd00">Rotor Fault</b>.
            </p>
            <p style="line-height:1.9;color:#c8a060;font-size:1.05rem;">
                Powered by a <b style="color:#ffb300">Random Forest</b> classifier with
                <b style="color:#ffb300">~95% accuracy</b>. Features full-screen blink alerts
                and unique alarm sounds per fault type.
            </p>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="glass-card"><div class="section-head">ML PIPELINE</div>',
                    unsafe_allow_html=True)
        for num,title,desc in [
            ("01","DATA INGESTION","Raw CSV with 10 sensor channels + 6-class condition label"),
            ("02","EDA & CLEANING","Null checks, duplicate check, type validation"),
            ("03","LABEL ENCODING","Motor Condition → integer class via LabelEncoder"),
            ("04","TRAIN/TEST SPLIT","80/20 random split"),
            ("05","MODEL TRAINING","Logistic Regression · SVM · Random Forest"),
            ("06","EVALUATION","Accuracy · Precision · Recall · F1"),
            ("07","SERIALISATION","Best model saved as model.pkl"),
            ("08","DEPLOYMENT","Streamlit app with blink alerts & alarm sounds"),
        ]:
            st.markdown(f"""
            <div style="display:flex;align-items:flex-start;gap:14px;margin-bottom:12px;
                         padding:11px 14px;background:rgba(255,179,0,0.03);
                         border:1px solid rgba(255,179,0,0.14);border-radius:8px;">
                <div style="font-family:'Orbitron',monospace;font-size:1.1rem;
                             font-weight:900;color:#e65c00;min-width:32px;">{num}</div>
                <div>
                    <div style="font-family:'Orbitron',monospace;font-size:0.75rem;
                                 color:#ffb300;letter-spacing:2px;margin-bottom:3px;">{title}</div>
                    <div style="font-size:0.9rem;color:#b89a5a;">{desc}</div>
                </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card"><div class="section-head">TECH STACK</div>',
                    unsafe_allow_html=True)
        for icon,name,desc in [
            ("🐍","Python 3.10+","Core language"),("🎈","Streamlit","Web interface"),
            ("🌲","Scikit-learn","ML models"),("🐼","Pandas","Data wrangling"),
            ("🔢","NumPy","Numerical ops"),("📊","Matplotlib","Visualisations"),
            ("🎨","Seaborn","Statistical plots"),("🔊","Web Audio API","Alarm sounds"),
        ]:
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:12px;padding:9px 0;
                         border-bottom:1px solid rgba(255,179,0,0.09);">
                <span style="font-size:1.4rem;">{icon}</span>
                <div>
                    <div style="font-family:'Orbitron',monospace;font-size:0.78rem;
                                 color:#ffb300;letter-spacing:1px;">{name}</div>
                    <div style="font-size:0.8rem;color:#b89a5a;">{desc}</div>
                </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="glass-card" style="margin-top:16px;"><div class="section-head">ALARM GUIDE</div>',
                    unsafe_allow_html=True)
        for cond,col,sound in [
            ("Normal",       "#39ff14","🔔 Double ding chime"),
            ("Bearing Fault","#ff073a","🚨 Rapid 5-pulse siren"),
            ("Overheating",  "#ff6b00","⚠️ Slow rising alarm"),
            ("Misalignment", "#00aaff","⚡ Triple warning beep"),
            ("Stator Fault", "#cc44ff","🚨 Rapid 5-pulse siren"),
            ("Rotor Fault",  "#ff073a","🚨 Rising error alarm"),
        ]:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                         padding:6px 0;border-bottom:1px solid rgba(255,179,0,0.07);">
                <span style="font-family:'Share Tech Mono',monospace;font-size:0.78rem;
                             color:{col};">{cond}</span>
                <span style="font-size:0.8rem;color:#b89a5a;">{sound}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="footer-bar">MOTORMIND AI · 6-CLASS INDUSTRIAL DIAGNOSTICS · BLINK + SOUND ALERTS</div>',
                unsafe_allow_html=True)
