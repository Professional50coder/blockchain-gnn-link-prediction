"""
utils/theme.py: colours and CSS for the dashboard, in dark and light.

Risk runs from cool to warm (blue, teal, amber, red). The four steps were checked for colour blindness on both
card backgrounds, and a level is always written out as well, never shown by colour alone.
"""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

FONT = "'Hanken Grotesk','Segoe UI',system-ui,sans-serif"
SHOW = "'Archivo','Hanken Grotesk','Segoe UI',sans-serif"  # display face: headings and figures
LEVELS = ["Critical", "High", "Medium", "Low", "Clean"]

DARK = {
    "bg": "#0A1122", "bg2": "#0A1122", "sidebar": "#0E1730", "card": "#121C36", "card2": "#18254A",
    "glass": "rgba(18,28,54,0.9)", "field": "#18254A",
    "primary": "#4C95FF", "primary2": "#84B9F3", "button": "#2466D1", "accent": "#9887EF", "teal": "#00A888",
    "success": "#35C28A", "danger": "#EE5B60", "warning": "#E0A021", "pink": "#E24D8B", "purple": "#9887EF",
    "yellow": "#D28E05", "info": "#84B9F3",
    "text": "#EEF3FC", "text_muted": "#A3B3CE", "text_subtle": "#8496B6",
    "border": "#223056", "border2": "#33446F", "separator": "#223056",
    "grad_start": "#4C95FF", "grad_mid": "#4C95FF", "grad_end": "#4C95FF",
    "plotly": "chain_dark",
    "risk": {"Critical": "#E0343C", "High": "#D28E05", "Medium": "#00A888", "Low": "#338CED", "Clean": "#5A6D96"},
    "diverging": [[0, "#EB6263"], [0.5, "#26335A"], [1, "#519CED"]],
}
LIGHT = {
    "bg": "#F4F7FC", "bg2": "#F4F7FC", "sidebar": "#FFFFFF", "card": "#FFFFFF", "card2": "#EDF2FA",
    "glass": "rgba(255,255,255,0.95)", "field": "#FFFFFF",
    "primary": "#1F66D6", "primary2": "#1757AC", "button": "#1F66D6", "accent": "#6A4CE2", "teal": "#008A72",
    "success": "#0B7A4B", "danger": "#C8242C", "warning": "#9A5B00", "pink": "#C2356F", "purple": "#6A4CE2",
    "yellow": "#D98A00", "info": "#1757AC",
    "text": "#101A30", "text_muted": "#51617D", "text_subtle": "#5F6F8B",
    "border": "#D5DEEC", "border2": "#B9C6DB", "separator": "#D5DEEC",
    "grad_start": "#1F66D6", "grad_mid": "#1F66D6", "grad_end": "#1F66D6",
    "plotly": "chain_light",
    "risk": {"Critical": "#C8242C", "High": "#D98A00", "Medium": "#009A80", "Low": "#2F6FE0", "Clean": "#A9BAD6"},
    "diverging": [[0, "#C8242C"], [0.5, "#EFEFEF"], [1, "#1F66D6"]],
}

for _p in (DARK, LIGHT):
    _axis = dict(gridcolor=_p["border"], linecolor=_p["border2"], zerolinecolor=_p["border2"], automargin=True, title=dict(standoff=10, font=dict(size=14)))
    pio.templates[_p["plotly"]] = go.layout.Template(layout=dict(
        colorway=[_p["primary"], _p["yellow"], _p["teal"], _p["pink"], _p["accent"]],
        font=dict(family="Hanken Grotesk, Segoe UI, sans-serif", color=_p["text_muted"], size=14),
        title=dict(font=dict(family="Archivo, Hanken Grotesk, sans-serif", size=20, color=_p["text"], weight=700)), hoverdistance=40,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis=_axis, yaxis=_axis,
        colorscale=dict(diverging=_p["diverging"]),
        hoverlabel=dict(bgcolor=_p["card2"], bordercolor=_p["border2"], font=dict(color=_p["text"], family="Hanken Grotesk, Segoe UI, sans-serif"), align="left"),
        scene={a: dict(gridcolor=_p["border"], backgroundcolor="rgba(0,0,0,0)", color=_p["text_muted"]) for a in ("xaxis", "yaxis", "zaxis")}))


def get_palette() -> dict:
    return DARK if st.session_state.get("dark_mode", True) else LIGHT


def inject_css(dark: bool) -> None:
    from utils.ui import SCENES_CSS
    p = DARK if dark else LIGHT

    # ── Base app overrides ───────────────────────────────────────────────
    if dark:
        base = f"""
    .stApp{{
        background:{p['bg']}!important;
        min-height:100vh;
    }}
    section[data-testid="stSidebar"]{{
        background:{p['sidebar']}!important;
        backdrop-filter:saturate(180%) blur(24px);
        -webkit-backdrop-filter:saturate(180%) blur(24px);
        border-right:1px solid {p['border2']}!important;
    }}
    .stApp p,.stApp li,.stApp label{{color:{p['text_muted']};}}
    .stApp h1,.stApp h2,.stApp h3,.stApp h4{{color:{p['text']};}}
    [data-testid="stMetricValue"]{{color:{p['text']}!important;font-weight:700!important;}}
    [data-testid="stMetricLabel"]{{color:{p['text_muted']}!important;font-size:0.86rem!important;}}
    [data-testid="stMetricDelta"]{{font-size:0.86rem!important;}}
    .stApp .stTextInput input{{
        background:rgba(255,255,255,0.06)!important;color:{p['text']}!important;
        border:1px solid {p['border2']}!important;border-radius:10px!important;
        transition:border-color 0.15s;
    }}
    .stApp .stTextInput input:focus{{border-color:{p['primary']}!important;box-shadow:0 0 0 3px rgba(10,132,255,0.15)!important;}}
    .stApp .stSelectbox [data-baseweb="select"]>div{{background:rgba(255,255,255,0.06)!important;border:1px solid {p['border2']}!important;border-radius:10px!important;}}
    .stApp .stNumberInput input{{background:rgba(255,255,255,0.06)!important;color:{p['text']}!important;border:1px solid {p['border2']}!important;border-radius:10px!important;}}
    .stApp .stSlider [data-testid="stSliderThumb"]{{background:{p['primary']}!important;}}
    .stApp .stRadio label{{color:{p['text_muted']}!important;}}
    .stApp .stRadio [data-baseweb="radio"] div{{border-color:{p['primary']}!important;}}
    [data-testid="stSidebar"] .stRadio label{{color:{p['text']}!important;font-size:0.84rem!important;font-weight:500!important;}}
    .stApp [data-testid="stExpander"]{{border:1px solid {p['border']}!important;border-radius:12px!important;background:{p['card']}!important;}}
    .stApp [data-testid="stExpander"] summary{{color:{p['text_muted']}!important;}}
    .stTabs [data-baseweb="tab-list"]{{background:rgba(255,255,255,0.04)!important;border-radius:12px!important;padding:3px!important;gap:2px!important;}}
    .stTabs [data-baseweb="tab"]{{border-radius:10px!important;color:{p['text_muted']}!important;font-weight:600!important;}}
    .stTabs [aria-selected="true"]{{background:{p['primary']}!important;color:#fff!important;}}
    .stDownloadButton>button,.stButton>button{{
        border-radius:10px!important;font-weight:600!important;font-size:0.84rem!important;
        transition:all 0.18s cubic-bezier(0.34,1.56,0.64,1)!important;
    }}
    .stButton>button[kind="primary"]{{
        background:{p['button']}!important;
        border:none!important;color:white!important;
        box-shadow:0 4px 16px rgba(10,132,255,0.30)!important;
    }}
    .stButton>button[kind="primary"]:hover{{transform:translateY(-1px);box-shadow:0 6px 20px rgba(10,132,255,0.40)!important;}}
    .stDataFrame{{background:{p['card']}!important;border-radius:12px!important;overflow:hidden;}}
    .stDataFrame th{{background:rgba(255,255,255,0.06)!important;color:{p['text']}!important;font-weight:700!important;}}
    .stDataFrame td{{color:{p['text_muted']}!important;}}
"""
    else:
        base = f"""
    .stApp{{
        background:{p['bg']}!important;
        min-height:100vh;
    }}
    section[data-testid="stSidebar"]{{
        background:{p['sidebar']}!important;
        backdrop-filter:saturate(180%) blur(24px);
        -webkit-backdrop-filter:saturate(180%) blur(24px);
        border-right:1px solid {p['border']}!important;
        box-shadow:4px 0 24px rgba(0,0,0,0.06)!important;
    }}
    .stApp p,.stApp li{{color:{p['text_muted']};}}
    .stApp h1,.stApp h2,.stApp h3,.stApp h4{{color:{p['text']};}}
    [data-testid="stMetricValue"]{{color:{p['text']}!important;font-weight:700!important;}}
    [data-testid="stMetricLabel"]{{color:{p['text_muted']}!important;font-size:0.86rem!important;}}
    .stApp .stTextInput input{{
        background:#fff!important;color:{p['text']}!important;
        border:1.5px solid {p['border2']}!important;border-radius:10px!important;
        box-shadow:0 1px 4px rgba(0,0,0,0.04)!important;transition:border-color 0.15s;
    }}
    .stApp .stTextInput input:focus{{border-color:{p['primary']}!important;box-shadow:0 0 0 4px rgba(0,122,255,0.12)!important;}}
    .stApp .stSelectbox [data-baseweb="select"]>div{{background:#fff!important;border:1.5px solid {p['border2']}!important;border-radius:10px!important;}}
    .stApp .stNumberInput input{{background:#fff!important;border:1.5px solid {p['border2']}!important;border-radius:10px!important;}}
    .stApp .stRadio label{{color:{p['text']}!important;}}
    [data-testid="stSidebar"] .stRadio label{{font-size:0.84rem!important;font-weight:500!important;}}
    .stApp [data-testid="stExpander"]{{border:1.5px solid {p['border']}!important;border-radius:12px!important;background:{p['card']}!important;box-shadow:0 2px 8px rgba(0,0,0,0.04)!important;}}
    .stTabs [data-baseweb="tab-list"]{{background:rgba(0,0,0,0.04)!important;border-radius:12px!important;padding:3px!important;gap:2px!important;}}
    .stTabs [data-baseweb="tab"]{{border-radius:10px!important;color:{p['text_muted']}!important;font-weight:600!important;}}
    .stTabs [aria-selected="true"]{{background:{p['primary']}!important;color:#fff!important;}}
    .stDownloadButton>button,.stButton>button{{border-radius:10px!important;font-weight:600!important;font-size:0.84rem!important;transition:all 0.18s cubic-bezier(0.34,1.56,0.64,1)!important;}}
    .stButton>button[kind="primary"]{{
        background:{p['button']}!important;
        border:none!important;color:white!important;
        box-shadow:0 4px 16px rgba(0,122,255,0.28)!important;
    }}
    .stButton>button[kind="primary"]:hover{{transform:translateY(-2px)!important;box-shadow:0 8px 24px rgba(0,122,255,0.36)!important;}}
    .stDataFrame{{background:{p['card']}!important;border-radius:12px!important;overflow:hidden;border:1px solid {p['border']}!important;box-shadow:0 2px 8px rgba(0,0,0,0.04)!important;}}
    .stDataFrame th{{background:linear-gradient(90deg,rgba(0,122,255,0.06),rgba(88,86,214,0.04))!important;color:{p['text']}!important;font-weight:700!important;}}
    .stDataFrame td{{color:{p['text']}!important;}}
"""

    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400..750&family=Archivo:wdth,wght@62..125,100..900&family=JetBrains+Mono:wght@400;500;600&display=swap');

html,body,[class*="css"]{{font-family:{FONT}!important;-webkit-font-smoothing:antialiased;}}
#MainMenu,footer,[data-testid="stToolbar"]{{visibility:hidden;}}

{base}

/* ══════════════════════════════════════════
   PRODUCT BRANDING
══════════════════════════════════════════ */
.product-badge{{
    display:inline-block;
    background:{p['button']};
    color:#fff;border-radius:999px;padding:3px 12px;
    font-size:0.86rem;font-weight:800;vertical-align:middle;
    box-shadow:{'0 2px 12px rgba(10,132,255,0.35)' if dark else '0 2px 12px rgba(0,122,255,0.30)'};
}}

/* ══════════════════════════════════════════
   PAGE HEADERS
══════════════════════════════════════════ */
.main-header{{
    font-family:{FONT};font-size:2.1rem;font-weight:900;letter-spacing:-1px;
    background:linear-gradient(135deg,{p['grad_start']} 0%,{p['grad_mid']} 50%,{p['grad_end']} 100%);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
    text-align:center;margin-bottom:0.3rem;line-height:1.15;}}
.sub-header{{
    text-align:center;color:{p['text_muted']};font-size:0.88rem;font-weight:400;
    margin-bottom:1.8rem;letter-spacing:0.1px;}}
.section-label{{
    font-size:0.86rem;font-weight:800;
    color:{p['text_subtle']};margin-bottom:0.6rem;}}
.page-eyebrow{{
    font-size:0.86rem;font-weight:700;
    color:{p['primary']};margin-bottom:0.3rem;}}

/* ══════════════════════════════════════════
   HERO SECTION (B2B overview)
══════════════════════════════════════════ */
.hero-wrap{{
    background:{'linear-gradient(145deg,rgba(10,132,255,0.08),rgba(94,92,230,0.06),rgba(191,90,242,0.05))' if dark else 'linear-gradient(145deg,rgba(0,122,255,0.07),rgba(88,86,214,0.05),rgba(175,82,222,0.04))'};
    border:1px solid {'rgba(10,132,255,0.18)' if dark else 'rgba(0,122,255,0.14)'};
    border-radius:24px;padding:2.2rem 2.4rem;margin-bottom:1.2rem;
    backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);
    position:relative;overflow:hidden;}}
.hero-title{{
    font-size:2.4rem;font-weight:900;letter-spacing:-1.2px;line-height:1.1;
    background:linear-gradient(135deg,{p['grad_start']},{p['grad_mid']},{p['grad_end']});
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
    margin-bottom:0.6rem;}}
.hero-sub{{
    font-size:0.95rem;color:{p['text_muted']};font-weight:400;line-height:1.6;max-width:560px;}}
.hero-stat-row{{display:flex;gap:2rem;margin-top:1.4rem;flex-wrap:wrap;}}
.hero-stat{{}}
.hero-stat-num{{
    font-size:1.8rem;font-weight:900;letter-spacing:-1px;color:{p['text']};
    font-variant-numeric:tabular-nums;}}
.hero-stat-label{{font-size:0.86rem;color:{p['text_muted']};font-weight:500;margin-top:1px;}}

/* ══════════════════════════════════════════
   METRIC / KPI CARDS
══════════════════════════════════════════ */
.metric-card{{
    background:{'rgba(255,255,255,0.05)' if dark else p['card']};
    border-radius:20px;padding:1.1rem 1.3rem;
    border:1px solid {p['border']};
    box-shadow:{'0 2px 20px rgba(0,0,0,0.4),0 0 0 1px rgba(255,255,255,0.04)' if dark else '0 2px 12px rgba(0,0,0,0.06),0 8px 32px rgba(0,122,255,0.05)'};
    backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);
    transition:all 0.22s cubic-bezier(0.34,1.56,0.64,1);}}
.metric-card:hover{{
    transform:translateY(-3px);
    border-color:{'rgba(10,132,255,0.35)' if dark else 'rgba(0,122,255,0.25)'};
    box-shadow:{'0 8px 32px rgba(0,0,0,0.5),0 0 0 1px rgba(10,132,255,0.20)' if dark else '0 8px 32px rgba(0,122,255,0.12),0 2px 8px rgba(0,0,0,0.08)'};}}

.fraud-alert{{
    background:{'rgba(255,69,58,0.07)' if dark else '#FFF5F5'};
    padding:1rem 1.2rem;border-radius:16px;
    border:1px solid {'rgba(255,69,58,0.22)' if dark else 'rgba(255,59,48,0.20)'};
    box-shadow:{'0 2px 12px rgba(255,69,58,0.08)' if dark else '0 2px 12px rgba(255,59,48,0.07)'};}}
.success-box{{
    background:{'rgba(48,209,88,0.06)' if dark else '#F0FFF4'};
    padding:1rem 1.2rem;border-radius:16px;
    border:1px solid {'rgba(48,209,88,0.20)' if dark else 'rgba(52,199,89,0.22)'};}}
.warning-box{{
    background:{'rgba(255,159,10,0.07)' if dark else '#FFFBF0'};
    padding:1rem 1.2rem;border-radius:16px;
    border:1px solid {'rgba(255,159,10,0.22)' if dark else 'rgba(255,149,0,0.22)'};}}
.info-box{{
    background:{'rgba(94,92,230,0.06)' if dark else '#F5F0FF'};
    padding:1rem 1.2rem;border-radius:16px;
    border:1px solid {'rgba(94,92,230,0.20)' if dark else 'rgba(88,86,214,0.18)'};}}

/* ══════════════════════════════════════════
   VALUE PROPOSITION (B2B)
══════════════════════════════════════════ */
.value-card{{
    background:{'rgba(255,255,255,0.04)' if dark else p['card']};
    border:1px solid {p['border']};border-radius:20px;
    padding:1.3rem 1.4rem;
    transition:all 0.22s cubic-bezier(0.34,1.56,0.64,1);
    box-shadow:{'0 2px 16px rgba(0,0,0,0.3)' if dark else '0 2px 12px rgba(0,0,0,0.05)'};}}
.value-card:hover{{
    transform:translateY(-4px);
    border-color:{'rgba(10,132,255,0.30)' if dark else 'rgba(0,122,255,0.22)'};
    box-shadow:{'0 12px 40px rgba(0,0,0,0.45),0 0 0 1px rgba(10,132,255,0.15)' if dark else '0 12px 40px rgba(0,122,255,0.10)'};}}
.value-icon{{
    width:44px;height:44px;border-radius:12px;
    display:flex;align-items:center;justify-content:center;
    font-size:1.3rem;margin-bottom:0.7rem;}}
.value-title{{font-size:0.92rem;font-weight:700;color:{p['text']};margin-bottom:0.3rem;}}
.value-desc{{font-size:0.86rem;color:{p['text_muted']};line-height:1.55;}}

/* ══════════════════════════════════════════
   INTEGRATION / TECH BADGES
══════════════════════════════════════════ */
.integration-badge{{
    display:inline-flex;align-items:center;gap:5px;
    background:{'rgba(255,255,255,0.06)' if dark else p['card']};
    border:1px solid {p['border2']};border-radius:10px;
    padding:5px 12px;font-size:0.86rem;font-weight:600;color:{p['text_muted']};
    margin:3px;transition:all 0.15s;}}
.integration-badge:hover{{
    border-color:{p['primary']};color:{p['primary']};
    background:{'rgba(10,132,255,0.08)' if dark else 'rgba(0,122,255,0.06)'};}}

.protocol-tag{{
    display:inline-block;
    background:{'rgba(10,132,255,0.10)' if dark else 'rgba(0,122,255,0.08)'};
    color:{p['primary']};border-radius:999px;
    padding:3px 11px;font-size:0.86rem;font-family:'JetBrains Mono',monospace;font-weight:500;
    margin:2px;border:1px solid {'rgba(10,132,255,0.20)' if dark else 'rgba(0,122,255,0.18)'};}}
.event-tag{{
    display:inline-block;
    background:{'rgba(48,209,88,0.08)' if dark else 'rgba(52,199,89,0.08)'};
    color:{p['success']};border-radius:999px;
    padding:3px 11px;font-size:0.86rem;font-family:'JetBrains Mono',monospace;font-weight:500;
    margin:2px;border:1px solid {'rgba(48,209,88,0.20)' if dark else 'rgba(52,199,89,0.20)'};}}

/* ══════════════════════════════════════════
   ADDRESS / WALLET CHIPS
══════════════════════════════════════════ */
.contract-badge{{
    background:{'rgba(94,92,230,0.10)' if dark else 'rgba(88,86,214,0.08)'};
    border:1px solid {'rgba(94,92,230,0.28)' if dark else 'rgba(88,86,214,0.22)'};
    border-radius:8px;padding:0.3rem 0.9rem;
    color:{'#A0A0FF' if dark else p['accent']};
    font-size:0.86rem;font-weight:600;display:inline-block;margin:2px 0;}}
.eoa-badge{{
    background:{'rgba(48,209,88,0.08)' if dark else 'rgba(52,199,89,0.07)'};
    border:1px solid {'rgba(48,209,88,0.25)' if dark else 'rgba(52,199,89,0.22)'};
    border-radius:8px;padding:0.3rem 0.9rem;
    color:{p['success']};
    font-size:0.86rem;font-weight:600;display:inline-block;margin:2px 0;}}
.wallet-address-full{{
    font-family:'JetBrains Mono',monospace;font-size:0.86rem;
    background:{'rgba(255,255,255,0.04)' if dark else 'rgba(0,122,255,0.04)'};
    border:1px solid {p['border2']};border-radius:10px;
    padding:0.5rem 0.9rem;color:{p['primary']};
    word-break:break-all;letter-spacing:0.2px;display:block;margin:4px 0;}}
.valid-address{{color:{p['success']};font-size:0.86rem;font-weight:600;}}
.invalid-address{{color:{p['danger']};font-size:0.86rem;font-weight:600;}}
.history-pill{{
    display:inline-block;
    background:{'rgba(255,255,255,0.06)' if dark else 'rgba(0,0,0,0.04)'};
    color:{p['text_muted']};border-radius:999px;
    padding:3px 11px;font-size:0.86rem;font-family:'JetBrains Mono',monospace;
    margin:2px;border:1px solid {p['border2']};}}

/* ══════════════════════════════════════════
   RISK BADGES
══════════════════════════════════════════ */
.risk-critical,.risk-high,.risk-medium,.risk-low{{display:inline-flex;align-items:center;gap:7px;padding:3px 12px;border-radius:999px;font-size:0.8rem;font-weight:650;color:{p['text']};background:{p['card2']};}}
.risk-critical::before,.risk-high::before,.risk-medium::before,.risk-low::before{{content:'';width:9px;height:9px;border-radius:3px;background:var(--c);}}
.risk-critical{{--c:{p['risk']['Critical']};}}.risk-high{{--c:{p['risk']['High']};}}.risk-medium{{--c:{p['risk']['Medium']};}}.risk-low{{--c:{p['risk']['Low']};}}

/* ══════════════════════════════════════════
   FORMULA / CODE BLOCKS
══════════════════════════════════════════ */
.formula-block{{
    font-family:'JetBrains Mono',monospace;font-size:0.81rem;
    background:{'rgba(0,0,0,0.30)' if dark else 'rgba(0,122,255,0.04)'};
    border:1px solid {p['border']};
    border-left:3px solid {p['accent']};
    border-radius:0 10px 10px 0;padding:0.7rem 1.1rem;
    color:{'#9D9BFF' if dark else p['accent']};
    margin:0.4rem 0;line-height:1.65;}}

/* ══════════════════════════════════════════
   LAYER / ARCHITECTURE CARDS
══════════════════════════════════════════ */
.layer-card{{
    background:{'rgba(255,255,255,0.03)' if dark else p['card']};
    border:1px solid {p['border']};border-radius:16px;
    padding:1rem 1.2rem;margin:0.35rem 0;
    box-shadow:{'0 2px 12px rgba(0,0,0,0.25)' if dark else '0 2px 8px rgba(0,0,0,0.04)'};
    transition:border-color 0.15s;}}
.layer-card:hover{{border-color:{'rgba(10,132,255,0.30)' if dark else 'rgba(0,122,255,0.22)'};}}
.layer-title{{font-weight:700;font-size:0.88rem;margin-bottom:0.2rem;}}
.layer-detail{{font-size:0.86rem;color:{p['text_muted']};line-height:1.55;}}

/* ══════════════════════════════════════════
   STATUS INDICATORS
══════════════════════════════════════════ */
.status-dot-green{{
    display:inline-block;width:8px;height:8px;border-radius:999px;
    background:{p['success']};
    box-shadow:0 0 6px {'rgba(48,209,88,0.6)' if dark else 'rgba(52,199,89,0.5)'};
    animation:pulse-green 2s infinite;}}
.status-dot-blue{{
    display:inline-block;width:8px;height:8px;border-radius:999px;
    background:{p['primary']};
    box-shadow:0 0 6px {'rgba(10,132,255,0.6)' if dark else 'rgba(0,122,255,0.5)'};
    animation:pulse-blue 2s infinite;}}
.status-dot-red{{
    display:inline-block;width:8px;height:8px;border-radius:999px;
    background:{p['danger']};opacity:0.8;}}
@keyframes pulse-green{{0%,100%{{box-shadow:0 0 6px {'rgba(48,209,88,0.6)' if dark else 'rgba(52,199,89,0.5)'};}}50%{{box-shadow:0 0 12px {'rgba(48,209,88,0.9)' if dark else 'rgba(52,199,89,0.7)'};}}}}
@keyframes pulse-blue{{0%,100%{{box-shadow:0 0 6px {'rgba(10,132,255,0.6)' if dark else 'rgba(0,122,255,0.5)'};}}50%{{box-shadow:0 0 12px {'rgba(10,132,255,0.9)' if dark else 'rgba(0,122,255,0.7)'};}}}}

/* ══════════════════════════════════════════
   SIDEBAR PRODUCT LOGO
══════════════════════════════════════════ */
.sidebar-logo{{
    text-align:center;padding:1.2rem 0 0.8rem;
}}
.sidebar-logo-icon{{
    width:56px;height:56px;border-radius:16px;margin:0 auto 0.6rem;
    background:{p['button']};
    display:flex;align-items:center;justify-content:center;
    font-size:1.8rem;
    box-shadow:{'0 8px 24px rgba(10,132,255,0.35)' if dark else '0 8px 24px rgba(0,122,255,0.30)'};
}}
.sidebar-product-name{{
    font-size:0.98rem;font-weight:800;letter-spacing:-0.3px;
    background:{p['button']};
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
}}
.sidebar-tagline{{
    font-size:0.86rem;font-weight:700;
    color:{p['text_subtle']};margin-top:2px;
}}

/* ══════════════════════════════════════════
   CONNECTION STATUS PILLS
══════════════════════════════════════════ */
.conn-pill{{
    display:flex;align-items:center;gap:6px;
    background:{'rgba(255,255,255,0.05)' if dark else 'rgba(0,0,0,0.04)'};
    border:1px solid {p['border']};border-radius:999px;
    padding:5px 12px;font-size:0.86rem;font-weight:600;color:{p['text_muted']};
    margin:3px 0;}}
.conn-pill.connected{{
    border-color:{'rgba(48,209,88,0.30)' if dark else 'rgba(52,199,89,0.28)'};
    color:{p['success']};
    background:{'rgba(48,209,88,0.06)' if dark else 'rgba(52,199,89,0.06)'};}}
.conn-pill.disconnected{{
    border-color:{'rgba(255,69,58,0.25)' if dark else 'rgba(255,59,48,0.22)'};
    color:{p['danger']};
    background:{'rgba(255,69,58,0.05)' if dark else 'rgba(255,59,48,0.05)'};}}

/* ══════════════════════════════════════════
   MISC
══════════════════════════════════════════ */
.footer-text{{
    text-align:center;color:{p['text_subtle']};font-size:0.86rem;
    padding:2rem 0 1rem;letter-spacing:0.3px;}}
.footer-text strong{{color:{p['text_muted']};}}
.stDataFrame td{{white-space:pre-wrap!important;word-break:break-all!important;}}
.stDataFrame th{{font-family:{FONT}!important;font-weight:700!important;letter-spacing:0.2px!important;}}
[data-testid="metric-container"] [data-testid="stMetricValue"]{{font-family:{FONT};font-weight:800;font-size:1.7rem!important;letter-spacing:-0.5px;}}
.stTabs [data-baseweb="tab"]{{font-family:{FONT};font-weight:600;font-size:0.83rem;padding:6px 14px!important;}}
[data-testid="stSidebar"] hr{{border-color:{p['separator']}!important;margin:0.6rem 0!important;}}
.stApp hr{{border-color:{p['separator']}!important;opacity:0.6;}}
.stApp [data-testid="stMarkdownContainer"] a{{color:{p['primary']}!important;text-decoration:none!important;}}
.stApp [data-testid="stMarkdownContainer"] a:hover{{text-decoration:underline!important;}}

/* ══════════════════════════════════════════
   KEYFRAME ANIMATIONS
══════════════════════════════════════════ */
@keyframes slideInUp{{0%{{opacity:0;transform:translateY(18px);}}100%{{opacity:1;transform:translateY(0);}}}}
@keyframes fadeInScale{{0%{{opacity:0;transform:scale(0.95);}}100%{{opacity:1;transform:scale(1);}}}}
@keyframes shimmerFlow{{0%{{background-position:-200% center;}}100%{{background-position:200% center;}}}}
@keyframes gradientShift{{0%,100%{{background-position:0% 50%;}}50%{{background-position:100% 50%;}}}}
@keyframes glowPulse{{0%,100%{{box-shadow:0 0 10px {'rgba(10,132,255,0.25)' if dark else 'rgba(0,122,255,0.2)'};}}50%{{box-shadow:0 0 28px {'rgba(10,132,255,0.55)' if dark else 'rgba(0,122,255,0.4)'};}}}}
@keyframes floatUp{{0%,100%{{transform:translateY(0);}}50%{{transform:translateY(-5px);}}}}
@keyframes borderGlow{{0%,100%{{border-color:{p['border']};}}50%{{border-color:{p['primary']};}}}}
@keyframes countUp{{from{{opacity:0;transform:translateY(12px);}}to{{opacity:1;transform:translateY(0);}}}}
@keyframes rippleOut{{from{{transform:scale(0);opacity:0.5;}}to{{transform:scale(3.5);opacity:0;}}}}
@keyframes fillBar{{from{{width:0%;}}to{{width:var(--bar-w);}}}}
@keyframes scanLine{{0%{{top:-5%;}}100%{{top:110%;}}}}
@keyframes particleFloat{{0%,100%{{transform:translateY(0) translateX(0);opacity:0.6;}}33%{{transform:translateY(-8px) translateX(4px);opacity:1;}}66%{{transform:translateY(-4px) translateX(-3px);opacity:0.8;}}}}

/* ══════════════════════════════════════════
   ENTRANCE ANIMATIONS (staggered)
══════════════════════════════════════════ */
.hero-wrap{{animation:fadeInScale 0.5s cubic-bezier(0.34,1.56,0.64,1) both;}}
.metric-card{{animation:slideInUp 0.4s ease both;}}
.layer-card{{animation:slideInUp 0.35s ease both;transition:all 0.22s cubic-bezier(0.34,1.56,0.64,1);}}
.value-card{{animation:slideInUp 0.4s ease both;}}
.formula-block{{animation:fadeInScale 0.3s ease both;transition:all 0.18s ease;}}
.formula-block:hover{{background:{'rgba(0,0,0,0.40)' if dark else 'rgba(0,122,255,0.07)'};border-left-color:{p['primary']};transform:translateX(2px);}}
.layer-card:hover{{border-color:{'rgba(10,132,255,0.35)' if dark else 'rgba(0,122,255,0.25)'};box-shadow:{'0 6px 24px rgba(0,0,0,0.4),0 0 0 1px rgba(10,132,255,0.12)' if dark else '0 6px 20px rgba(0,122,255,0.10)'};transform:translateX(4px);}}

/* ══════════════════════════════════════════
   ANIMATED GRADIENT TEXT
══════════════════════════════════════════ */
.animated-gradient-text{{
    background:linear-gradient(270deg,{p['grad_start']},{p['grad_mid']},{p['grad_end']},{p['primary2']},{p['grad_start']});
    background-size:400% 400%;
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
    animation:gradientShift 6s ease infinite;}}

/* ══════════════════════════════════════════
   MATH TOOLTIP SYSTEM
   Usage: <span class="math-term">ROC-AUC
            <span class="math-popup">...</span>
          </span>
══════════════════════════════════════════ */
.math-term{{
    position:relative;display:inline-block;
    border-bottom:1px dashed {p['primary']};cursor:help;color:{p['primary']};
    font-weight:600;transition:color 0.15s;}}
.math-term:hover{{color:{p['primary2']};}}
.math-term .math-popup{{
    visibility:hidden;opacity:0;
    position:absolute;z-index:9999;
    bottom:130%;left:50%;transform:translateX(-50%) scale(0.96);
    background:{'rgba(17,18,32,0.98)' if dark else 'rgba(255,255,255,0.98)'};
    border:1px solid {'rgba(10,132,255,0.40)' if dark else 'rgba(0,122,255,0.30)'};
    border-radius:14px;padding:14px 18px;
    min-width:300px;max-width:440px;
    box-shadow:{'0 16px 56px rgba(0,0,0,0.65),0 0 0 1px rgba(10,132,255,0.15)' if dark else '0 12px 40px rgba(0,0,0,0.18),0 0 0 1px rgba(0,122,255,0.12)'};
    transition:all 0.2s cubic-bezier(0.34,1.56,0.64,1);
    pointer-events:none;white-space:normal;text-align:left;}}
.math-term:hover .math-popup{{visibility:visible;opacity:1;transform:translateX(-50%) scale(1);}}
.math-popup-title{{font-size:0.86rem;font-weight:700;color:{p['text']};margin-bottom:6px;letter-spacing:-0.1px;}}
.math-popup-formula{{
    font-family:'JetBrains Mono',monospace;font-size:0.86rem;
    background:{'rgba(0,0,0,0.32)' if dark else 'rgba(0,122,255,0.05)'};
    border-left:3px solid {p['accent']};border-radius:0 8px 8px 0;
    padding:7px 11px;color:{'#9D9BFF' if dark else p['accent']};
    margin:6px 0;line-height:1.5;}}
.math-popup-desc{{font-size:0.86rem;color:{p['text_muted']};line-height:1.5;margin-top:4px;}}
.math-popup-where{{font-size:0.86rem;color:{p['text_subtle']};margin-top:5px;line-height:1.45;}}

/* ══════════════════════════════════════════
   ANIMATED KPI CARD
══════════════════════════════════════════ */
.kpi-card{{
    background:{'rgba(255,255,255,0.04)' if dark else p['card']};
    border:1px solid {p['border']};border-radius:18px;
    padding:1.1rem 1.3rem;position:relative;overflow:hidden;
    transition:all 0.25s cubic-bezier(0.34,1.56,0.64,1);
    box-shadow:{'0 2px 20px rgba(0,0,0,0.35)' if dark else '0 2px 12px rgba(0,0,0,0.06)'};
    animation:slideInUp 0.4s ease both;}}
.kpi-card::before{{
    content:'';position:absolute;top:0;left:0;right:0;height:3px;
    background:linear-gradient(90deg,{p['grad_start']},{p['grad_mid']},{p['grad_end']});
    background-size:200%;animation:shimmerFlow 3s linear infinite;}}
.kpi-card:hover{{
    transform:translateY(-5px);
    border-color:{'rgba(10,132,255,0.45)' if dark else 'rgba(0,122,255,0.32)'};
    box-shadow:{'0 14px 44px rgba(0,0,0,0.55),0 0 0 1px rgba(10,132,255,0.20)' if dark else '0 14px 40px rgba(0,122,255,0.16)'};}}
.kpi-label{{font-size:0.86rem;font-weight:700;color:{p['text_muted']};margin-bottom:4px;}}
.kpi-value{{font-size:2rem;font-weight:900;letter-spacing:-1px;color:{p['text']};font-variant-numeric:tabular-nums;animation:countUp 0.5s ease;}}
.kpi-delta{{font-size:0.86rem;color:{p['text_muted']};margin-top:3px;}}

/* ══════════════════════════════════════════
   FORMULA CARD (hover to expand context)
══════════════════════════════════════════ */
.formula-card{{
    background:{'rgba(255,255,255,0.03)' if dark else 'rgba(0,122,255,0.03)'};
    border:1px solid {p['border']};border-radius:14px;
    padding:0.9rem 1.1rem;margin:0.45rem 0;
    transition:all 0.2s ease;cursor:default;}}
.formula-card:hover{{
    background:{'rgba(10,132,255,0.07)' if dark else 'rgba(0,122,255,0.06)'};
    border-color:{'rgba(10,132,255,0.28)' if dark else 'rgba(0,122,255,0.22)'};
    transform:translateX(4px);
    box-shadow:{'0 4px 16px rgba(0,0,0,0.25)' if dark else '0 4px 12px rgba(0,122,255,0.08)'};}}
.formula-card-title{{font-size:0.80rem;font-weight:700;color:{p['primary']};margin-bottom:5px;}}
.formula-card-eq{{font-family:'JetBrains Mono',monospace;font-size:0.80rem;color:{'#9D9BFF' if dark else p['accent']};line-height:1.55;}}
.formula-card-desc{{font-size:0.86rem;color:{p['text_muted']};margin-top:5px;line-height:1.45;}}

/* ══════════════════════════════════════════
   SECTION ANIMATED DIVIDER
══════════════════════════════════════════ */
.section-divider{{
    height:1px;margin:1.4rem 0;
    background:linear-gradient(90deg,transparent,{p['primary']},{'rgba(94,92,230,0.6)' if dark else 'rgba(88,86,214,0.4)'},transparent);
    background-size:200%;animation:shimmerFlow 5s linear infinite;}}

/* ══════════════════════════════════════════
   PROBABILITY GAUGE
══════════════════════════════════════════ */
.prob-gauge-wrap{{text-align:center;padding:0.8rem 0;}}
.prob-gauge-value{{
    font-size:2.8rem;font-weight:900;letter-spacing:-2px;
    font-variant-numeric:tabular-nums;
    animation:countUp 0.7s cubic-bezier(0.34,1.56,0.64,1) both;}}
.prob-bar-track{{
    height:10px;border-radius:999px;
    background:{'rgba(255,255,255,0.07)' if dark else 'rgba(0,0,0,0.07)'};
    overflow:hidden;margin:0.5rem 0;position:relative;}}
.prob-bar-fill{{
    height:100%;border-radius:999px;
    background-size:200%;animation:shimmerFlow 2s linear infinite,fillBar 1s cubic-bezier(0.34,1.56,0.64,1) forwards;}}

/* ══════════════════════════════════════════
   ANIMATED RISK BAR
══════════════════════════════════════════ */
.risk-bar-track{{height:10px;border-radius:999px;background:{'rgba(255,255,255,0.07)' if dark else 'rgba(0,0,0,0.06)'};overflow:hidden;margin:4px 0 8px;}}
.risk-bar-fill{{height:100%;border-radius:999px;animation:fillBar 1.1s cubic-bezier(0.34,1.56,0.64,1) forwards;background-size:200%;}}

/* ══════════════════════════════════════════
   METRIC CONTAINER HOVER LIFT
══════════════════════════════════════════ */
[data-testid="metric-container"]{{transition:transform 0.18s ease,box-shadow 0.18s ease;border-radius:12px;}}
[data-testid="metric-container"]:hover{{transform:translateY(-2px);box-shadow:{'0 6px 20px rgba(0,0,0,0.3)' if dark else '0 4px 12px rgba(0,0,0,0.08)'};}}

/* ══════════════════════════════════════════
   BUTTON SHIMMER EFFECT
══════════════════════════════════════════ */
.stButton>button{{position:relative;overflow:hidden;}}
.stButton>button::after{{content:'';position:absolute;inset:0;background:linear-gradient(105deg,transparent 40%,rgba(255,255,255,0.10) 50%,transparent 60%);transform:translateX(-150%);transition:transform 0.5s ease;pointer-events:none;}}
.stButton>button:hover::after{{transform:translateX(150%);}}

/* ══════════════════════════════════════════
   CUSTOM SCROLLBAR
══════════════════════════════════════════ */
::-webkit-scrollbar{{width:5px;height:5px;}}
::-webkit-scrollbar-track{{background:transparent;}}
::-webkit-scrollbar-thumb{{background:{'rgba(255,255,255,0.12)' if dark else 'rgba(0,0,0,0.14)'};border-radius:999px;}}
::-webkit-scrollbar-thumb:hover{{background:{'rgba(255,255,255,0.22)' if dark else 'rgba(0,0,0,0.24)'};}}

/* ══════════════════════════════════════════
   HERO STAT STAGGER
══════════════════════════════════════════ */
.hero-stat:nth-child(1){{animation:countUp 0.5s ease 0.05s both;}}
.hero-stat:nth-child(2){{animation:countUp 0.5s ease 0.12s both;}}
.hero-stat:nth-child(3){{animation:countUp 0.5s ease 0.19s both;}}
.hero-stat:nth-child(4){{animation:countUp 0.5s ease 0.26s both;}}

/* ══════════════════════════════════════════
   CONN PILL ANIMATED BORDER ON HOVER
══════════════════════════════════════════ */
.conn-pill{{transition:all 0.18s ease;}}
.conn-pill:hover{{transform:scale(1.02);box-shadow:{'0 2px 12px rgba(48,209,88,0.15)' if dark else '0 2px 8px rgba(52,199,89,0.12)'};}}

/* ══════════════════════════════════════════
   SIDEBAR LOGO ANIMATION
══════════════════════════════════════════ */
.sidebar-logo-icon{{animation:floatUp 4s ease-in-out infinite;}}
/* ══════════════════════════════════════════
   SCREENS: header with a small animated scene, cards, meters
══════════════════════════════════════════ */
:root{{--sans:{FONT};--ink:{p['text']};--soft:{p['text_muted']};--card:{p['card']};--low:{p['card2']};--line:{p['border']};--blue:{p['primary']};
--node:{'#5A6D96' if dark else '#A9BAD6'};--wire:{'#2A3A64' if dark else '#CCD8EA'};--risk4:{p['risk']['Critical']};--ease:cubic-bezier(.2,.8,.2,1);}}
{SCENES_CSS}
.page-head{{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:32px;align-items:center;margin-bottom:1rem;padding:6px 6px 6px 30px;border-radius:20px;background:{p['card']};border:1px solid {p['border']};}}
.page-head h1{{margin:0;padding:0;font-size:clamp(2.1rem,3.7vw,3.3rem);line-height:1.02;letter-spacing:-.04em;font-weight:760!important;color:{p['text']};}}
.page-head p{{margin:10px 0 0;max-width:34em;font-size:1.15rem;line-height:1.5;color:{p['text_muted']};}}
.page-head .sc{{height:150px;border-radius:14px;background:{p['card2']};padding:10px;}}
.meter-card,.risk-banner{{background:{p['card']};border:1px solid {p['border']};border-radius:14px;}}
.meter-card{{padding:22px 26px;}}
.meter-top{{display:flex;justify-content:space-between;align-items:baseline;font-size:1.25rem;font-weight:620;color:{p['text']};}}
.meter-top b{{font-size:3rem;line-height:1;letter-spacing:-.05em;font-weight:680;font-variant-numeric:tabular-nums;}}
.meter-track{{position:relative;height:16px;margin:16px 0 6px;border-radius:16px;background:{p['card2']};overflow:hidden;}}
.meter-track i{{display:block;height:100%;width:var(--w);border-radius:16px;background:{p['primary']};transform-origin:0 50%;animation:growX 1s var(--ease) both;}}
.meter-track s{{position:absolute;top:0;bottom:0;width:2px;background:{p['card']};}}
.meter-scale{{display:flex;font-size:.88rem;color:{p['text_muted']};}}
.meter-card p{{margin:14px 0 0;color:{p['text_muted']};overflow-wrap:anywhere;}}
.meter-card code{{font-family:'JetBrains Mono',monospace;font-size:.82rem;color:{p['text']};background:none;}}
.risk-banner{{display:flex;align-items:center;flex-wrap:wrap;gap:6px 14px;padding:14px 20px;color:{p['text_muted']};}}
.risk-banner i{{width:14px;height:14px;border-radius:4px;background:var(--c);}}
.risk-banner b{{font-size:1.1rem;color:{p['text']};}}
.tiers{{display:flex;gap:2px;height:22px;border-radius:7px;overflow:hidden;}}
.tiers i{{background:var(--c);transform-origin:0 50%;animation:growX .9s var(--ease) both;}}
.tier-row{{display:grid;grid-template-columns:14px 1fr auto auto;gap:12px;align-items:center;padding:9px 0;border-bottom:1px solid {p['border']};color:{p['text']};}}
.tier-row i{{width:12px;height:12px;border-radius:4px;background:var(--c);}}
.tier-row span{{color:{p['text_muted']};}}
@keyframes growX{{from{{transform:scaleX(0);}}}}

/* ══════════════════════════════════════════
   STREAMLIT'S OWN PARTS, coloured for the chosen mode
══════════════════════════════════════════ */
.stApp{{color:{p['text']};}}
[data-testid="stHeader"]{{background:transparent!important;}}
[data-testid="stExpandSidebarButton"],[data-testid="stExpandSidebarButton"] *,[data-testid="stSidebarCollapseButton"] *{{visibility:visible!important;color:{p['text']}!important;}}
[data-testid="stMainBlockContainer"]{{padding-top:2.2rem!important;padding-bottom:2rem!important;max-width:1360px;}}
[data-testid="stSidebarHeader"]{{height:2.6rem;padding-bottom:0;margin-bottom:0;}}
.stApp :is(h1,h2,h3,h4),.stApp [data-testid="stMetricValue"],.stApp [data-testid="stMetricValue"] *,.meter-top,.sidebar-product-name,.flow b{{font-family:{SHOW}!important;font-stretch:112%;}}
.stApp h2,.stApp h3,.stApp h4{{letter-spacing:-.025em;}}
.stApp h3{{font-size:clamp(1.45rem,2.2vw,2rem)!important;line-height:1.15;font-weight:720!important;animation:widen .8s cubic-bezier(.2,.8,.2,1) both;}}
.stApp h4{{font-size:1.25rem!important;font-weight:680!important;}}
.stMain [data-testid="stMetric"]{{container-type:inline-size;}}
.stApp [data-testid="stMetricValue"]{{font-size:clamp(1.15rem,24cqw,2.1rem)!important;}}
@keyframes widen{{from{{font-stretch:75%;font-weight:300;opacity:.2;}}}}
.page-head>div:first-child{{padding:16px 0;}}
.page-head .w{{display:inline-block;white-space:nowrap;}}
.page-head h1 i{{display:inline-block;font-style:normal;animation:.85s cubic-bezier(.2,.8,.2,1) calc(var(--i)*34ms) backwards;}}
{"".join(f"@keyframes open{i}{{from{{font-stretch:62%;font-weight:100;opacity:0;transform:translateY(.35em);}}60%{{font-stretch:125%;font-weight:900;opacity:1;transform:none;}}}}" for i in range(9))}
.flow{{display:flex;align-items:center;gap:16px;margin:18px 0;color:{p['text']};font-size:1.1rem;}}
.flow span{{position:relative;flex:1;height:14px;background:linear-gradient({p['border2']},{p['border2']}) center/100% 2px no-repeat;}}
.flow i{{position:absolute;top:1px;left:0;width:12px;height:12px;border-radius:50%;background:{p['primary']};opacity:0;animation:send 3s linear infinite;}}
{"".join(f".flow i:nth-child({n + 1}){{animation-delay:{n * -.5}s;}}" for n in range(6))}
@keyframes send{{0%{{left:0;opacity:0;}}12%,80%{{opacity:1;}}100%{{left:calc(var(--reach) - 12px);opacity:0;}}}}
@media(prefers-reduced-motion:reduce){{.stApp h3,.page-head h1 i,.flow i{{animation:none!important;}}.flow i:first-child{{opacity:1;left:calc(var(--reach) - 12px);}}}}
.stApp hr{{border-color:{p['separator']}!important;opacity:1;margin:.9rem 0!important;}}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{{color:{p['text_muted']}!important;opacity:1!important;font-size:.95rem!important;}}

.stMain [data-testid="stMetric"]{{height:100%;background:{p['card']};border:1px solid {p['border']};border-radius:14px;padding:14px 18px;}}
.stApp [data-testid="stMetricLabel"] p{{color:{p['text_muted']}!important;font-size:.92rem!important;}}
.stApp [data-testid="stMetricValue"]{{color:{p['text']}!important;font-weight:650!important;letter-spacing:-.03em;font-variant-numeric:tabular-nums;}}
.stApp [data-testid="stMetricValue"] *{{color:{p['text']}!important;}}
.stApp [data-testid="stMetricDelta"],.stApp [data-testid="stMetricDelta"] *{{color:{p['text_muted']}!important;background:none!important;padding-left:0;}}
[class*="st-key-tier-"] [data-testid="stMetric"]{{border-top:4px solid var(--c);}}
.st-key-tier-critical{{--c:{p['risk']['Critical']};}}.st-key-tier-high{{--c:{p['risk']['High']};}}.st-key-tier-medium{{--c:{p['risk']['Medium']};}}.st-key-tier-low{{--c:{p['risk']['Low']};}}

.stApp .stButton>button,.stApp .stDownloadButton>button{{background:{p['card']}!important;border:1px solid {p['border2']}!important;color:{p['text']}!important;min-height:2.75rem;box-shadow:none!important;transition:border-color .15s,background .15s,transform .15s!important;}}
.stApp .stButton>button *,.stApp .stDownloadButton>button *{{color:inherit!important;}}
.stApp .stButton>button:hover,.stApp .stDownloadButton>button:hover{{border-color:{p['primary']}!important;background:{p['card2']}!important;transform:none!important;}}
.stApp .stButton>button:active{{transform:scale(.98)!important;}}
.stApp .stButton>button[kind="primary"]{{background:{p['button']}!important;border-color:{p['button']}!important;color:#fff!important;}}
.stApp .stButton>button[kind="primary"]:hover{{background:{'#2F74E6' if dark else '#1757AC'}!important;}}
.stApp :focus-visible{{outline:3px solid {p['primary']}!important;outline-offset:2px;}}

.stApp [data-testid="stWidgetLabel"] p{{color:{p['text']}!important;font-weight:550;}}
.stApp [data-testid="stTextInputRootElement"],.stApp [data-testid="stNumberInputContainer"],.stApp [data-testid="stSelectbox"] [data-baseweb="select"]>div,.stApp [data-testid="stSelectbox"] [role="group"]{{background:{p['field']}!important;border:1px solid {p['border2']}!important;border-radius:10px!important;}}
.stApp [data-testid="stTextInputRootElement"]:focus-within,.stApp [data-testid="stNumberInputContainer"]:focus-within{{border-color:{p['primary']}!important;}}
.stApp [data-testid="stTextInputRootElement"] *,.stApp [data-testid="stNumberInputContainer"] *,.stApp [data-testid="stSelectbox"] [data-baseweb="select"] *{{background:transparent!important;color:{p['text']}!important;border-color:transparent;box-shadow:none!important;}}
.stApp [data-testid="stSelectbox"] input,.stApp [data-testid="stSelectbox"] button{{background:transparent!important;color:{p['text']}!important;}}
.stApp input{{border:0!important;box-shadow:none!important;-webkit-text-fill-color:{p['text']};caret-color:{p['text']};}}
.stApp .stTextInput input,.stApp .stNumberInput input{{border:0!important;box-shadow:none!important;background:transparent!important;}}
.stApp input::placeholder{{color:{p['text_subtle']}!important;-webkit-text-fill-color:{p['text_subtle']};opacity:1!important;}}
[data-baseweb="popover"]>div,[data-baseweb="popover"] ul,[data-testid="stSelectboxVirtualDropdown"],[data-testid="stTooltipContent"]{{background:{p['card']}!important;color:{p['text']}!important;}}
[data-baseweb="popover"] li,[data-testid="stSelectboxVirtualDropdown"] *,[data-testid="stTooltipContent"] *{{color:{p['text']}!important;}}
[data-baseweb="popover"] li:hover,[role="option"]:hover,[role="option"][aria-selected="true"]{{background:{p['card2']}!important;}}
[data-testid="stTooltipIcon"] svg{{stroke:{p['text_subtle']}!important;}}
[data-testid="stSliderTickBar"] *,[data-testid="stSliderThumbValue"]{{color:{p['text_muted']}!important;}}

.stApp [data-testid="stRadioOption"]{{border-radius:10px;padding:7px 10px;margin:0;width:100%;transition:background .15s;}}
.stApp [data-testid="stRadioOption"] p{{color:{p['text']}!important;}}
.stApp [data-testid="stRadioOption"]:hover{{background:{p['card2']};}}
[data-testid="stSidebar"] [data-testid="stRadio"],[data-testid="stSidebar"] [role="radiogroup"]{{width:100%;gap:2px;}}
[data-testid="stSidebar"] [role="radiogroup"]{{align-items:stretch!important;}}
[data-testid="stSidebar"] [data-testid="stRadioOption"]>div>div:first-child:not([data-testid]){{display:none!important;}}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked){{background:{p['button']};}}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) *{{color:#fff!important;}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p{{font-size:1rem!important;font-weight:550;}}

.stTabs [role="tablist"],.stTabs [data-baseweb="tab-list"]{{background:{p['card2']}!important;border-radius:12px!important;padding:4px!important;gap:4px!important;border:0!important;width:fit-content;max-width:100%;}}
.stTabs [role="tab"]{{border-radius:9px!important;padding:8px 16px!important;height:auto!important;background:transparent!important;}}
.stTabs [role="tab"] p{{color:{p['text_muted']}!important;font-weight:600!important;font-size:.95rem!important;}}
.stTabs [role="tab"]:hover p{{color:{p['text']}!important;}}
.stTabs [role="tab"][aria-selected="true"]{{background:{p['card']}!important;box-shadow:0 1px 3px rgba(8,16,40,.18)!important;}}
.stTabs [role="tab"][aria-selected="true"] p{{color:{p['text']}!important;}}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"],.stTabs [class*="SelectionIndicator"]{{display:none!important;}}

.stApp [data-testid="stExpander"] details{{background:{p['card']}!important;border:0!important;}}
.stApp [data-testid="stExpander"] summary,.stApp [data-testid="stExpander"] summary *{{color:{p['text']}!important;background:transparent!important;}}
.stApp [data-testid="stMarkdownContainer"] li{{color:{p['text_muted']};}}
.stApp [data-testid="stMarkdownContainer"] strong{{color:{p['text']};}}
.stApp [data-testid="stMarkdownContainer"] code{{background:{p['card2']}!important;color:{p['text']}!important;}}
.stApp table{{color:{p['text']}!important;}}.stApp table th,.stApp table td{{border-color:{p['border']}!important;color:{p['text']}!important;}}
.stApp [data-testid="stCode"],.stApp [data-testid="stCode"] pre{{background:{p['card2']}!important;border-radius:12px;}}
.stApp [data-testid="stCode"] code,.stApp [data-testid="stCode"] code *{{color:{p['text']}!important;background:none!important;}}
.stApp [data-testid="stAlertContainer"]{{background:{p['card2']}!important;border:1px solid {p['border2']}!important;border-radius:12px!important;}}
.stApp [data-testid="stAlertContainer"] *{{color:{p['text']}!important;}}
.stApp [data-testid="stDataFrame"]{{border:1px solid {p['border']}!important;border-radius:12px!important;overflow:hidden;box-shadow:none!important;}}
{'' if dark else '.stApp [data-testid="stDataFrameResizable"]{filter:invert(1) hue-rotate(180deg) saturate(.8) brightness(1.1);}'}
.stApp .stPlotlyChart{{background:{p['card']};border:1px solid {p['border']};border-radius:14px;overflow:hidden;}}
.stApp .stPlotlyChart .barlayer{{animation:rise .8s var(--ease) both;}}
.stApp .stPlotlyChart .scatterlayer :is(.lines,.fills){{animation:sweep 1.4s var(--ease) both;}}
.stApp .stPlotlyChart .scatterlayer :is(.points,.text){{animation:appear .5s .9s both;}}
@keyframes appear{{from{{opacity:0;}}}}
@keyframes rise{{from{{clip-path:inset(100% 0 0 0);}}to{{clip-path:inset(0);}}}}
@keyframes sweep{{from{{clip-path:inset(-10px 100% -10px 0);}}to{{clip-path:inset(-10px);}}}}

[class*="st-key-card-"]{{background:{p['card']};border:1px solid {p['border']};border-radius:14px;padding:18px 20px;}}
.stApp [data-testid="stCheckbox"] label>div:first-of-type:not([data-testid]){{outline:1px solid {p['border2']};}}
{'' if dark else '.stApp [data-testid="stCheckbox"] label:not(:has(input:checked))>div:not(:has([data-testid="stMarkdownContainer"])){background:#B9C6DB!important;}'}
.stApp .stIFrame,.stApp iframe[data-testid="stIFrame"]{{border:1px solid {p['border']};border-radius:14px;}}
.layer-card{{background:{p['card']};box-shadow:none;}}
.layer-title,.layer-detail{{font-size:.95rem;}}

/* quieter sidebar */
.sidebar-logo{{display:flex;align-items:center;gap:12px;text-align:left;padding:0 0 1.3rem;}}
.sidebar-logo svg{{width:42px;flex:none;}}
.sidebar-product-name{{font-size:1.2rem;font-weight:680;letter-spacing:-.03em;background:none;-webkit-text-fill-color:{p['text']};}}
.sidebar-tagline{{font-size:.88rem;letter-spacing:0;text-transform:none;font-weight:450;color:{p['text_muted']};margin:0;}}
.section-label{{font-size:.92rem;letter-spacing:0;text-transform:none;font-weight:650;color:{p['text']}!important;margin:.3rem 0;}}
.conn-pill,.conn-pill.connected,.conn-pill.disconnected{{border:0;background:none;padding:3px 0;font-size:.92rem;font-weight:500;color:{p['text_muted']};}}
.conn-pill:hover{{transform:none;box-shadow:none;}}
.status-dot-red{{background:{p['text_subtle']};}}
.protocol-tag,.event-tag{{background:{p['card2']};color:{p['text']};border:0;font-family:{FONT};}}
.formula-block{{border:0;border-radius:12px;background:{p['card2']};color:{p['text']};}}
.layer-card,.layer-card:hover,.metric-card:hover,.formula-block:hover{{transform:none;}}
.footer-text{{color:{p['text_muted']};font-size:.88rem;letter-spacing:0;padding:.4rem 0 0;text-align:left;}}
@media(max-width:820px){{.page-head{{grid-template-columns:minmax(0,1fr);padding:22px 10px 10px;gap:16px;}}.page-head>div:first-child{{padding:0 10px;}}.page-head .sc{{height:120px;}}}}
@media(prefers-reduced-motion:reduce){{.stApp *,.stApp *::before,.stApp *::after{{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;}}}}
</style>"""


    st.markdown(css, unsafe_allow_html=True)


def landing_css() -> None:
    """The landing page fills the window: no side padding, no sidebar."""
    st.html("""<style>[data-testid="stMainBlockContainer"]{padding:0!important;max-width:none!important}
[data-testid="stHeader"],[data-testid="stSidebar"]{display:none!important}[data-testid="stMainBlockContainer"]>div{gap:0}</style>""")
