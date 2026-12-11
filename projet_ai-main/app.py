import base64
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ============================================================
# AGRISMART AI — Dashboard de supervision et d'aide à l'irrigation
# ============================================================

# 1. TOUJOURS en tout premier dans un script Streamlit
st.set_page_config(
    page_title="AgriSmart AI | Dashboard",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "dataset"
ASSETS_DIR = ROOT / "assets"

PALETTE = ["#1f9d6b", "#38a3d8", "#f2a93b", "#7c9a8a", "#e5696a"]

# Pages
P_HOME = "Vue générale"
P_SENS = "Capteurs & historique"
P_AI = "Intelligence artificielle"
P_METEO = "Météo & environnement"
P_WATER = "Gestion de l'eau"

NAV = {
    "Tableau de bord": [(P_HOME, ":material/dashboard:")],
    "Données": [
        (P_SENS, ":material/sensors:"),
        (P_METEO, ":material/partly_cloudy_day:"),
        (P_WATER, ":material/water_drop:"),
    ],
    "Intelligence artificielle": [(P_AI, ":material/psychology:")],
}

# --------------------------- ICÔNES (SVG inline, style trait) ---------------------------
_ICONS = {
    "leaf": '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
    "cloud": '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>',
    "rain": '<path d="M4 14.9A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.2"/><path d="M16 14v6M8 14v6M12 16v6"/>',
    "snow": '<path d="M2 12h20M12 2v20M20 16l-4-4 4-4M4 8l4 4-4 4M16 4l-4 4-4-4M8 20l4-4 4 4"/>',
    "thermo": '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>',
    "droplet": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "wind": '<path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2M9.6 4.6A2 2 0 1 1 11 8H2M12.6 19.4A2 2 0 1 0 14 16H2"/>',
    "umbrella": '<path d="M22 12a10.06 10.06 0 0 0-20 0Z"/><path d="M12 12v8a2 2 0 0 0 4 0M12 2v1"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "stop": '<path d="M7.86 2h8.28L22 7.86v8.28L16.14 22H7.86L2 16.14V7.86z"/><path d="m15 9-6 6M9 9l6 6"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4M12 17h.01"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
}


def icon(name: str, size: int = 20, color: str = "currentColor") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'{_ICONS[name]}</svg>'
    )


def html(s: str):
    """Rend du HTML en une seule ligne (évite les blocs de code Markdown)."""
    st.markdown(" ".join(line.strip() for line in s.strip().splitlines()), unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


# --------------------------- MÉTÉO & FOND DYNAMIQUE ---------------------------
COND = {
    "Neigeux": ("neige.jpg", "linear-gradient(135deg, #cbd5e1, #e2e8f0)", "snow"),
    "Pluvieux": ("pluie.jpg", "linear-gradient(135deg, #334155, #64748b)", "rain"),
    "Nuageux": ("nuageux.jpg", "linear-gradient(135deg, #94a3b8, #cbd5e1)", "cloud"),
    "Ensoleillé": ("soleil.jpg", "linear-gradient(135deg, #fef08a, #bae6fd)", "sun"),
}


EMOJI_METEO = {"Ensoleillé": "☀️", "Nuageux": "☁️", "Pluvieux": "🌧️", "Neigeux": "❄️"}


IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def trouver_image(stem: str, extensions=IMG_EXTS) -> Path:
    """Retourne assets/<stem>.<ext> s'il existe (jpg, jpeg, png, webp), sinon le chemin .jpg par défaut."""
    for ext in extensions:
        p = ASSETS_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return ASSETS_DIR / f"{stem}.jpg"


ALIAS_METEO = {
    "Ensoleillé": ("soleil", "sunny", "sun", "clear", "ensoleil"),
    "Nuageux": ("nuage", "cloud"),
    "Pluvieux": ("pluie", "pluv", "rain"),
    "Neigeux": ("neige", "snow"),
}


def image_condition(label: str) -> Path:
    """Cherche dans assets/ une image dont le nom contient un mot-clé de la condition (soleil, sunny, pluie, rain…)."""
    if ASSETS_DIR.is_dir():
        files = sorted(p for p in ASSETS_DIR.iterdir() if p.suffix.lower() in IMG_EXTS)
        for kw in ALIAS_METEO[label]:
            for p in files:
                if kw in p.stem.lower():
                    return p
    return trouver_image(Path(COND[label][0]).stem)


@st.cache_data
def charger_image_base64(chemin_image: str) -> str:
    data = Path(chemin_image).read_bytes()
    return base64.b64encode(data).decode()


def detecter_meteo(temp: float, hum: float, pres: float):
    """Détermine l'état météo à partir de temp (°C), hum (%) et pres (hPa).
    La pression est comparée à la pression habituelle de la station (médiane du dataset),
    car les capteurs mesurent ~965 hPa et non 1013 hPa (niveau de la mer)."""
    ref = PRES_REF
    if temp <= 2.0 and (hum >= 60.0 or pres < ref - 1.0):
        label = "Neigeux"
    elif pres < ref - 5.0 and hum >= 68.0:
        label = "Pluvieux"
    elif hum >= 68.0 or pres < ref - 2.0:
        label = "Nuageux"
    else:
        label = "Ensoleillé"
    return label, image_condition(label), COND[label][1]


def appliquer_fond_meteo(chemin_image: Path, fallback_gradient: str):
    """Applique l'image météo en arrière-plan tout en gardant les cartes lisibles."""
    if chemin_image.exists():
        img_b64 = charger_image_base64(str(chemin_image))
        ext = chemin_image.suffix.lstrip(".").lower()
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        img = f'url("data:image/{mime};base64,{img_b64}")'
    else:
        img = fallback_gradient
    st.markdown(
        f"""
        <style>
        :root {{ --meteo-img: {img}; }}
        .stApp {{
            background-image: linear-gradient(rgba(16,43,37,0.25), rgba(16,43,37,0.25)), var(--meteo-img) !important;
            background-size: cover !important;
            background-position: center !important;
            background-attachment: fixed !important;
            transition: background-image 0.5s ease-in-out;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------- STYLE GLOBAL ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root{--g900:#0f2d26;--g800:#143d33;--g700:#17634b;--g500:#1f9d6b;--sky:#38a3d8;--ink:#173b30;--muted:#6b7c74;--line:#e4ece7;}
html, body, .stApp, .stMarkdown, button, input, textarea { font-family: 'DM Sans', sans-serif; }
@keyframes fadeUp { from {opacity:0; transform:translateY(8px);} to {opacity:1; transform:none;} }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

/* Structure */
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container {
  background: rgba(247,250,248,0.74); backdrop-filter: blur(6px);
  border-radius: 20px; margin-top: 1rem; margin-bottom: 1.5rem;
  padding: 1.6rem 2rem 2.2rem 2rem !important; max-width: 1450px;
  box-shadow: 0 10px 36px rgba(16,43,37,.14);
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--g900) 0%, var(--g800) 100%); border-right: 0;
  transition: transform .35s cubic-bezier(.4,0,.2,1), margin-left .35s cubic-bezier(.4,0,.2,1), width .35s cubic-bezier(.4,0,.2,1), min-width .35s cubic-bezier(.4,0,.2,1);
}
[data-testid="stSidebar"] * { color: #edf7f1 !important; }
[data-testid="stSidebar"] input { color: #102b25 !important; }
[data-testid="stSidebar"] hr { display: none; }
[data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] {
  background: var(--g800); border-radius: 10px; margin: 8px; box-shadow: 0 4px 12px rgba(16,43,37,.25);
}
[data-testid="stExpandSidebarButton"] *, [data-testid="collapsedControl"] * { color: #edf7f1 !important; }
.brand { display:flex; align-items:center; gap:12px; padding: 4px 2px 10px 2px; }
.brand-logo { width:40px; height:40px; border-radius:11px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg, var(--g500), var(--sky)); flex:none; }
.brand-name { font-weight:800; font-size:18px; line-height:1.1; }
.brand-sub { font-size:10.5px; letter-spacing:1.4px; opacity:.65; font-weight:600; }
.nav-cat { font-size:10.5px; letter-spacing:1.4px; font-weight:700; opacity:.55; margin: 12px 0 2px 4px; text-transform:uppercase; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  justify-content: flex-start; text-align:left; border:0; border-radius:10px; padding:.45rem .8rem; font-weight:600;
  transition: background .2s ease, transform .2s ease, box-shadow .2s ease;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] { background: transparent; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover { background: rgba(255,255,255,.09); transform: translateX(3px); }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, var(--g500), #17805a); box-shadow: 0 4px 14px rgba(31,157,107,.35);
}
[data-testid="stSidebar"] [data-testid="stExpander"] { border:1px solid rgba(255,255,255,.12); border-radius:10px; background: rgba(255,255,255,.04); }
[data-testid="stSidebarNav"] { padding-top: .4rem; }
[data-testid="stSidebarNavLink"] { border-radius: 10px; margin: 2px 0; padding: .45rem .7rem; font-weight: 600; transition: background .2s ease, transform .2s ease; }
[data-testid="stSidebarNavLink"]:hover { background: rgba(255,255,255,.09); transform: translateX(3px); }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: linear-gradient(90deg, var(--g500), #17805a); box-shadow: 0 4px 14px rgba(31,157,107,.35); }
[data-testid="stNavSectionHeader"] { font-size: 10.5px !important; letter-spacing: 1.4px; font-weight: 700; text-transform: uppercase; opacity: .6; margin-top: .6rem; }
[data-testid="stSidebarHeader"] img, [data-testid="stLogo"] { max-height: 56px; border-radius: 8px; }
[data-testid="stSidebar"] button { justify-content: flex-start !important; }
[data-testid="stSidebar"] button > div, [data-testid="stSidebar"] button [data-testid="stMarkdownContainer"] {
  justify-content: flex-start !important; text-align: left !important; width: 100%; }
[data-testid="stSidebar"] button p { text-align: left !important; font-size: 14.5px; }
[data-testid="stSidebar"] [data-testid="stElementContainer"] { margin: 0; }
.nav-sep { height:1px; background: rgba(255,255,255,.12); margin: 14px 0 4px 0; }
.side-foot { font-size:11.5px; opacity:.6; margin-top:14px; line-height:1.5; }

/* --- Menu : structure nette (libellés, boutons compacts et réguliers) --- */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .2rem !important; }
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.nav-cat) { margin: 0 !important; padding: 0 !important; }
[data-testid="stSidebar"] .nav-cat { display:block; margin:0 !important; padding: 16px 6px 6px 6px !important; line-height:1.2;
  position:relative; z-index:2; pointer-events:none; font-size:10.5px; letter-spacing:1.4px; font-weight:700; opacity:.6; text-transform:uppercase; }
[data-testid="stSidebar"] .nav-sep { margin: 12px 0 0 0 !important; }
[class*="st-key-nav_"] { margin:0 !important; width:100% !important; }
[class*="st-key-nav_"] button { min-height: 38px !important; height: 38px !important; padding: 0 .8rem !important; gap:.6rem; }
[class*="st-key-nav_"] button p { margin:0 !important; line-height:1.2 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding: .45rem .7rem; }

/* Barre du haut (logo ENS) */
.topbar { display:flex; align-items:center; gap:16px; background: rgba(255,255,255,0.96); border:1px solid var(--line);
  border-radius:16px; padding:10px 18px; margin-bottom:14px; box-shadow:0 3px 12px rgba(20,50,40,.06); animation: fadeUp .5s ease both; }
.topbar img { height:52px; width:auto; object-fit:contain; }
.topbar .tb-name { font-weight:800; font-size:18px; color:var(--ink); line-height:1.15; }
.topbar .tb-sub { font-size:12px; color:var(--muted); font-weight:600; letter-spacing:.4px; }
.topbar .tb-ph { height:52px; min-width:52px; padding:0 10px; border:1.5px dashed #b9c9c0; border-radius:10px; display:flex; align-items:center;
  justify-content:center; color:#8a9890; font-size:11px; font-weight:700; text-align:center; }

/* En-tête */
.hero {
  background: linear-gradient(115deg, rgba(16,43,37,0.93), rgba(23,99,75,0.90));
  color: white; padding: 22px 28px; border-radius: 18px; margin-bottom: 20px;
  box-shadow: 0 8px 24px rgba(16,43,37,.15); animation: fadeUp .5s ease both;
  display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;
}
.hero small { color:#bce8d2; letter-spacing:1.5px; font-weight:700; }
.hero h1 { margin:6px 0 4px 0; font-size:28px; color:white; display:flex; align-items:center; gap:10px; padding:0; }
.hero p { color:#d6e9df; margin:0; font-size:14px; }
.weather-badge { background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.3); border-radius: 14px;
  padding: 12px 18px; text-align: right; min-width: 190px; }
.weather-badge strong { font-size: 20px; display: block; color: #ffffff; }
.weather-badge span { font-size: 13px; color: #d6e9df; }
.section-title { color:var(--ink); font-weight:800; font-size:20px; margin: 18px 0 10px 0; }

/* Cartes */
.kpi, .panel, .wx-mini, .dec-card, .profile {
  animation: fadeUp .5s ease both;
  transition: transform .22s ease, box-shadow .22s ease;
}
.kpi:hover, .wx-mini:hover, .dec-card:hover, .profile:hover { transform: translateY(-3px); box-shadow: 0 10px 24px rgba(20,50,40,.13); }
.kpi { position:relative; background: rgba(255,255,255,0.96); border:1px solid var(--line); border-radius:16px;
  padding:16px 18px; min-height:118px; box-shadow:0 3px 12px rgba(20,50,40,.06); }
.kpi-label { color:var(--muted); font-size:13px; font-weight:600; padding-right:40px; }
.kpi-value { color:var(--ink); font-size:27px; font-weight:800; margin-top:7px; }
.kpi-note { color:#8a9890; font-size:12px; margin-top:3px; }
.kpi-ic { position:absolute; top:14px; right:14px; width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center; }
.tone-green { background:#e3f5ec; color:#17805a; } .tone-blue { background:#e3f2fb; color:#2a7fb0; }
.tone-amber { background:#fff1dc; color:#b36b00; } .tone-teal { background:#dff3f1; color:#18796f; }
.panel { background: rgba(255,255,255,0.96); border:1px solid var(--line); border-radius:16px; padding:18px 20px; margin-bottom:14px; }
.status-good { background:#e8f7ef; color:#167044; padding:12px 15px; border-radius:12px; font-weight:700; margin-top:12px; }
.status-warn { background:#fff4df; color:#9a5a00; padding:12px 15px; border-radius:12px; font-weight:700; margin-top:12px; }
.status-danger { background:#fdecec; color:#a52d2d; padding:12px 15px; border-radius:12px; font-weight:700; margin-top:12px; }
div[data-testid="stMetric"] { background:rgba(255,255,255,0.96); border:1px solid var(--line); padding:12px 15px; border-radius:14px; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
  background: rgba(255,255,255,0.96); border:1px solid var(--line); border-radius:16px; padding:8px; box-shadow:0 3px 12px rgba(20,50,40,.05);
  transition: box-shadow .22s ease;
}
[data-testid="stPlotlyChart"]:hover { box-shadow: 0 8px 22px rgba(20,50,40,.11); }

/* Décision / confiance / consommation */
.dec-card { border-radius:16px; padding:18px 20px; min-height:118px; display:flex; gap:16px; align-items:center; border:1px solid; }
.dec-card .ic, .profile .ic { width:54px; height:54px; border-radius:14px; display:flex; align-items:center; justify-content:center; flex:none; }
.dec-label { font-size:13px; font-weight:600; opacity:.85; }
.dec-value { font-size:30px; font-weight:800; line-height:1.1; }
.dec-note { font-size:12px; opacity:.8; margin-top:4px; }
.dec-off { background:#fdecec; border-color:#f4c7c7; color:#a52d2d; } .dec-off .ic { background:#f9d3d3; }
.dec-on { background:#e6f6ed; border-color:#bfe5cf; color:#16784a; } .dec-on .ic { background:#c9ecd8; }
.dec-warn { background:#fff1dc; border-color:#f6d49b; color:#9a5a00; } .dec-warn .ic { background:#fbddb0; }
.water-card { background: linear-gradient(135deg,#e3f2fb,#cfe8f7); border-color:#b9dcf1; color:#1b5f8a; }
.water-card .ic { background:#b9dcf1; }
.conf-bar { height:8px; border-radius:8px; background:#e8efeb; margin-top:10px; overflow:hidden; }
.conf-bar > div { height:100%; border-radius:8px; transition: width .6s ease; }
.conf-high { color:#16784a; } .conf-mid { color:#b36b00; } .conf-low { color:#b93b3b; } .conf-na { color:#8a9890; }

/* Profil environnemental */
.profile { display:flex; align-items:center; gap:18px; border-radius:16px; padding:18px 22px; border:1px solid; }
.pf-arid { background:#fff1dc; border-color:#f6d49b; color:#9a5a00; } .pf-arid .ic { background:#fbddb0; }
.pf-humid { background:#e3f2fb; border-color:#b9dcf1; color:#1b5f8a; } .pf-humid .ic { background:#c6e3f5; }
.pf-mod { background:#e6f6ed; border-color:#bfe5cf; color:#16784a; } .pf-mod .ic { background:#c9ecd8; }

/* Météo */
.wx-banner { border-radius:18px; padding:26px 28px; color:#fff; display:flex; justify-content:space-between; align-items:center; gap:16px;
  background: linear-gradient(rgba(10,30,26,.42), rgba(10,30,26,.58)), var(--meteo-img, linear-gradient(135deg,#17634b,#38a3d8));
  background-size: cover; background-position:center; box-shadow:0 8px 24px rgba(16,43,37,.18); margin-bottom:14px; animation: fadeUp .5s ease both; }
.wx-temp { font-size:56px; font-weight:800; line-height:1; color:#fff; }
.wx-cond { font-size:20px; font-weight:600; display:flex; align-items:center; gap:8px; margin-top:8px; color:#fff; }
.wx-ill { opacity:.9; }
.wx-banner.wx-c-sun { background: linear-gradient(rgba(230,140,10,.50), rgba(160,90,0,.50)), var(--meteo-img, linear-gradient(135deg,#f6c453,#f59e0b)); background-size:cover; background-position:center; }
.wx-banner.wx-c-cloud { background: linear-gradient(rgba(71,85,105,.55), rgba(30,41,59,.60)), var(--meteo-img, linear-gradient(135deg,#94a3b8,#64748b)); background-size:cover; background-position:center; }
.wx-banner.wx-c-rain { background: linear-gradient(rgba(30,90,150,.55), rgba(15,40,80,.62)), var(--meteo-img, linear-gradient(135deg,#334155,#3b82c4)); background-size:cover; background-position:center; }
.wx-banner.wx-c-snow { background: linear-gradient(rgba(120,160,200,.45), rgba(60,90,130,.55)), var(--meteo-img, linear-gradient(135deg,#cbd5e1,#e2e8f0)); background-size:cover; background-position:center; }
.wx-mini.t-amber { background:#fff4e0; border-color:#f6d49b; } .wx-mini.t-amber .kpi-value { color:#9a5a00; }
.wx-mini.t-blue { background:#e6f3fc; border-color:#b9dcf1; } .wx-mini.t-blue .kpi-value { color:#1b5f8a; }
.wx-mini.t-green { background:#e6f6ed; border-color:#bfe5cf; } .wx-mini.t-green .kpi-value { color:#16784a; }
.wx-mini.t-teal { background:#e0f4f2; border-color:#b5e2dd; } .wx-mini.t-teal .kpi-value { color:#18796f; }
.wx-mini.t-grey { background:#f0f3f2; border-color:#dde4e1; } .wx-mini.t-grey .kpi-value { color:#6b7c74; font-size:17px; }
.wx-src { display:inline-block; margin-top:12px; font-size:12px; font-weight:600; padding:4px 11px; border-radius:20px; color:#fff; }
.wx-ds { background: rgba(70,90,100,.85); } .wx-demo { background: rgba(224,150,30,.92); }
.wx-mini { background: rgba(255,255,255,0.96); border:1px solid var(--line); border-radius:16px; padding:14px 16px; min-height:104px; box-shadow:0 3px 12px rgba(20,50,40,.06); }
.wx-mini .kpi-ic { position:static; margin-bottom:8px; }
.wx-mini .kpi-value { font-size:22px; margin-top:2px; }
.wx-mini .kpi-label { padding-right:0; }

/* Responsive */
@media (max-width: 768px) {
  .block-container { padding: 1rem 1rem 1.5rem 1rem !important; border-radius: 14px; }
  .hero { padding: 16px 18px; } .hero h1 { font-size: 22px; }
  .kpi { min-height: 0; } .kpi-value { font-size: 22px; }
  .wx-banner { flex-direction: column; align-items: flex-start; padding: 20px; } .wx-temp { font-size: 44px; }
  .dec-value { font-size: 25px; } .section-title { font-size: 18px; }
}
</style>
""", unsafe_allow_html=True)


# --------------------------- DATA & MODELS ---------------------------
@st.cache_data
def load_data():
    candidates = [
        ROOT / "dataset_cleaned.csv",
        ROOT / "feature_engineered.csv",
        DATA_DIR / "dataset_cleaned.csv",
        DATA_DIR / "feature_engineered.csv",
        DATA_DIR / "export_2023-12-31-23-00_to_2026-11-14-22-59.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            if "datetime" in df.columns:
                df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
            return df, path.name
    return pd.DataFrame(), None


@st.cache_resource
def load_models():
    candidates = {
        "classification": [
            ROOT / "classification_results(watringstatut)" / "best_classification_model.joblib",
        ],
        "regression": [
            ROOT / "regression_results(Water Consumption)" / "best_regression_model.joblib",
            ROOT / "regression_results" / "best_regression_model.joblib",
        ],
        "clustering": [ROOT / "clustering_model.joblib"],
    }
    loaded = {}
    for key, paths in candidates.items():
        loaded[key] = None
        for path in paths:
            if not path.is_file():
                continue
            with path.open("rb") as model_file:
                is_lfs_pointer = model_file.read(100).startswith(
                    b"version https://git-lfs.github.com/spec/v1"
                )
            if is_lfs_pointer:
                st.warning(
                    f"Le modèle {key} ({path.name}) n'est pas téléchargé : "
                    "le fichier local est un pointeur Git LFS. Récupérez les fichiers "
                    "avec `git lfs pull`, puis relancez l'application."
                )
                continue
            try:
                loaded[key] = joblib.load(path)
                break
            except Exception as exc:
                st.warning(f"Impossible de charger le modèle {key} ({path.name}) : {exc}")
    return loaded


df, data_filename = load_data()
_p = pd.to_numeric(df["pres"], errors="coerce").dropna() if "pres" in df.columns else pd.Series(dtype=float)
PRES_REF = float(_p.median()) if len(_p) else 1013.0
models = load_models()


# --------------------------- COMPOSANTS UI ---------------------------
def metric_card(label, value, note="", icon_name=None, tone="green"):
    ic = f'<div class="kpi-ic tone-{tone}">{icon(icon_name, 18)}</div>' if icon_name else ""
    html(
        f'<div class="kpi">{ic}<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>'
    )


def decision_card(state: str, note: str):
    cfg = {
        "ON": ("dec-on", "check", "ON", "Irrigation recommandée"),
        "ARRET": ("dec-off", "stop", "ARRÊT", "Irrigation non recommandée"),
        "ATTENTION": ("dec-warn", "alert", "ATTENTION", "Décision non fiable"),
    }
    cls, ico, value, label = cfg[state]
    html(
        f'<div class="dec-card {cls}"><div class="ic">{icon(ico, 28)}</div><div>'
        f'<div class="dec-label">Décision d’irrigation • {label}</div><div class="dec-value">{value}</div>'
        f'<div class="dec-note">{note}</div></div></div>'
    )


def confidence_card(conf):
    if pd.isna(conf):
        cls, txt, width = "conf-na", "Non disponible", 0
        level = "Probabilité indisponible pour ce modèle"
        color = "#9aa8a1"
    else:
        width = max(0, min(100, conf))
        txt = f"{conf:.1f} %"
        if conf >= 80:
            cls, color, level = "conf-high", "#1f9d6b", "Confiance élevée"
        elif conf >= 60:
            cls, color, level = "conf-mid", "#e0a030", "Confiance moyenne"
        else:
            cls, color, level = "conf-low", "#d95c5c", "Confiance faible"
    html(
        f'<div class="kpi" style="min-height:118px"><div class="kpi-ic tone-teal">{icon("shield", 18)}</div>'
        f'<div class="kpi-label">Confiance du modèle</div><div class="kpi-value {cls}">{txt}</div>'
        f'<div class="conf-bar"><div style="width:{width}%;background:{color}"></div></div>'
        f'<div class="kpi-note">{level}</div></div>'
    )


def water_card(value_text: str, note: str):
    html(
        f'<div class="dec-card water-card"><div class="ic">{icon("droplet", 28)}</div><div>'
        f'<div class="dec-label">Consommation estimée</div><div class="dec-value">{value_text}</div>'
        f'<div class="dec-note">{note}</div></div></div>'
    )


def numeric_series(column):
    if column not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[column], errors="coerce").dropna()


def downsample(d, n):
    return d.iloc[:: max(1, len(d) // n)] if len(d) > n else d


def style_fig(fig, height=380):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=55, b=10),
        font=dict(family="DM Sans, sans-serif", color="#27443a"), title_font_size=15,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE, legend_title_text="",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e8efeb")
    return fig


def chart_temp_hum(height=380):
    if "datetime" in df.columns and {"temp", "hum"} <= set(df.columns):
        th = downsample(df[["datetime", "temp", "hum"]].dropna(subset=["datetime"]).sort_values("datetime"), 3000)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=th["datetime"], y=th["temp"], name="Température (°C)",
                                 line=dict(color="#e8833a", width=2)), secondary_y=False)
        fig.add_trace(go.Scatter(x=th["datetime"], y=th["hum"], name="Humidité (%)",
                                 line=dict(color="#38a3d8", width=2)), secondary_y=True)
        fig.update_yaxes(title_text="°C", secondary_y=False)
        fig.update_yaxes(title_text="%", secondary_y=True, showgrid=False)
        fig.update_layout(title="Variations de température et d’humidité", hovermode="x unified")
        st.plotly_chart(style_fig(fig, height), use_container_width=True)
    else:
        st.info("Colonnes datetime, temp et hum nécessaires pour ce graphique.")


def render_meteo(m: dict):
    """Section « Météo et conditions environnementales » (données du dataset uniquement)."""
    ico = COND[m["label"]][2]
    cond_cls = {"Ensoleillé": "wx-c-sun", "Nuageux": "wx-c-cloud", "Pluvieux": "wx-c-rain", "Neigeux": "wx-c-snow"}[m["label"]]
    src_cls = {"dataset": "wx-ds", "demo": "wx-demo"}[m["kind"]]
    html(
        f'<div class="wx-banner {cond_cls}"><div><div class="wx-temp">{m["temp"]:.1f} °C</div>'
        f'<div class="wx-cond">{icon(ico, 22)} {m["label"]}</div>'
        f'<span class="wx-src {src_cls}">{m["source"]}</span></div>'
        f'<div class="wx-ill">{icon(ico, 96)}</div></div>'
    )

    hum, soil = m["hum"], m["soil"]
    # Couleur selon le niveau réel de chaque mesure
    hum_t = "amber" if hum < 40 else ("blue" if hum >= 70 else "teal")
    hum_n = "Air sec" if hum < 40 else ("Air humide" if hum >= 70 else "Humidité modérée")
    if soil is None:
        soil_t, soil_v, soil_n = "grey", "Non disponible", "moistureLevel absent du dataset"
    else:
        soil_t = "amber" if soil < 30 else ("blue" if soil > 60 else "green")
        soil_v = f"{soil:.0f} %"
        soil_n = "Sol sec" if soil < 30 else ("Sol humide" if soil > 60 else "Sol équilibré")
    items = [
        ("droplet", "Humidité de l’air", f"{hum:.0f} %", hum_t, hum_n),
        ("leaf", "Humidité du sol", soil_v, soil_t, soil_n),
        ("gauge", "Pression", f"{m['pres']:.0f} hPa", "green", "Dernière mesure"),
        ("wind", "Vent et pluie", "Non disponible", "grey", "Absents du dataset"),
    ]
    for col, (ic, lab, val, tone, note) in zip(st.columns(4), items):
        with col:
            html(
                f'<div class="wx-mini t-{tone}"><div class="kpi-ic tone-{tone if tone != "grey" else "teal"}">{icon(ic, 18)}</div>'
                f'<div class="kpi-label">{lab}</div><div class="kpi-value">{val}</div>'
                f'<div class="kpi-note">{note}</div></div>'
            )


# Valeurs météo par défaut issues de la dernière mesure du dataset
default_temp = float(numeric_series("temp").iloc[-1]) if len(numeric_series("temp")) else 24.0
default_hum = float(numeric_series("hum").iloc[-1]) if len(numeric_series("hum")) else 45.0
default_pres = float(numeric_series("pres").iloc[-1]) if len(numeric_series("pres")) else 1015.0

# Initialisation des variables partagées avec le simulateur IA
st.session_state.setdefault("sim_temp", 29.5)
st.session_state.setdefault("sim_hum", 38.0)
# La pression du simulateur doit rester dans la plage utilisee pour les tests.
if "sim_pres" not in st.session_state or not 955.0 <= float(st.session_state["sim_pres"]) <= 970.0:
    st.session_state["sim_pres"] = 965.0


# --------------------------- PAGE 1 ---------------------------
def page_home():
    section("Vue d’ensemble")
    total = len(df)
    avg_temp = numeric_series("temp").mean()
    avg_hum = numeric_series("hum").mean()
    avg_moist = numeric_series("moistureLevel").mean()
    total_water = numeric_series("totalLitres").sum()
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("Mesures enregistrées", f"{total:,}".replace(",", " "), "Nombre de lignes du dataset", "activity", "green")
    with c2:
        metric_card("Température moyenne", f"{avg_temp:.1f} °C" if pd.notna(avg_temp) else "N/D", "Capteur temp", "thermo", "amber")
    with c3:
        metric_card("Humidité de l’air", f"{avg_hum:.1f} %" if pd.notna(avg_hum) else "N/D", "Moyenne historique", "cloud", "blue")
    with c4:
        metric_card("Humidité du sol", f"{avg_moist:.1f} %" if pd.notna(avg_moist) else "N/D", "Moyenne historique", "leaf", "teal")
    with c5:
        metric_card("Volume cumulé", f"{total_water:,.1f} L".replace(",", " ") if pd.notna(total_water) else "N/D", "Somme de totalLitres", "droplet", "blue")

    section("Météo et conditions environnementales")
    render_meteo(meteo)

    left, right = st.columns([1.35, 1])
    with left:
        section("Évolution des mesures")
        if "datetime" in df.columns and df["datetime"].notna().any():
            cols = [c for c in ["temp", "hum", "moistureLevel"] if c in df.columns]
            if cols:
                plot_df = df[["datetime"] + cols].dropna(subset=["datetime"]).sort_values("datetime")
                plot_df = downsample(plot_df, 2500)
                long_df = plot_df.melt("datetime", var_name="Indicateur", value_name="Valeur")
                fig = px.line(long_df, x="datetime", y="Valeur", color="Indicateur", title="Historique des capteurs")
                fig.update_layout(hovermode="x unified")
                st.plotly_chart(style_fig(fig, 370), use_container_width=True)
            else:
                st.info("Colonnes de capteurs non disponibles.")
        else:
            st.info("La colonne datetime ne contient pas de dates exploitables.")
    with right:
        section("État de l’irrigation")
        if "WateringStatus" in df.columns:
            status = df["WateringStatus"].value_counts(dropna=False).rename_axis("État").reset_index(name="Mesures")
            fig = px.pie(status, names="État", values="Mesures", hole=0.62,
                         title="Répartition de WateringStatus", color_discrete_sequence=PALETTE)
            st.plotly_chart(style_fig(fig, 370), use_container_width=True)
        else:
            st.info("WateringStatus absent du dataset.")

    section("Dernières mesures")
    st.dataframe(df.tail(8), use_container_width=True, hide_index=True)


# --------------------------- PAGE 2 ---------------------------


def page_sens():
    section("Surveillance des capteurs IoT")
    available = [c for c in ["temp", "hum", "moistureLevel", "pres", "waterFlow", "totalLitres"] if c in df.columns]
    selected = st.multiselect("Indicateurs à afficher", available, default=available[:3])
    if selected and "datetime" in df.columns:
        plot_df = df[["datetime"] + selected].dropna(subset=["datetime"]).sort_values("datetime")
        plot_df = downsample(plot_df, 4000)
        fig = px.line(plot_df, x="datetime", y=selected, title="Évolution temporelle des capteurs")
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style_fig(fig, 440), use_container_width=True)
    elif not selected:
        st.info("Sélectionne au moins un indicateur.")
    else:
        st.warning("Aucune date exploitable pour afficher l’historique.")

    chart_temp_hum()

    section("Statistiques descriptives")
    if available:
        stats = df[available].apply(pd.to_numeric, errors="coerce").describe().T
        st.dataframe(stats.round(2), use_container_width=True)
    if "datetime" in df.columns:
        st.caption(f"Période couverte : {df['datetime'].min()} — {df['datetime'].max()}")


# --------------------------- PAGE 3 ---------------------------


def page_ai():
    section("Simulateur de prédictions IA")
    st.write("Modifie les capteurs : l'arrière-plan météo et les prédictions IA s'adaptent instantanément.")
    a, b, c, d = st.columns(4)
    with a:
        temp = st.slider("Température (°C)", -10.0, 50.0, step=0.5, key="sim_temp")
    with b:
        hum = st.slider("Humidité de l’air (%)", 5.0, 100.0, step=1.0, key="sim_hum")
    with c:
        moisture = st.slider("Humidité du sol (%)", 0.0, 100.0, 24.0, 1.0)
    with d:
        pres = st.slider("Pression (hPa)", 955.0, 970.0, value=965.0, step=0.5, key="sim_pres")

    hour = st.slider("Heure", 0, 23, 14)
    hsin = np.sin(2 * np.pi * hour / 24)
    hcos = np.cos(2 * np.pi * hour / 24)

    # Exactement les 7 variables du nouveau modele (sans mois ni jour).
    feature_columns = [
        "temp", "hum", "moistureLevel", "pres",
        "hour", "hour_sin", "hour_cos"
    ]
    input_clf = pd.DataFrame([{
        "temp": temp,
        "hum": hum,
        "moistureLevel": moisture,
        "pres": pres,
        "hour": hour,
        "hour_sin": hsin,
        "hour_cos": hcos,
    }], columns=feature_columns)

    clf = models["classification"]
    demo_clf = clf is None
    pred, confidence = 0, np.nan

    if clf is None:
        st.error(
            "Nouveau modèle de classification introuvable. "
            "Place best_classification_model.joblib dans models/classification/"
            "à côté du dossier contenant app.py, puis relance Streamlit."
        )
    else:
        try:
            # Vérifier que le fichier chargé a bien été entraîné avec les 7 variables.
            trained_features = list(getattr(clf, "feature_names_in_", []))
            if trained_features and trained_features != feature_columns:
                raise ValueError(
                    "Le modèle chargé n'utilise pas les 7 variables attendues. "
                    f"Variables du modèle : {trained_features}"
                )

            pred = int(clf.predict(input_clf)[0])
            if hasattr(clf, "predict_proba"):
                confidence = float(np.max(clf.predict_proba(input_clf)[0]) * 100)
            demo_clf = False
        except Exception as exc:
            st.error(f"Erreur avec le nouveau modèle : {exc}")
            demo_clf = True

    if demo_clf:
        # Pas de fausse prédiction : signaler explicitement l'indisponibilité du modèle.
        pred = 0
        confidence = np.nan

    reg = models["regression"]
    demo_reg = reg is None
    litres = 0.0 if pred == 0 else None
    if reg is not None and pred == 1:
        try:
            if not isinstance(reg, dict):
                raise ValueError("Format du modèle de régression non reconnu.")
            reg_model = reg.get("model")
            features = reg.get("features", [])
            if reg_model is None or not features:
                raise ValueError("Le modèle ne contient pas les données attendues.")
            vals = {**input_clf.iloc[0].to_dict(), "WateringStatus": pred, "waterFlow": 2.5}
            litres = max(0, float(reg_model.predict(pd.DataFrame([{k: vals.get(k, 0) for k in features}]))[0]))
            demo_reg = False
        except Exception as exc:
            st.warning(f"Impossible d'estimer la consommation avec le modèle de régression : {exc}")
            demo_reg = True
            litres = None

    # --- Cartes de résultats (couleurs pilotées par la décision réelle du modèle) ---
    k1, k2, k3 = st.columns(3)
    with k1:
        dec_note = "Classification • " + ("modèle indisponible" if demo_clf else "modèle chargé")
        decision_card("ATTENTION" if demo_clf else ("ON" if pred == 1 else "ARRET"), dec_note)
    with k2:
        confidence_card(confidence)
    with k3:
        litres_text = f"{litres:.1f} L" if litres is not None else "Non disponible"
        litres_note = (
            "Irrigation à l’arrêt"
            if pred == 0
            else "Modèle de régression indisponible"
            if demo_reg
            else "Estimation du modèle de régression"
        )
        water_card(litres_text, litres_note)

    if demo_clf:
        st.markdown('<div class="status-warn">Modèle de classification indisponible : aucune décision fiable n’est affichée.</div>', unsafe_allow_html=True)
    elif pred == 1:
        st.markdown('<div class="status-warn">Le modèle indique un besoin potentiel d’irrigation. Vérifier les conditions réelles avant toute action.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-good">Le modèle ne recommande pas d’activer l’irrigation dans ce scénario.</div>', unsafe_allow_html=True)

    section("Profil environnemental")
    clu = models["clustering"]
    if clu is not None:
        st.info("Un modèle de clustering est présent, mais son format doit être vérifié avant de l'utiliser dans cette page.")
    else:
        label = "Sec / aride" if moisture < 30 else ("Humide" if moisture > 60 else "Modéré")
        cls, ico, desc = {
            "Sec / aride": ("pf-arid", "sun", "Sol sec : humidité du sol inférieure à 30 %"),
            "Humide": ("pf-humid", "droplet", "Sol humide : humidité du sol supérieure à 60 %"),
            "Modéré": ("pf-mod", "leaf", "Sol équilibré : humidité du sol entre 30 % et 60 %"),
        }[label]
        html(
            f'<div class="profile {cls}"><div class="ic">{icon(ico, 30)}</div><div>'
            f'<div class="dec-label">Profil estimé (règle de démonstration)</div>'
            f'<div class="dec-value">{label}</div>'
            f'<div class="dec-note">{desc} • valeur actuelle : {moisture:.0f} %</div></div></div>'
        )
    st.caption("Important : si les modèles ne sont pas chargés, les résultats sont des simulations pédagogiques, pas des prédictions ML réelles.")


# --------------------------- PAGE MÉTÉO ---------------------------


def page_meteo():
    section("Météo et conditions environnementales")
    render_meteo(meteo)
    chart_temp_hum(400)
    sm = numeric_series("moistureLevel")
    if len(sm):
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Humidité du sol (dernière mesure)", f"{sm.iloc[-1]:.1f} %", "Capteur moistureLevel", "leaf", "teal")
        with c2:
            metric_card("Humidité du sol (moyenne)", f"{sm.mean():.1f} %", "Moyenne historique", "leaf", "green")
        with c3:
            metric_card("Humidité du sol (min / max)", f"{sm.min():.0f} – {sm.max():.0f} %", "Plage observée", "activity", "blue")


# --------------------------- PAGE 4 ---------------------------


def page_water():
    section("Analyse de la consommation d’eau")
    litres_s = numeric_series("totalLitres")
    flow_s = numeric_series("waterFlow")
    x1, x2, x3 = st.columns(3)
    with x1:
        metric_card("Volume total", f"{litres_s.sum():,.1f} L".replace(",", " ") if len(litres_s) else "N/D", "Somme des valeurs disponibles", "droplet", "blue")
    with x2:
        metric_card("Volume moyen", f"{litres_s.mean():.2f} L" if len(litres_s) else "N/D", "Par observation", "activity", "teal")
    with x3:
        metric_card("Débit moyen", f"{flow_s.mean():.2f}" if len(flow_s) else "N/D", "Unité selon le capteur", "gauge", "green")

    if "datetime" in df.columns and "totalLitres" in df.columns:
        water = df[["datetime", "totalLitres"]].copy()
        water["totalLitres"] = pd.to_numeric(water["totalLitres"], errors="coerce")
        water = water.dropna().sort_values("datetime")
        water = downsample(water, 3000)
        fig = px.area(water, x="datetime", y="totalLitres", title="Évolution de totalLitres")
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)

    st.warning("Vérifie si totalLitres représente un volume par mesure ou un compteur cumulatif avant d'interpréter sa somme comme une consommation totale.")

    g1, g2 = st.columns(2)
    with g1:
        if "WateringStatus" in df.columns:
            temp_df = df.copy()
            temp_df["totalLitres"] = pd.to_numeric(temp_df.get("totalLitres"), errors="coerce")
            summary = temp_df.groupby("WateringStatus", dropna=False)["totalLitres"].mean().reset_index()
            summary["WateringStatus"] = summary["WateringStatus"].astype(str)
            fig = px.bar(summary, x="WateringStatus", y="totalLitres", title="Volume moyen par état d’irrigation",
                         color="WateringStatus", color_discrete_sequence=PALETTE)
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, 360), use_container_width=True)
    with g2:
        if "datetime" in df.columns and "totalLitres" in df.columns:
            hh = df[["datetime", "totalLitres"]].copy()
            hh["totalLitres"] = pd.to_numeric(hh["totalLitres"], errors="coerce")
            hh = hh.dropna()
            hh["Heure"] = hh["datetime"].dt.hour
            by_hour = hh.groupby("Heure")["totalLitres"].mean().reset_index()
            fig = px.bar(by_hour, x="Heure", y="totalLitres", title="Utilisation moyenne par heure de la journée")
            fig.update_traces(marker_color="#38a3d8")
            st.plotly_chart(style_fig(fig, 360), use_container_width=True)

    if "datetime" in df.columns and "WateringStatus" in df.columns:
        section("Historique des décisions d’irrigation")
        dec = df[["datetime", "WateringStatus"]].dropna()
        dec = dec.assign(Jour=dec["datetime"].dt.floor("D"), WateringStatus=dec["WateringStatus"].astype(str))
        daily = dec.groupby(["Jour", "WateringStatus"]).size().reset_index(name="Mesures")
        fig = px.bar(daily, x="Jour", y="Mesures", color="WateringStatus", barmode="stack",
                     title="Décisions d’irrigation par jour", color_discrete_sequence=PALETTE)
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)




# --------------------------- SIDEBAR ---------------------------
def trouver_logo():
    for stem in ("ens-logo", "ens_logo", "logo_ens", "logo_ens_marrakech", "logo"):
        p = trouver_image(stem, IMG_EXTS)
        if p.exists():
            return p
    if ASSETS_DIR.is_dir():
        for p in sorted(ASSETS_DIR.iterdir()):
            if "logo" in p.stem.lower() and p.suffix.lower() in IMG_EXTS:
                return p
    return None


# Menu natif Streamlit : sections claires, icônes, page active mise en évidence
pg = st.navigation(
    {
        "Tableau de bord": [
            st.Page(page_home, title=P_HOME, icon=":material/dashboard:", url_path="vue-generale", default=True),
        ],
        "Données": [
            st.Page(page_sens, title=P_SENS, icon=":material/sensors:", url_path="capteurs"),
            st.Page(page_meteo, title=P_METEO, icon=":material/partly_cloudy_day:", url_path="meteo"),
            st.Page(page_water, title=P_WATER, icon=":material/water_drop:", url_path="eau"),
        ],
        "Intelligence": [
            st.Page(page_ai, title=P_AI, icon=":material/psychology:", url_path="ia"),
        ],
    },
    position="sidebar",
)
page = pg.title

# Logo ENS : petit, en haut à gauche (reste visible même menu replié)
_logo = trouver_logo()
if _logo is not None:
    st.logo(str(_logo), size="large", icon_image=str(_logo))

with st.sidebar:

    st.markdown('<div class="nav-sep"></div><div class="nav-cat">Paramètres</div>', unsafe_allow_html=True)
    soil_v = float(numeric_series("moistureLevel").iloc[-1]) if len(numeric_series("moistureLevel")) else None
    kind, source = "dataset", "Dernière mesure des capteurs (dataset)"
    bg_temp, bg_hum, bg_pres = default_temp, default_hum, default_pres
    with st.expander("Source des données météo", expanded=False):
        if page == P_AI:
            st.caption("Synchronisée avec les curseurs du simulateur IA.")
            mode_meteo = "Simulation IA"
        else:
            mode_meteo = st.radio(
                "Source",
                ["Dataset — dernière mesure", "Dataset — choisir une date", "Simulation manuelle"],
                label_visibility="collapsed",
            )
            if mode_meteo == "Dataset — choisir une date":
                if "datetime" in df.columns and df["datetime"].notna().any():
                    dts = df["datetime"].dropna()
                    d_in = st.date_input("Date", value=dts.max().date(),
                                         min_value=dts.min().date(), max_value=dts.max().date())
                    h_in = st.slider("Heure", 0, 23, 12)
                    target = pd.Timestamp(d_in).tz_localize("UTC") + pd.Timedelta(hours=h_in)
                    sub = df.dropna(subset=["datetime"])
                    row = sub.loc[(sub["datetime"] - target).abs().idxmin()]

                    def _v(col, default):
                        x = pd.to_numeric(row.get(col), errors="coerce")
                        return float(x) if pd.notna(x) else default

                    bg_temp, bg_hum, bg_pres = _v("temp", default_temp), _v("hum", default_hum), _v("pres", default_pres)
                    soil_v = _v("moistureLevel", None)
                    kind, source = "dataset", f"Mesure du {row['datetime']:%d/%m/%Y %H:%M} (dataset)"
                else:
                    st.caption("Aucune date exploitable dans le dataset.")
            elif mode_meteo == "Simulation manuelle":
                bg_temp = st.slider("Température (°C)", -10.0, 45.0, round(default_temp, 1), 0.5)
                bg_hum = st.slider("Humidité (%)", 5.0, 100.0, round(default_hum, 1), 1.0)
                bg_pres = st.slider("Pression (hPa)", 980.0, 1040.0, round(default_pres, 1), 0.5)
                kind, source = "demo", "Simulation manuelle — données de démonstration"

    if page == P_AI:
        bg_temp = st.session_state["sim_temp"]
        bg_hum = st.session_state["sim_hum"]
        bg_pres = st.session_state["sim_pres"]
        kind, source = "demo", "Simulation IA — valeurs de démonstration"

    statut_meteo, image_fond, fallback_grad = detecter_meteo(bg_temp, bg_hum, bg_pres)

    meteo = dict(label=statut_meteo, temp=bg_temp, hum=bg_hum, pres=bg_pres,
                 soil=soil_v, kind=kind, source=source)

    foot = f"Source : {data_filename or 'CSV non trouvé'}<br>Projet académique — Smart City Environment"
    if not image_fond.exists():
        foot += f"<br>Image météo manquante : assets/{image_fond.stem}.jpg/.png/.webp (dégradé actif)"
    st.markdown(f'<div class="side-foot">{foot}</div>', unsafe_allow_html=True)

# Application du fond dynamique (APRES le style global pour ne pas être écrasé)
appliquer_fond_meteo(image_fond, fallback_grad)


# --------------------------- HEADER ---------------------------
html(
    f"""
<div class="hero">
  <div>
    <small>SMART CITY • ENVIRONMENT • MACHINE LEARNING</small>
    <h1>{icon("leaf", 28, "#bce8d2")} AgriSmart AI</h1>
    <p>Tableau de bord intelligent pour la surveillance environnementale et l'optimisation de l'irrigation.</p>
  </div>
  <div class="weather-badge">
    <strong>{statut_meteo} {EMOJI_METEO[statut_meteo]}</strong>
    <span>{bg_temp:.1f} °C • {bg_hum:.0f}% hum. • {bg_pres:.0f} hPa</span>
  </div>
</div>
"""
)

if df.empty:
    st.error("Dataset introuvable. Place `feature_engineered.csv` ou `dataset_cleaned.csv` dans le dossier du projet.")
    st.stop()


pg.run()


st.divider()
st.caption("AgriSmart AI • Smart City Environment • Les décisions d'irrigation doivent être validées avec les mesures réelles et les contraintes agronomiques.")