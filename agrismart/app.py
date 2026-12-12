"""AgriSmart AI — point d'entrée : configuration, navigation, filtres globaux.

Lancer :  streamlit run app.py
"""
from __future__ import annotations

from datetime import timedelta

import streamlit as st

st.set_page_config(page_title="AgriSmart AI | Dashboard", page_icon="🌱", layout="wide", initial_sidebar_state="expanded")

from core.context import build_context, load_dataset_bundle  # noqa: E402
from core.weather import CONDITIONS, condition_image, logo_path  # noqa: E402
from ui.components import hero  # noqa: E402
from ui.theme import apply_theme, apply_weather_background  # noqa: E402
from views import ai, live, overview, sensors, system, water, weather  # noqa: E402

apply_theme()


def _page(module, ctx_holder):
    def run():
        module.render(ctx_holder["ctx"])
    run.__name__ = module.__name__.split(".")[-1]
    return run


ctx_holder: dict = {}
pages = {
    "Supervision": [
        st.Page(_page(overview, ctx_holder), title="Vue d'ensemble", icon=":material/dashboard:", url_path="vue-d-ensemble", default=True),
        st.Page(_page(live, ctx_holder), title="Temps réel", icon=":material/sensors:", url_path="temps-reel"),
    ],
    "Analyse": [
        st.Page(_page(sensors, ctx_holder), title="Capteurs & historique", icon=":material/monitoring:", url_path="capteurs"),
        st.Page(_page(weather, ctx_holder), title="Météo & environnement", icon=":material/partly_cloudy_day:", url_path="meteo"),
        st.Page(_page(water, ctx_holder), title="Gestion de l'eau", icon=":material/water_drop:", url_path="eau"),
    ],
    "Intelligence": [
        st.Page(_page(ai, ctx_holder), title="Prédictions IA", icon=":material/psychology:", url_path="ia"),
    ],
    "Système": [
        st.Page(_page(system, ctx_holder), title="Connexions & données", icon=":material/settings:", url_path="systeme"),
    ],
}
nav = st.navigation(pages, position="sidebar")

logo = logo_path()
if logo is not None:
    st.logo(str(logo), size="large", icon_image=str(logo))

# ---- Données + filtre global de période ----
df_all, info, dropped = load_dataset_bundle()
if df_all.empty:
    hero("AgriSmart AI", "Aucun dataset trouvé", [("off", "Dataset manquant")])
    st.error("Dataset introuvable. Placez `dataset_cleaned.csv` dans `data/` ou générez un exemple : `python scripts/make_sample_data.py`.")
    st.stop()

with st.sidebar:
    st.markdown("**Période d'analyse**")
    dmin, dmax = df_all["datetime"].min().date(), df_all["datetime"].max().date()
    preset = st.segmented_control("Raccourci", ["7 j", "30 j", "Tout"], default="Tout", label_visibility="collapsed", key="preset")
    default_start = {"7 j": dmax - timedelta(days=6), "30 j": dmax - timedelta(days=29)}.get(preset, dmin)
    picked = st.date_input("Période", value=(max(default_start, dmin), dmax), min_value=dmin, max_value=dmax,
                           key=f"period_{preset}", label_visibility="collapsed")
    period = (picked[0], picked[1]) if isinstance(picked, (tuple, list)) and len(picked) == 2 else (dmin, dmax)

ctx = build_context(period, df_all, info, dropped)
ctx_holder["ctx"] = ctx

# ---- Thème + en-tête ----
w = ctx.weather
apply_weather_background(condition_image(w.label), CONDITIONS[w.label]["gradient"])
snap = ctx.hub.snapshot()
chips = [(("on" if ctx.state.kind == "live" else "warn"), "Temps réel" if ctx.state.kind == "live" else "Mode historique"),
         ("on", f"{w.label} {CONDITIONS[w.label]['emoji']} · {w.temp:.1f} °C")]
if not snap.configured:
    chips[0] = ("off", "Aucun endpoint")
hero("AgriSmart AI", "Surveillance environnementale et aide à l'irrigation — dataset + endpoints temps réel.", chips)

with st.sidebar:
    st.caption(f"Source : {info.name}" + (" (exemple)" if info.is_sample else "") + "  \nProjet académique — Smart City Environment")

nav.run()
