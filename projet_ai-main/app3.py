import base64
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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


# --------------------------- MÉTÉO & FOND DYNAMIQUE ---------------------------
@st.cache_data
def charger_image_base64(chemin_image: str) -> str:
    data = Path(chemin_image).read_bytes()
    return base64.b64encode(data).decode()


def detecter_meteo(temp: float, hum: float, pres: float):
    """Détermine l'état météo à partir de temp (°C), hum (%) et pres (hPa)."""
    if temp <= 2.0 and (hum >= 60.0 or pres < 1012.0):
        return (
            "Neigeux ❄️",
            ASSETS_DIR / "neige.jpg",
            "linear-gradient(135deg, #cbd5e1, #e2e8f0)",
        )
    elif pres < 1008.0 and hum >= 68.0:
        return (
            "Pluvieux 🌧️",
            ASSETS_DIR / "pluie.jpg",
            "linear-gradient(135deg, #334155, #64748b)",
        )
    elif hum >= 68.0 or pres < 1013.0:
        return (
            "Nuageux ☁️",
            ASSETS_DIR / "nuageux.jpg",
            "linear-gradient(135deg, #94a3b8, #cbd5e1)",
        )
    else:
        return (
            "Ensoleillé ☀️",
            ASSETS_DIR / "soleil.jpg",
            "linear-gradient(135deg, #fef08a, #bae6fd)",
        )


def appliquer_fond_meteo(chemin_image: Path, fallback_gradient: str):
    """Applique l'image météo en arrière-plan tout en gardant les cartes lisibles."""
    if chemin_image.exists():
        img_b64 = charger_image_base64(str(chemin_image))
        ext = chemin_image.suffix.lstrip(".").lower()
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        bg_rule = (
            f'linear-gradient(rgba(16, 43, 37, 0.25), rgba(16, 43, 37, 0.25)), '
            f'url("data:image/{mime};base64,{img_b64}")'
        )
    else:
        bg_rule = fallback_gradient

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: {bg_rule} !important;
            background-size: cover !important;
            background-position: center !important;
            background-attachment: fixed !important;
            transition: background-image 0.5s ease-in-out;
        }}
        .block-container {{
            background-color: rgba(244, 247, 245, 0.55);
            backdrop-filter: blur(2px);
            border-radius: 18px;
            margin-top: 1.2rem;
            margin-bottom: 1.5rem;
            padding: 1.8rem 2rem 2.5rem 2rem !important;
            max-width: 1450px;
            box-shadow: 0 8px 32px rgba(16, 43, 37, 0.14);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------- STYLE GLOBAL ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] { background: #102b25; }
[data-testid="stSidebar"] * { color: #edf7f1 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 10px; border-radius: 8px; }
.hero {
  background: linear-gradient(115deg, rgba(16,43,37,0.92), rgba(23,99,75,0.90));
  color: white; padding: 24px 28px; border-radius: 16px; margin-bottom: 20px;
  box-shadow: 0 8px 24px rgba(16,43,37,.15);
  display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
}
.hero small { color:#bce8d2; letter-spacing:1.5px; font-weight:700; }
.hero h1 { margin:6px 0 4px 0; font-size:30px; color:white; }
.hero p { color:#d6e9df; margin:0; }
.weather-badge {
  background: rgba(255,255,255,0.16);
  border: 1px solid rgba(255,255,255,0.3);
  border-radius: 14px;
  padding: 12px 18px;
  text-align: right;
  min-width: 190px;
}
.weather-badge strong { font-size: 20px; display: block; color: #ffffff; }
.weather-badge span { font-size: 13px; color: #d6e9df; }
.section-title { color:#153b30; font-weight:800; font-size:21px; margin: 12px 0; }
.kpi {
  background: rgba(255,255,255,0.95); border:1px solid #e4ece7; border-radius:14px;
  padding:16px 18px; min-height:112px; box-shadow:0 3px 12px rgba(20,50,40,.05);
}
.kpi-label { color:#718078; font-size:13px; font-weight:600; }
.kpi-value { color:#173b30; font-size:27px; font-weight:800; margin-top:7px; }
.kpi-note { color:#8a9890; font-size:12px; margin-top:3px; }
.panel {
  background: rgba(255,255,255,0.95); border:1px solid #e4ece7; border-radius:14px;
  padding:18px 20px; margin-bottom:14px;
}
.status-good { background:#e8f7ef; color:#167044; padding:12px 15px; border-radius:10px; font-weight:700; }
.status-warn { background:#fff4df; color:#9a5a00; padding:12px 15px; border-radius:10px; font-weight:700; }
.status-danger { background:#fdecec; color:#a52d2d; padding:12px 15px; border-radius:10px; font-weight:700; }
div[data-testid="stMetric"] { background:rgba(255,255,255,0.95); border:1px solid #e4ece7; padding:12px 15px; border-radius:12px; }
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
            if path.exists():
                try:
                    loaded[key] = joblib.load(path)
                    break
                except Exception:
                    pass
    return loaded


df, data_filename = load_data()
models = load_models()


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def numeric_series(column):
    if column not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[column], errors="coerce").dropna()


# --------------------------- PLANNER : MÉTÉO ET BILAN HYDRIQUE ---------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_forecast(lat, lon):
    """Prévisions quotidiennes Open-Meteo sur 7 jours (sans clé API)."""
    params = {
        "latitude": lat, "longitude": lon, "forecast_days": 7, "timezone": "auto",
        "daily": "temperature_2m_max,precipitation_sum,precipitation_probability_max,relative_humidity_2m_mean",
    }
    with urlopen("https://api.open-meteo.com/v1/forecast?" + urlencode(params), timeout=10) as r:
        d = json.load(r)["daily"]
    return pd.DataFrame({
        "Date": pd.to_datetime(d["time"]),
        "Température max (°C)": d["temperature_2m_max"],
        "Pluie (mm)": d["precipitation_sum"],
        "Probabilité pluie (%)": d["precipitation_probability_max"],
        "Humidité air (%)": d["relative_humidity_2m_mean"],
    })


def simulate_plan(weather, soil, dry, wet, et_coef, rain_gain, irrigation_gain):
    """Bilan hydrique simplifié : sol(j+1) = sol(j) - évaporation + pluie + irrigation."""
    days = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
    rows = []
    for _, w in weather.iterrows():
        temp, rain = float(w["Température max (°C)"]), float(w["Pluie (mm)"])
        prob, air = float(w["Probabilité pluie (%)"]), float(w["Humidité air (%)"])
        loss = et_coef * max(temp - 5, 0) * (1 - min(max(air, 0), 100) / 200)
        gain = rain * rain_gain
        start, added, slot = soil, 0.0, "—"
        state = "Sec" if start < dry else ("Humide" if start >= wet else "Normal")
        rain_likely = rain >= 5 and prob >= 50
        projected = start - loss + (gain if rain_likely else 0)
        if start >= wet:
            action, why = "Reporter", f"Sol humide ({start:.0f} %), au-dessus du seuil de {wet} %."
        elif rain_likely and start - loss < dry:
            action, why = "Reporter", f"Pluie probable ({rain:.1f} mm, {prob:.0f} %) : réévaluer après la pluie."
        elif projected < dry:
            action, added, slot = "Irrigation proposée", irrigation_gain, "05:30 – 07:00"
            why = f"Sans apport, le sol descendrait à environ {max(projected, 0):.0f} % (seuil sec : {dry} %)."
        else:
            action, why = "Surveillance", f"Sol estimé à {projected:.0f} % en fin de journée sans apport."
        soil = float(np.clip(start - loss + gain + added, 0, 100))
        rows.append({
            "Jour": f"{days[w['Date'].weekday()]} {w['Date']:%d/%m}",
            "Temp. max (°C)": round(temp, 1), "Pluie (mm)": round(rain, 1),
            "Proba. pluie (%)": round(prob), "Humidité air (%)": round(air),
            "Sol début (%)": round(start, 1), "État estimé": state, "Action": action,
            "Créneau": slot, "Sol fin (%)": round(soil, 1), "Explication": why,
        })
    return pd.DataFrame(rows)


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


# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown("## 🌱 AgriSmart AI")
    st.caption("SMART IRRIGATION PLATFORM")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Vue générale",
            "📡 Capteurs & historique",
            "🤖 Intelligence artificielle",
            "💧 Gestion de l'eau",
            "🗓️ Smart Irrigation Planner",
        ],
        label_visibility="visible",
    )
    st.divider()

    st.markdown("### 🌤️ Ambiance météo")
    if page == "🤖 Intelligence artificielle":
        st.caption("Fond synchronisé automatiquement avec les curseurs du simulateur IA.")
        bg_temp = st.session_state["sim_temp"]
        bg_hum = st.session_state["sim_hum"]
        bg_pres = st.session_state["sim_pres"]
    else:
        mode_meteo = st.radio(
            "Source du fond",
            ["Auto (Dataset)", "Simulation manuelle"],
            horizontal=True,
        )
        if mode_meteo == "Simulation manuelle":
            bg_temp = st.slider("Température (°C)", -10.0, 45.0, round(default_temp, 1), 0.5)
            bg_hum = st.slider("Humidité (%)", 5.0, 100.0, round(default_hum, 1), 1.0)
            bg_pres = st.slider("Pression (hPa)", 980.0, 1040.0, round(default_pres, 1), 0.5)
        else:
            bg_temp, bg_hum, bg_pres = default_temp, default_hum, default_pres

    statut_meteo, image_fond, fallback_grad = detecter_meteo(bg_temp, bg_hum, bg_pres)
    st.info(f"Temps détecté : **{statut_meteo}**")
    if not image_fond.exists():
        st.caption(f"⚠️ Image manquante : `assets/{image_fond.name}` (dégradé actif)")

    st.divider()
    st.markdown("### État de la plateforme")
    st.markdown("🟢 Interface opérationnelle")
    st.caption(f"Source : {data_filename or 'CSV non trouvé'}")
    st.caption("Projet académique — Smart City Environment")

# Application du fond dynamique (APRES le style global pour ne pas être écrasé)
appliquer_fond_meteo(image_fond, fallback_grad)


# --------------------------- HEADER ---------------------------
st.markdown(
    f"""
<div class="hero">
  <div>
    <small>SMART CITY • ENVIRONMENT • MACHINE LEARNING</small>
    <h1>🌱 AgriSmart AI</h1>
    <p>Tableau de bord intelligent pour la surveillance environnementale et l'optimisation de l'irrigation.</p>
  </div>
  <div class="weather-badge">
    <strong>{statut_meteo}</strong>
    <span>{bg_temp:.1f} °C • {bg_hum:.0f}% hum. • {bg_pres:.0f} hPa</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

if df.empty:
    st.error("Dataset introuvable. Place `feature_engineered.csv` ou `dataset_cleaned.csv` dans le dossier du projet.")
    st.stop()


# --------------------------- PAGE 1 ---------------------------
if page == "🏠 Vue générale":
    st.markdown('<div class="section-title">Vue d’ensemble</div>', unsafe_allow_html=True)
    total = len(df)
    avg_temp = numeric_series("temp").mean()
    avg_hum = numeric_series("hum").mean()
    avg_moist = numeric_series("moistureLevel").mean()
    total_water = numeric_series("totalLitres").sum()
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("Mesures enregistrées", f"{total:,}".replace(",", " "), "Nombre de lignes du dataset")
    with c2:
        metric_card("Température moyenne", f"{avg_temp:.1f} °C" if pd.notna(avg_temp) else "N/D", "Capteur temp")
    with c3:
        metric_card("Humidité de l’air", f"{avg_hum:.1f} %" if pd.notna(avg_hum) else "N/D", "Moyenne historique")
    with c4:
        metric_card("Humidité du sol", f"{avg_moist:.1f} %" if pd.notna(avg_moist) else "N/D", "Moyenne historique")
    with c5:
        metric_card("Volume cumulé", f"{total_water:,.1f} L".replace(",", " ") if pd.notna(total_water) else "N/D", "Somme de totalLitres")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="section-title">Évolution des mesures</div>', unsafe_allow_html=True)
        if "datetime" in df.columns and df["datetime"].notna().any():
            cols = [c for c in ["temp", "hum", "moistureLevel"] if c in df.columns]
            if cols:
                plot_df = df[["datetime"] + cols].dropna(subset=["datetime"]).sort_values("datetime")
                if len(plot_df) > 2500:
                    plot_df = plot_df.iloc[:: max(1, len(plot_df) // 2500)]
                long_df = plot_df.melt("datetime", var_name="Indicateur", value_name="Valeur")
                fig = px.line(long_df, x="datetime", y="Valeur", color="Indicateur",
                              title="Historique des capteurs", template="plotly_white")
                fig.update_layout(height=370, margin=dict(l=10, r=10, t=55, b=10), legend_title="")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Colonnes de capteurs non disponibles.")
        else:
            st.info("La colonne datetime ne contient pas de dates exploitables.")
    with right:
        st.markdown('<div class="section-title">État de l’irrigation</div>', unsafe_allow_html=True)
        if "WateringStatus" in df.columns:
            status = df["WateringStatus"].value_counts(dropna=False).rename_axis("État").reset_index(name="Mesures")
            fig = px.pie(status, names="État", values="Mesures", hole=0.62,
                         title="Répartition de WateringStatus", template="plotly_white")
            fig.update_layout(height=370, margin=dict(l=10, r=10, t=55, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("WateringStatus absent du dataset.")

    st.markdown('<div class="section-title">Dernières mesures</div>', unsafe_allow_html=True)
    st.dataframe(df.tail(8), use_container_width=True, hide_index=True)


# --------------------------- PAGE 2 ---------------------------
elif page == "📡 Capteurs & historique":
    st.markdown('<div class="section-title">Surveillance des capteurs IoT</div>', unsafe_allow_html=True)
    available = [c for c in ["temp", "hum", "moistureLevel", "pres", "waterFlow", "totalLitres"] if c in df.columns]
    selected = st.multiselect("Indicateurs à afficher", available, default=available[:3])
    if selected and "datetime" in df.columns:
        plot_df = df[["datetime"] + selected].dropna(subset=["datetime"]).sort_values("datetime")
        if len(plot_df) > 4000:
            plot_df = plot_df.iloc[:: max(1, len(plot_df) // 4000)]
        fig = px.line(plot_df, x="datetime", y=selected, template="plotly_white",
                      title="Évolution temporelle des capteurs")
        fig.update_layout(height=440, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    elif not selected:
        st.info("Sélectionne au moins un indicateur.")
    else:
        st.warning("Aucune date exploitable pour afficher l’historique.")

    st.markdown('<div class="section-title">Statistiques descriptives</div>', unsafe_allow_html=True)
    if available:
        stats = df[available].apply(pd.to_numeric, errors="coerce").describe().T
        st.dataframe(stats.round(2), use_container_width=True)
    if "datetime" in df.columns:
        st.caption(f"Période couverte : {df['datetime'].min()} — {df['datetime'].max()}")


# --------------------------- PAGE 3 ---------------------------
elif page == "🤖 Intelligence artificielle":
    st.markdown('<div class="section-title">Simulateur de prédictions IA</div>', unsafe_allow_html=True)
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
    litres = max(0, (100 - moisture) * 1.1 + max(0, temp - 15) * 1.4 - hum * 0.2)
    if reg is not None:
        try:
            if isinstance(reg, dict):
                reg_model = reg.get("model")
                features = reg.get("features", [])
                if reg_model is not None and features:
                    vals = {**input_clf.iloc[0].to_dict(), "WateringStatus": pred, "waterFlow": 2.5 if pred else 0.0}
                    litres = max(0, float(reg_model.predict(pd.DataFrame([{k: vals.get(k, 0) for k in features}]))[0]))
                    demo_reg = False
        except Exception:
            demo_reg = True

    k1, k2, k3 = st.columns(3)
    with k1:
        metric_card("Décision d’irrigation", "ACTIVER" if pred == 1 else "ARRÊT",
                    "Classification" + (" • mode démo" if demo_clf else " • modèle chargé"))
    with k2:
        metric_card("Confiance", f"{confidence:.1f} %" if pd.notna(confidence) else "Non disponible",
                    "Probabilité du modèle")
    with k3:
        metric_card("Consommation estimée", f"{litres:.1f} L",
                    "Régression" + (" • estimation démo" if demo_reg else " • modèle chargé"))

    if pred == 1:
        st.markdown('<div class="status-warn">⚠️ Le modèle indique un besoin potentiel d’irrigation. Vérifier les conditions réelles avant toute action.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-good">✓ Le modèle ne recommande pas d’activer l’irrigation dans ce scénario.</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Profil environnemental</div>', unsafe_allow_html=True)
    clu = models["clustering"]
    if clu is not None:
        st.info("Un modèle de clustering est présent, mais son format doit être vérifié avant de l'utiliser dans cette page.")
    else:
        label = "Sec / aride" if moisture < 30 else ("Humide" if moisture > 60 else "Équilibré")
        st.metric("Profil estimé (règle de démonstration)", label)
    st.caption("Important : si les modèles ne sont pas chargés, les résultats sont des simulations pédagogiques, pas des prédictions ML réelles.")


# --------------------------- PAGE 4 ---------------------------
elif page == "💧 Gestion de l'eau":
    st.markdown('<div class="section-title">Analyse de la consommation d’eau</div>', unsafe_allow_html=True)
    litres_s = numeric_series("totalLitres")
    flow_s = numeric_series("waterFlow")
    x1, x2, x3 = st.columns(3)
    with x1:
        metric_card("Volume total", f"{litres_s.sum():,.1f} L".replace(",", " ") if len(litres_s) else "N/D", "Somme des valeurs disponibles")
    with x2:
        metric_card("Volume moyen", f"{litres_s.mean():.2f} L" if len(litres_s) else "N/D", "Par observation")
    with x3:
        metric_card("Débit moyen", f"{flow_s.mean():.2f}" if len(flow_s) else "N/D", "Unité selon le capteur")

    if "datetime" in df.columns and "totalLitres" in df.columns:
        water = df[["datetime", "totalLitres"]].copy()
        water["totalLitres"] = pd.to_numeric(water["totalLitres"], errors="coerce")
        water = water.dropna().sort_values("datetime")
        if len(water) > 3000:
            water = water.iloc[:: max(1, len(water) // 3000)]
        fig = px.area(water, x="datetime", y="totalLitres", title="Évolution de totalLitres", template="plotly_white")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.warning("Vérifie si totalLitres représente un volume par mesure ou un compteur cumulatif avant d'interpréter sa somme comme une consommation totale.")
    if "WateringStatus" in df.columns:
        st.markdown("**Comparaison selon l’état d’irrigation**")
        temp_df = df.copy()
        temp_df["totalLitres"] = pd.to_numeric(temp_df.get("totalLitres"), errors="coerce")
        summary = temp_df.groupby("WateringStatus", dropna=False)["totalLitres"].mean().reset_index()
        fig = px.bar(summary, x="WateringStatus", y="totalLitres", title="Volume moyen par état d’irrigation", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)


# --------------------------- PAGE 5: IRRIGATION PLANNER ---------------------------
elif page == "🗓️ Smart Irrigation Planner":
    st.markdown('<div class="section-title">Planificateur intelligent d’irrigation</div>', unsafe_allow_html=True)
    st.write("Analyse des mesures historiques de votre dataset, avec une proposition de créneau. Ce prototype ne commande pas de pompe.")

    required = ["temp", "hum", "moistureLevel", "pres"]
    planner_df, planner_source = df.copy(), data_filename or "dataset principal"
    for cand in [ROOT / "feature_engineered.csv", DATA_DIR / "feature_engineered.csv"]:
        if cand.exists():
            try:
                planner_df = pd.read_csv(cand, usecols=lambda c: c in required + ["datetime"])
                planner_source = cand.name
            except Exception as exc:
                st.warning(f"Chargement de feature_engineered.csv impossible : {exc}. Utilisation du dataset déjà chargé.")
            break

    missing_cols = [c for c in required if c not in planner_df.columns]
    if missing_cols:
        st.error(f"Colonnes nécessaires absentes du dataset : {missing_cols}")
    else:
        sensor_df = planner_df.copy()
        if "datetime" in sensor_df.columns:
            sensor_df["datetime"] = pd.to_datetime(sensor_df["datetime"], errors="coerce", utc=True)
        for col in required:
            sensor_df[col] = pd.to_numeric(sensor_df[col], errors="coerce")
        sensor_df = sensor_df.dropna(subset=required)
        if sensor_df.empty:
            st.warning("Aucune ligne valide pour les variables des capteurs.")
        else:
            if "datetime" in sensor_df.columns:
                sensor_df = sensor_df.sort_values("datetime")
            latest = sensor_df.iloc[-1]
            st.caption(f"Source utilisée : {planner_source} • dernière observation disponible du fichier")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🌡️ Température", f"{latest['temp']:.1f} °C")
            m2.metric("💧 Humidité air", f"{latest['hum']:.1f} %")
            m3.metric("🌱 Humidité sol", f"{latest['moistureLevel']:.1f}")
            m4.metric("🧭 Pression", f"{latest['pres']:.1f} hPa")

            st.markdown("### Variation des capteurs dans les données historiques")
            chart_df = sensor_df.tail(5000)
            if "datetime" in chart_df.columns and chart_df["datetime"].notna().any():
                st.line_chart(chart_df.set_index("datetime")[["temp", "moistureLevel"]])
            else:
                st.line_chart(chart_df[["temp", "moistureLevel"]])
            st.caption("Graphique des observations enregistrées dans le dataset — pas une prévision météo.")

            st.markdown("### Paramètres pour la planification")
            st.caption("Seuils utilisés pour classer le sol et décider de l’irrigation.")
            x, y = st.columns(2)
            with x:
                soil_threshold = st.slider(
                    "Seuil de sol sec (valeur indicative)", 0, 100, 30,
                    help="Seuil provisoire à adapter au type de sol, à la culture et à l'échelle du capteur.")
            with y:
                wet_threshold = st.slider(
                    "Seuil de sol humide (valeur indicative)", 0, 100, 60,
                    help="Au-dessus de ce seuil, le prototype ne propose pas d'irrigation.")
            if wet_threshold <= soil_threshold:
                st.error("Le seuil humide doit être supérieur au seuil sec.")
                st.stop()

            st.markdown("### Modèle d'évolution du sol (à calibrer)")
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                soil_value = st.number_input("Humidité actuelle du sol (%)", 0.0, 100.0,
                                             float(np.clip(latest["moistureLevel"], 0, 100)), 1.0)
            with p2:
                et_coef = st.slider("Perte par °C au-dessus de 5 °C", 0.05, 1.00, 0.35, 0.05)
            with p3:
                rain_gain = st.slider("Gain par mm de pluie", 0.2, 3.0, 1.0, 0.1)
            with p4:
                irrigation_gain = st.slider("Gain par irrigation (points)", 5, 50, 20)

            st.markdown("### Prévisions météo sur 7 jours")
            cities = {"Casablanca": (33.57, -7.59), "Rabat": (34.02, -6.84), "Marrakech": (31.63, -7.99),
                      "Fès": (34.03, -5.00), "Meknès": (33.89, -5.55), "Agadir": (30.43, -9.60),
                      "Tanger": (35.77, -5.80), "Oujda": (34.68, -1.91), "Béni Mellal": (32.34, -6.35),
                      "Autre (coordonnées)": None}
            city = st.selectbox("Localisation de la parcelle", list(cities))
            if cities[city] is None:
                g1, g2 = st.columns(2)
                lat = g1.number_input("Latitude", -90.0, 90.0, 33.57, format="%.4f")
                lon = g2.number_input("Longitude", -180.0, 180.0, -7.59, format="%.4f")
            else:
                lat, lon = cities[city]
            try:
                weather = fetch_forecast(lat, lon).dropna()
                if weather.empty:
                    raise ValueError("réponse vide")
                st.success("Prévisions Open-Meteo chargées.")
            except Exception as exc:
                st.warning(f"Open-Meteo indisponible ({exc}). Saisis les prévisions dans le tableau ci-dessous : les valeurs affichées sont des valeurs par défaut, pas des prévisions.")
                manual = pd.DataFrame({
                    "Date": pd.date_range(pd.Timestamp.today().normalize(), periods=7),
                    "Température max (°C)": float(latest["temp"]), "Pluie (mm)": 0.0,
                    "Probabilité pluie (%)": 0.0, "Humidité air (%)": float(latest["hum"]),
                })
                weather = st.data_editor(manual, disabled=["Date"], hide_index=True, use_container_width=True).dropna()

            plan_df = simulate_plan(weather, soil_value, soil_threshold, wet_threshold, et_coef, rain_gain, irrigation_gain)

            st.markdown("### Calendrier intelligent sur 7 jours")
            k1, k2, k3 = st.columns(3)
            with k1:
                metric_card("Irrigations proposées", int((plan_df["Action"] == "Irrigation proposée").sum()), "Sur la période")
            with k2:
                metric_card("Pluie prévue", f"{plan_df['Pluie (mm)'].sum():.1f} mm", "Cumul")
            with k3:
                metric_card("Sol estimé en fin de période", f"{plan_df['Sol fin (%)'].iloc[-1]:.0f} %", "Estimation")

            icons = {"Irrigation proposée": "💧", "Reporter": "⏸️", "Surveillance": "👁️"}
            css = {"Irrigation proposée": "status-warn", "Reporter": "status-good", "Surveillance": "status-good"}
            for _, r in plan_df.iterrows():
                st.markdown(f'<div class="{css[r["Action"]]}" style="margin-bottom:8px">{icons[r["Action"]]} {r["Jour"]} — {r["Action"]} '
                            f'<span style="font-weight:500">• {r["Explication"]}</span></div>', unsafe_allow_html=True)

            fig = go.Figure(go.Scatter(x=plan_df["Jour"], y=plan_df["Sol fin (%)"], mode="lines+markers",
                                       line=dict(color="#17634b", width=3)))
            fig.add_hline(y=soil_threshold, line_dash="dash", line_color="#c2410c", annotation_text="Seuil sec")
            fig.add_hline(y=wet_threshold, line_dash="dash", line_color="#0369a1", annotation_text="Seuil humide")
            fig.update_layout(title="Évolution estimée de l'humidité du sol", template="plotly_white", height=360,
                              paper_bgcolor="white", plot_bgcolor="white", font_color="#18352b")
            fig.update_yaxes(range=[0, 100], fixedrange=True, title="Humidité du sol (%)")
            fig.update_xaxes(fixedrange=True)
            st.plotly_chart(fig, use_container_width=True, theme=None)

            st.dataframe(plan_df, use_container_width=True, hide_index=True)
            st.download_button("⬇ Télécharger le planning CSV", plan_df.to_csv(index=False).encode("utf-8-sig"),
                               "smart_irrigation_planning_7_days.csv", "text/csv")
            st.info("Estimation par un bilan hydrique simplifié, non calibré. Chaque irrigation proposée est supposée réalisée pour calculer le jour suivant. "
                    "Ajuste les coefficients et les seuils avec des mesures réelles. Aucune pompe n'est commandée.")


st.divider()
st.caption("AgriSmart AI • Smart City Environment • Les décisions d'irrigation doivent être validées avec les mesures réelles et les contraintes agronomiques.")
