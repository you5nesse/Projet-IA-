"""Connexions & données : état des endpoints, qualité du dataset, import CSV, modèles."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import data as D
from core.config import ROOT
from ui.components import section

SECRETS_EXAMPLE = """[mqtt]
host = "broker.example.com"
port = 1883
topic = "irrData"
username = ""
password = ""
tls = false

[api]
latest_url = "http://localhost:8000/latest"   # renvoie le dernier relevé en JSON
token = ""                                     # optionnel : en-tête Authorization: Bearer
interval = 5                                   # secondes entre deux requêtes"""


def render(ctx):
    t_end, t_data, t_mod = st.tabs(["Endpoints", "Dataset", "Modèles"])

    with t_end:
        snap = ctx.hub.snapshot()
        rows = []
        for s in snap.sources:
            statut = "Non configuré" if not s.configured else ("Connecté" if s.connected else ("Hors ligne" if s.connected is False else "En attente"))
            rows.append({"Source": s.name, "Statut": statut, "Détail": s.detail or s.error or "—",
                         "Dernier message": f"{s.last_received:%d/%m %H:%M:%S}" if s.last_received else "—"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if ctx.hub.api is not None and st.button("Tester l'API maintenant"):
            ctx.hub.poll(force=True)
            s = ctx.hub.api.snapshot()
            (st.success("L'API répond correctement.") if s["connected"] else st.error(s["error"]))
        with st.expander("Configuration (`.streamlit/secrets.toml`)"):
            st.code(SECRETS_EXAMPLE, language="toml")
        with st.expander("Formats de messages acceptés"):
            st.markdown(
                "Un objet JSON **plat** ou **imbriqué**. Clés reconnues :\n\n"
                "- température : `temp`, `temperature`, `ambientData.temperature`, `ambiantData.temperature`\n"
                "- humidité air : `hum`, `humidity`, `ambientData.humidity`\n"
                "- humidité sol : `moistureLevel`, `soilMoisture`, `soilData.humidity`, `soilData.moisture`\n"
                "- pression / débit : `pres`, `pressure` / `waterFlow`, `flow`\n"
                "- irrigation : `WateringStatus`, `irrigation`, `pumpStatus`… (0/1, on/off, true/false)\n\n"
                "Une API peut aussi renvoyer une liste (le dernier élément est utilisé) ou `{\"data\": {...}}`."
            )

    with t_data:
        info = ctx.dataset
        st.write(f"**Source :** `{info.name}`" + (" — *jeu d'exemple généré (aucun dataset réel détecté)*" if info.is_sample else ""))
        rep = D.quality_report(ctx.df_all, ctx.dropped_dates)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes", f"{rep['rows']:,}".replace(",", " "))
        c2.metric("Doublons de date", rep.get("duplicates", "N/D"))
        c3.metric("Dates invalides écartées", rep["dropped_dates"])
        c4.metric("Plus grand trou", str(rep["max_gap"]).split(".")[0] if "max_gap" in rep else "N/D")
        if "start" in rep:
            st.caption(f"Couverture : {rep['start']:%d/%m/%Y} → {rep['end']:%d/%m/%Y} · pas médian {rep['median_step']}")
        if rep.get("missing_pct"):
            miss = pd.DataFrame({"Colonne": list(rep["missing_pct"]), "Valeurs manquantes (%)": [round(v, 2) for v in rep["missing_pct"].values()]})
            st.dataframe(miss, width="stretch", hide_index=True)

        section("Importer un autre dataset")
        up = st.file_uploader("Fichier CSV (colonnes attendues : datetime, temp, hum, moistureLevel, …)", type="csv")
        if up is not None and st.session_state.get("uploaded_dataset", {}).get("name") != up.name:
            df, dropped = D.prepare(pd.read_csv(up))
            st.session_state.uploaded_dataset = {"df": df, "dropped": dropped, "name": up.name}
            st.rerun()
        if "uploaded_dataset" in st.session_state and st.button("Revenir au dataset du projet"):
            del st.session_state["uploaded_dataset"]
            st.rerun()
        with st.expander("Où placer le dataset ?"):
            st.markdown("Ordre de recherche : variable d'environnement `AGRISMART_DATA`, puis `data/dataset_cleaned.csv`, "
                        "`data/feature_engineered.csv`, la racine du projet, puis `../dataset/`.")
            st.code("\n".join(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in D.dataset_candidates()[:8]))

    with t_mod:
        for key, path in ctx.models.paths.items():
            st.write(f"{'✅' if path else '⚪'} **{key}** — `{path.relative_to(ROOT) if path and path.is_relative_to(ROOT) else (path or 'non trouvé')}`")
        for issue in ctx.models.issues:
            st.warning(issue)
        st.caption("Placez les fichiers `.joblib` dans `models/classification/`, `models/regression/` et `models/clustering/`.")
