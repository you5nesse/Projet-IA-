"""Vue d'ensemble : état actuel, alertes, indicateurs de la période, tendances."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from core.alerts import evaluate_alerts
from core.config import PALETTE
from core.data import consumption_series, irrigation_label
from ui.charts import multi_line, style_fig
from ui.components import alerts_panel, fmt, irrigation_card, metric_card, section, source_chip


def render(ctx):
    s, v = ctx.state, ctx.state.values

    section("État actuel")
    source_chip(s.kind, s.source, ctx.dataset.is_sample and s.kind == "dataset")
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.15])
    with c1:
        metric_card("Température", fmt(v["temp"], "°C"), "Air ambiant", "thermo", "amber")
    with c2:
        metric_card("Humidité de l'air", fmt(v["hum"], "%", 0), "Capteur ambiant", "droplet", "blue")
    with c3:
        metric_card("Humidité du sol", fmt(v.get("moistureLevel"), "%", 0), "Capteur sol", "leaf", "green")
    with c4:
        irrigation_card(s.irrigation)

    section("Alertes")
    alerts_panel(evaluate_alerts(v, irrigation=s.irrigation, age_seconds=s.age_seconds if s.kind == "live" else None))

    df = ctx.df
    section(f"Période sélectionnée · {ctx.period[0]:%d/%m/%Y} → {ctx.period[1]:%d/%m/%Y}")
    if df.empty:
        st.info("Aucune mesure sur cette période. Élargissez le filtre dans la barre latérale.")
        return

    cons, mode = consumption_series(df)
    water = cons["totalLitres"].sum() if not cons.empty else None
    rate = (df["WateringStatus"] == 1).mean() * 100 if "WateringStatus" in df.columns else None
    k = st.columns(5)
    with k[0]:
        metric_card("Mesures", f"{len(df):,}".replace(",", " "), "Lignes de la période", "activity", "green")
    with k[1]:
        metric_card("Température moyenne", fmt(df["temp"].mean() if "temp" in df else None, "°C"), "Sur la période", "thermo", "amber")
    with k[2]:
        metric_card("Humidité du sol moyenne", fmt(df["moistureLevel"].mean() if "moistureLevel" in df else None, "%", 0), "Sur la période", "leaf", "teal")
    with k[3]:
        note = "Différence du compteur cumulatif" if mode == "cumulative" else "Somme des volumes mesurés"
        metric_card("Eau consommée", fmt(water, "L", 0), note, "droplet", "blue")
    with k[4]:
        metric_card("Temps d'irrigation", fmt(rate, "%", 1), "Part des mesures « Marche »", "gauge", "green")

    left, right = st.columns([1.5, 1])
    with left:
        cols = [c for c in ("temp", "hum", "moistureLevel") if c in df.columns]
        if cols:
            st.plotly_chart(multi_line(df, cols, "Évolution des capteurs", 370), width="stretch")
    with right:
        if "WateringStatus" in df.columns:
            counts = irrigation_label(df["WateringStatus"]).value_counts().rename_axis("État").reset_index(name="Mesures")
            fig = px.pie(counts, names="État", values="Mesures", hole=0.62, title="Répartition de l'irrigation",
                         color_discrete_sequence=PALETTE)
            st.plotly_chart(style_fig(fig, 370), width="stretch")

    section("Dernières mesures")
    show = [c for c in ("datetime", "temp", "hum", "moistureLevel", "pres", "waterFlow", "totalLitres", "WateringStatus") if c in df.columns]
    tail = df[show].tail(10).iloc[::-1]
    st.dataframe(tail, width="stretch", hide_index=True)
