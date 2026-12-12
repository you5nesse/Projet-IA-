"""Gestion de l'eau : consommation, profils horaires, lien humidité du sol / irrigation."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from core.aggregation import aggregate_consumption_by_period
from core.config import PALETTE
from core.data import consumption_series, irrigation_label, resample_for_plot
from ui.charts import style_fig
from ui.components import fmt, metric_card, section


def render(ctx):
    df = ctx.df
    cons, mode = consumption_series(df)
    if mode == "missing" or cons.empty:
        st.info("Colonnes `datetime` et `totalLitres` nécessaires pour cette page.")
        return

    if mode == "cumulative":
        st.info("`totalLitres` ressemble à un compteur cumulatif : la consommation est calculée par différence entre mesures successives.")
    litres = cons["totalLitres"]
    flow = df["waterFlow"].dropna() if "waterFlow" in df.columns else None

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Volume consommé", fmt(litres.sum(), "L", 0), "Sur la période sélectionnée", "droplet", "blue")
    with c2:
        by_day = aggregate_consumption_by_period(cons, "day")
        metric_card("Moyenne journalière", fmt(by_day["totalLitres"].mean() if not by_day.empty else None, "L", 1), "Jours avec mesures", "activity", "teal")
    with c3:
        metric_card("Débit moyen", fmt(flow.mean() if flow is not None and len(flow) else None, "", 2), "Unité selon le capteur", "gauge", "green")

    t_time, t_profile, t_link = st.tabs(["Consommation dans le temps", "Profils", "Sol et décisions"])

    with t_time:
        period = st.radio("Regrouper", ["Par jour", "Par semaine"], horizontal=True, key="water_period")
        data = aggregate_consumption_by_period(cons, "day" if period == "Par jour" else "week")
        if data.empty:
            st.info("Aucune mesure datée.")
        else:
            fig = px.bar(data, x="Période", y="totalLitres", title=f"Volume consommé {period.lower()}",
                         labels={"totalLitres": "Volume (L)"})
            fig.update_traces(marker_color="#38a3d8")
            st.plotly_chart(style_fig(fig, 380), width="stretch")
        area = resample_for_plot(cons, ["totalLitres"], 1500)
        fig = px.area(area, x="datetime", y="totalLitres", title="Volume par mesure (moyenne lissée)")
        st.plotly_chart(style_fig(fig, 320), width="stretch")

    with t_profile:
        g1, g2 = st.columns(2)
        with g1:
            if "WateringStatus" in df.columns:
                tmp = df.assign(Etat=irrigation_label(df["WateringStatus"]))
                if mode == "cumulative":
                    tmp = tmp.assign(totalLitres=tmp["totalLitres"].diff().clip(lower=0))
                summary = tmp.groupby("Etat")["totalLitres"].mean().reset_index()
                fig = px.bar(summary, x="Etat", y="totalLitres", color="Etat", color_discrete_sequence=PALETTE,
                             title="Volume moyen par état d'irrigation")
                fig.update_layout(showlegend=False)
                st.plotly_chart(style_fig(fig, 360), width="stretch")
        with g2:
            hh = cons.assign(Heure=cons["datetime"].dt.hour).groupby("Heure")["totalLitres"].mean().reset_index()
            fig = px.bar(hh, x="Heure", y="totalLitres", title="Consommation moyenne par heure (UTC)")
            fig.update_traces(marker_color="#38a3d8")
            st.plotly_chart(style_fig(fig, 360), width="stretch")

    with t_link:
        if {"moistureLevel", "WateringStatus"} <= set(df.columns):
            sc = df[["moistureLevel", "WateringStatus"]].dropna()
            sc = sc.assign(Etat=irrigation_label(sc["WateringStatus"]))
            sc = sc.sample(min(len(sc), 20_000), random_state=0)
            fig = px.histogram(sc, x="moistureLevel", color="Etat", barmode="overlay", opacity=0.7, nbins=40,
                               color_discrete_sequence=PALETTE, title="Humidité du sol selon l'état d'irrigation")
            st.plotly_chart(style_fig(fig, 380), width="stretch")
            st.caption("Si l'irrigation démarre bien quand le sol est sec, les deux distributions doivent être nettement séparées.")
        if "WateringStatus" in df.columns:
            dec = df[["datetime", "WateringStatus"]].dropna()
            dec = dec.assign(Jour=dec["datetime"].dt.floor("D"), Etat=irrigation_label(dec["WateringStatus"]))
            daily = dec.groupby(["Jour", "Etat"]).size().reset_index(name="Mesures")
            fig = px.bar(daily, x="Jour", y="Mesures", color="Etat", barmode="stack", color_discrete_sequence=PALETTE,
                         title="Décisions d'irrigation par jour")
            st.plotly_chart(style_fig(fig, 360), width="stretch")
