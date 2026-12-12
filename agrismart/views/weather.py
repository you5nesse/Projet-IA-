"""Météo & environnement."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from core.data import resample_for_plot
from ui.charts import style_fig, temp_hum
from ui.components import fmt, metric_card, section, weather_banner, weather_minis


def render(ctx):
    section("Conditions actuelles")
    weather_banner(ctx.weather)
    weather_minis(ctx.weather)

    df = ctx.df
    if df.empty:
        st.info("Aucune mesure sur la période sélectionnée.")
        return
    section("Tendances")
    if {"temp", "hum"} <= set(df.columns):
        st.plotly_chart(temp_hum(df, 400), width="stretch")
    if "temp" in df.columns:
        daily = df.set_index("datetime")["temp"].resample("D").agg(["min", "mean", "max"]).dropna()
        if not daily.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=daily.index, y=daily["max"], name="Max", line=dict(color="#e5696a", width=1.5)))
            fig.add_trace(go.Scatter(x=daily.index, y=daily["min"], name="Min", line=dict(color="#38a3d8", width=1.5),
                                     fill="tonexty", fillcolor="rgba(56,163,216,0.12)"))
            fig.add_trace(go.Scatter(x=daily.index, y=daily["mean"], name="Moyenne", line=dict(color="#e8833a", width=2.5)))
            fig.update_layout(title="Température journalière (min / moyenne / max)", hovermode="x unified")
            st.plotly_chart(style_fig(fig, 360), width="stretch")
    if "moistureLevel" in df.columns and df["moistureLevel"].notna().any():
        sm = df["moistureLevel"].dropna()
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Sol · dernière mesure", fmt(sm.iloc[-1], "%"), "Sur la période", "leaf", "teal")
        with c2:
            metric_card("Sol · moyenne", fmt(sm.mean(), "%"), "Sur la période", "leaf", "green")
        with c3:
            metric_card("Sol · min / max", f"{sm.min():.0f} – {sm.max():.0f} %", "Plage observée", "activity", "blue")
