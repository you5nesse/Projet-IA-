"""Temps réel : état des endpoints (MQTT / API REST), dernière mesure, alertes et tampon d'historique."""
from __future__ import annotations

import streamlit as st

from core.alerts import evaluate_alerts
from core.config import THRESHOLDS
from ui.charts import multi_line
from ui.components import alerts_panel, fmt, html, irrigation_card, metric_card, section


def render(ctx):
    section("Flux temps réel")
    if not ctx.hub.snapshot().configured:
        st.info(
            "Aucun endpoint configuré. Ajoutez une section `[mqtt]` et/ou `[api]` dans "
            "`.streamlit/secrets.toml` (voir `secrets.toml.example`), puis relancez l'application. "
            "Pour tester sans matériel : `python scripts/mock_endpoint.py`."
        )
        return
    _panel(ctx.hub)


@st.fragment(run_every="3s")
def _panel(hub):
    hub.poll()
    snap = hub.snapshot()

    cols = st.columns(len(snap.sources))
    for col, src in zip(cols, snap.sources):
        with col:
            if not src.configured:
                metric_card(src.name, "Non configuré", src.error or "Section absente de secrets.toml", "alert", "teal")
            elif src.connected:
                last = f"Dernier message : {src.last_received:%H:%M:%S} UTC" if src.last_received else "En attente de données…"
                metric_card(src.name, "Connecté", f"{src.detail}<br>{last}", "check", "green")
            else:
                metric_card(src.name, "Hors ligne" if src.connected is False else "En attente", src.error or src.detail, "stop", "amber")

    if snap.latest is None:
        st.info("En attente des premières données…")
        return

    r = snap.latest
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.15])
    with c1:
        metric_card("Température", fmt(r.get("temp"), "°C"), "Dernière mesure", "thermo", "amber")
    with c2:
        metric_card("Humidité de l'air", fmt(r.get("hum"), "%", 0), "Dernière mesure", "droplet", "blue")
    with c3:
        metric_card("Humidité du sol", fmt(r.get("moistureLevel"), "%", 0), "Dernière mesure", "leaf", "green")
    with c4:
        irrigation_card(r.get("irrigation"))

    section("Alertes")
    alerts_panel(evaluate_alerts(r, irrigation=r.get("irrigation"), age_seconds=snap.age_seconds()))

    hist = snap.history
    if len(hist) >= 2:
        section(f"Historique en mémoire ({len(hist)} mesures)")
        hist = hist.rename(columns={"received_at": "datetime"})
        cols = [c for c in ("temp", "hum", "moistureLevel") if c in hist.columns and hist[c].notna().any()]
        if cols:
            st.plotly_chart(multi_line(hist, cols, "Mesures reçues en direct", 340, max_points=600), width="stretch", key="live_chart")
    with st.expander("Dernier message brut (JSON)"):
        st.json(r["raw"])
    html(f'<div class="kv">Mise à jour automatique toutes les 3 s · données considérées périmées après {THRESHOLDS.stale_after_s // 60} min.</div>')
