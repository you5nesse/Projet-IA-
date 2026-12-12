"""Composants visuels réutilisables (HTML/CSS) : icônes, cartes KPI, décisions, alertes, bannière météo."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.alerts import Alert
from core.weather import CONDITIONS, Weather

_ICONS = {
    "leaf": '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
    "cloud": '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>',
    "rain": '<path d="M4 14.9A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.2"/><path d="M16 14v6M8 14v6M12 16v6"/>',
    "snow": '<path d="M2 12h20M12 2v20M20 16l-4-4 4-4M4 8l4 4-4 4M16 4l-4 4-4-4M8 20l4-4 4 4"/>',
    "thermo": '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>',
    "droplet": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "wind": '<path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2M9.6 4.6A2 2 0 1 1 11 8H2M12.6 19.4A2 2 0 1 0 14 16H2"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "stop": '<path d="M7.86 2h8.28L22 7.86v8.28L16.14 22H7.86L2 16.14V7.86z"/><path d="m15 9-6 6M9 9l6 6"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4M12 17h.01"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
}


def icon(name: str, size: int = 20, color: str = "currentColor") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>')


def html(s: str) -> None:
    """HTML sur une seule ligne (évite que Markdown le prenne pour un bloc de code)."""
    st.markdown(" ".join(line.strip() for line in s.strip().splitlines()), unsafe_allow_html=True)


def section(title: str) -> None:
    html(f'<div class="section-title">{title}</div>')


def hero(title: str, subtitle: str, chips: list[tuple[str, str]]) -> None:
    chips_html = "".join(f'<span class="chip {cls}"><span class="dot"></span>{txt}</span>' for cls, txt in chips)
    html(f'<div class="hero compact"><div><small>SMART CITY • ENVIRONMENT • MACHINE LEARNING</small>'
         f'<h1>{icon("leaf", 24, "#bce8d2")} {title}</h1><p>{subtitle}</p></div><div class="chips">{chips_html}</div></div>')


def source_chip(kind: str, text: str, is_sample: bool = False) -> None:
    cls = "src-live" if kind == "live" else ("src-sample" if is_sample else "src-ds")
    html(f'<span class="src-chip {cls}">{text}</span>')


def metric_card(label, value, note="", icon_name=None, tone="green") -> None:
    ic = f'<div class="kpi-ic tone-{tone}">{icon(icon_name, 18)}</div>' if icon_name else ""
    html(f'<div class="kpi">{ic}<div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
         f'<div class="kpi-note">{note}</div></div>')


def fmt(value, unit="", digits=1, na="N/D") -> str:
    try:
        if value is None or pd.isna(value):
            return na
        return f"{float(value):,.{digits}f}".replace(",", " ") + (f" {unit}" if unit else "")
    except (TypeError, ValueError):
        return na


def irrigation_card(state: bool | None) -> None:
    if state is True:
        cls, ic, val, note = "live-on", "check", "EN MARCHE", "Pompe/vanne signalée active"
    elif state is False:
        cls, ic, val, note = "live-off", "stop", "À L'ARRÊT", "Aucune irrigation en cours"
    else:
        cls, ic, val, note = "live-unknown", "alert", "NON TRANSMIS", "État absent ou non reconnu"
    html(f'<div class="live-irrigation {cls}"><div class="live-state-icon">{icon(ic, 22)}</div><div>'
         f'<div class="live-state-label">ÉTAT DE L\'IRRIGATION</div><div class="live-state-value">{val}</div>'
         f'<div class="live-state-note">{note}</div></div></div>')


def alerts_panel(alerts: list[Alert]) -> None:
    ico = {"danger": "stop", "warn": "alert", "info": "activity", "ok": "check"}
    for a in alerts:
        html(f'<div class="alert {a.level}">{icon(ico[a.level], 20)}<div><div class="a-t">{a.title}</div>'
             f'<div class="a-d">{a.detail}</div></div></div>')


def decision_card(state: str, note: str) -> None:
    cfg = {
        "ON": ("dec-on", "check", "ON", "Irrigation recommandée"),
        "ARRET": ("dec-off", "stop", "ARRÊT", "Irrigation non recommandée"),
        "ATTENTION": ("dec-warn", "alert", "ATTENTION", "Décision non fiable"),
    }
    cls, ic, value, label = cfg[state]
    html(f'<div class="dec-card {cls}"><div class="ic">{icon(ic, 28)}</div><div>'
         f'<div class="dec-label">Décision d\'irrigation • {label}</div><div class="dec-value">{value}</div>'
         f'<div class="dec-note">{note}</div></div></div>')


def confidence_card(conf: float) -> None:
    if pd.isna(conf):
        cls, txt, width, level, color = "conf-na", "Non disponible", 0, "Probabilité indisponible", "#9aa8a1"
    else:
        width, txt = max(0, min(100, conf)), f"{conf:.1f} %"
        if conf >= 80:
            cls, color, level = "conf-high", "#1f9d6b", "Confiance élevée"
        elif conf >= 60:
            cls, color, level = "conf-mid", "#e0a030", "Confiance moyenne"
        else:
            cls, color, level = "conf-low", "#d95c5c", "Confiance faible"
    html(f'<div class="kpi" style="min-height:118px"><div class="kpi-ic tone-teal">{icon("shield", 18)}</div>'
         f'<div class="kpi-label">Confiance du modèle</div><div class="kpi-value {cls}">{txt}</div>'
         f'<div class="conf-bar"><div style="width:{width}%;background:{color}"></div></div>'
         f'<div class="kpi-note">{level}</div></div>')


def water_card(value_text: str, note: str) -> None:
    html(f'<div class="dec-card water-card"><div class="ic">{icon("droplet", 28)}</div><div>'
         f'<div class="dec-label">Consommation estimée</div><div class="dec-value">{value_text}</div>'
         f'<div class="dec-note">{note}</div></div></div>')


def weather_banner(w: Weather) -> None:
    c = CONDITIONS[w.label]
    src_cls = "wx-ds" if w.kind == "dataset" else "wx-demo"
    html(f'<div class="wx-banner {c["css"]}"><div><div class="wx-temp">{w.temp:.1f} °C</div>'
         f'<div class="wx-cond">{icon(c["icon"], 22)} {w.label}</div>'
         f'<span class="wx-src {src_cls}">{w.source}</span></div><div class="wx-ill">{icon(c["icon"], 96)}</div></div>')


def weather_minis(w: Weather) -> None:
    hum, soil = w.hum, w.soil
    hum_t = "amber" if hum < 40 else ("blue" if hum >= 70 else "teal")
    hum_n = "Air sec" if hum < 40 else ("Air humide" if hum >= 70 else "Humidité modérée")
    if soil is None or pd.isna(soil):
        soil_t, soil_v, soil_n = "grey", "Non disponible", "Capteur sol absent"
    else:
        soil_t = "amber" if soil < 30 else ("blue" if soil > 60 else "green")
        soil_v = f"{soil:.0f} %"
        soil_n = "Sol sec" if soil < 30 else ("Sol humide" if soil > 60 else "Sol équilibré")
    items = [
        ("droplet", "Humidité de l'air", f"{hum:.0f} %", hum_t, hum_n),
        ("leaf", "Humidité du sol", soil_v, soil_t, soil_n),
        ("gauge", "Pression", f"{w.pres:.0f} hPa", "green", "Dernière mesure"),
        ("wind", "Vent et pluie", "Non disponible", "grey", "Pas de capteur dédié"),
    ]
    for col, (ic, lab, val, tone, note) in zip(st.columns(4), items):
        with col:
            html(f'<div class="wx-mini t-{tone}"><div class="kpi-ic tone-{tone if tone != "grey" else "teal"}">{icon(ic, 18)}</div>'
                 f'<div class="kpi-label">{lab}</div><div class="kpi-value">{val}</div><div class="kpi-note">{note}</div></div>')
