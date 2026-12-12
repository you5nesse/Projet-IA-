"""Règles d'alerte pures (sans Streamlit) : faciles à tester et à faire évoluer."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import THRESHOLDS, Thresholds

_ORDER = {"danger": 0, "warn": 1, "info": 2, "ok": 3}


@dataclass(frozen=True)
class Alert:
    level: str  # danger | warn | info | ok
    title: str
    detail: str


def _num(values: dict, key: str) -> float | None:
    v = values.get(key)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def evaluate_alerts(
    values: dict,
    *,
    irrigation: bool | None = None,
    age_seconds: float | None = None,
    thresholds: Thresholds = THRESHOLDS,
) -> list[Alert]:
    t = thresholds
    alerts: list[Alert] = []
    soil, temp, hum = _num(values, "moistureLevel"), _num(values, "temp"), _num(values, "hum")

    if age_seconds is not None and age_seconds > t.stale_after_s:
        alerts.append(Alert("warn", "Données temps réel périmées",
                            f"Aucun message depuis {age_seconds / 60:.0f} min : vérifier le capteur ou le broker."))
    if soil is not None:
        if soil < t.soil_critical:
            alerts.append(Alert("danger", "Sol très sec", f"Humidité du sol à {soil:.0f} % (seuil critique {t.soil_critical:.0f} %)."))
        elif soil < t.soil_dry and irrigation is not True:
            alerts.append(Alert("warn", "Sol sec, irrigation à l'arrêt", f"Humidité du sol à {soil:.0f} % (< {t.soil_dry:.0f} %)."))
        if soil > t.soil_wet and irrigation is True:
            alerts.append(Alert("warn", "Irrigation active sur sol humide", f"Sol à {soil:.0f} % (> {t.soil_wet:.0f} %) : risque de gaspillage d'eau."))
    if temp is not None:
        if temp > t.temp_hot:
            alerts.append(Alert("warn", "Forte chaleur", f"{temp:.1f} °C (> {t.temp_hot:.0f} °C) : évaporation élevée."))
        elif temp < t.temp_frost:
            alerts.append(Alert("warn", "Risque de gel", f"{temp:.1f} °C (< {t.temp_frost:.0f} °C)."))
    if hum is not None and hum < t.hum_low:
        alerts.append(Alert("info", "Air très sec", f"Humidité de l'air à {hum:.0f} %."))

    if not alerts:
        alerts.append(Alert("ok", "Aucune anomalie", "Toutes les mesures sont dans les plages attendues."))
    return sorted(alerts, key=lambda a: _ORDER[a.level])
