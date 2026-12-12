"""Détection de la condition météo et choix de l'image de fond."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import ASSETS_DIR

CONDITIONS = {
    "Neigeux": dict(gradient="linear-gradient(135deg, #cbd5e1, #e2e8f0)", icon="snow", emoji="❄️", css="wx-c-snow", alias=("neige", "snow")),
    "Pluvieux": dict(gradient="linear-gradient(135deg, #334155, #64748b)", icon="rain", emoji="🌧️", css="wx-c-rain", alias=("pluie", "pluv", "rain")),
    "Nuageux": dict(gradient="linear-gradient(135deg, #94a3b8, #cbd5e1)", icon="cloud", emoji="☁️", css="wx-c-cloud", alias=("nuage", "cloud")),
    "Ensoleillé": dict(gradient="linear-gradient(135deg, #fef08a, #bae6fd)", icon="sun", emoji="☀️", css="wx-c-sun", alias=("soleil", "sunny", "sun", "clear", "ensoleil")),
}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


@dataclass(frozen=True)
class Weather:
    label: str
    temp: float
    hum: float
    pres: float
    soil: float | None
    source: str
    kind: str  # "live" | "dataset"


def detect_condition(temp: float, hum: float, pres: float, pres_ref: float = 1013.0) -> str:
    """Les capteurs mesurent ~965 hPa (altitude), donc la pression est comparée à la médiane de la station."""
    if temp <= 2.0 and (hum >= 60.0 or pres < pres_ref - 1.0):
        return "Neigeux"
    if pres < pres_ref - 5.0 and hum >= 68.0:
        return "Pluvieux"
    if hum >= 68.0 or pres < pres_ref - 2.0:
        return "Nuageux"
    return "Ensoleillé"


def condition_image(label: str) -> Path | None:
    if not ASSETS_DIR.is_dir():
        return None
    files = sorted(p for p in ASSETS_DIR.iterdir() if p.suffix.lower() in IMG_EXTS)
    for kw in CONDITIONS[label]["alias"]:
        for p in files:
            if kw in p.stem.lower():
                return p
    return None


def logo_path() -> Path | None:
    if not ASSETS_DIR.is_dir():
        return None
    for p in sorted(ASSETS_DIR.iterdir()):
        if "logo" in p.stem.lower() and p.suffix.lower() in IMG_EXTS:
            return p
    return None
