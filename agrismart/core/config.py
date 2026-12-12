"""Configuration centrale : chemins, palette, seuils d'alerte, lecture des secrets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

APP_NAME = "AgriSmart AI"
PALETTE = ["#1f9d6b", "#38a3d8", "#f2a93b", "#7c9a8a", "#e5696a"]

# colonne -> (libellé, unité, couleur)
SENSORS: dict[str, tuple[str, str, str]] = {
    "temp": ("Température", "°C", "#e8833a"),
    "hum": ("Humidité de l'air", "%", "#38a3d8"),
    "moistureLevel": ("Humidité du sol", "%", "#1f9d6b"),
    "pres": ("Pression", "hPa", "#7c9a8a"),
    "waterFlow": ("Débit", "", "#f2a93b"),
    "totalLitres": ("Volume", "L", "#2a7fb0"),
}
NUMERIC_COLUMNS = list(SENSORS) + ["cummulatedLetters"]


@dataclass(frozen=True)
class Thresholds:
    soil_critical: float = 15.0   # % : sol très sec
    soil_dry: float = 30.0        # % : sol sec
    soil_wet: float = 60.0        # % : sol humide
    temp_hot: float = 38.0        # °C
    temp_frost: float = 2.0       # °C
    hum_low: float = 20.0         # % : air très sec
    stale_after_s: int = 300      # s : donnée temps réel considérée périmée


THRESHOLDS = Thresholds()


def _parse_toml(path: Path) -> dict:
    try:
        import tomllib
    except ImportError:  # Python < 3.11
        import tomli as tomllib  # type: ignore
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}


def read_secrets() -> dict:
    """Secrets Streamlit si disponibles, sinon `.streamlit/secrets.toml` du projet."""
    try:
        import streamlit as st

        data = st.secrets.to_dict()
        if data:
            return data
    except FileNotFoundError:
        pass
    for path in (ROOT / ".streamlit" / "secrets.toml", ROOT.parent / ".streamlit" / "secrets.toml"):
        data = _parse_toml(path)
        if data:
            return data
    return {}
