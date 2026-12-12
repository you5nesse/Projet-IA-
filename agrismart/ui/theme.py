"""Thème : feuille de style globale + fond météo dynamique."""
from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

_CSS = Path(__file__).with_name("style.css")


@st.cache_data
def _b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def apply_theme() -> None:
    st.markdown(f"<style>{_CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def apply_weather_background(image: Path | None, fallback_gradient: str) -> None:
    if image is not None and image.exists():
        mime = "jpeg" if image.suffix.lower() in (".jpg", ".jpeg") else image.suffix.lstrip(".").lower()
        img = f'url("data:image/{mime};base64,{_b64(str(image))}")'
    else:
        img = fallback_gradient
    st.markdown(
        f"""<style>
        :root {{ --meteo-img: {img}; }}
        .stApp {{
            background-image: linear-gradient(rgba(16,43,37,0.25), rgba(16,43,37,0.25)), var(--meteo-img) !important;
            background-size: cover !important; background-position: center !important;
            background-attachment: fixed !important; transition: background-image .5s ease-in-out;
        }}
        </style>""",
        unsafe_allow_html=True,
    )
