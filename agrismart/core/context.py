"""Contexte partagé par toutes les pages : données, modèles, flux temps réel, état courant."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd
import streamlit as st

from . import data as D
from .config import THRESHOLDS, read_secrets
from .live import LiveHub, build_hub
from .models import ModelBundle, load_models
from .weather import Weather, detect_condition


@st.cache_resource(show_spinner="Chargement du dataset…")
def cached_dataset(path: str, mtime: float):
    # cache_resource (et non cache_data) : le DataFrame n'est pas copié à chaque rerun. Il doit rester en lecture seule.
    return D.read_dataset(__import__("pathlib").Path(path))


@st.cache_resource(show_spinner="Chargement des modèles…")
def cached_models() -> ModelBundle:
    return load_models()


@st.cache_resource
def cached_hub() -> LiveHub:
    return build_hub(read_secrets())


@dataclass
class CurrentState:
    values: dict
    irrigation: bool | None
    source: str
    kind: str  # "live" | "dataset"
    age_seconds: float | None = None
    timestamp: datetime | None = None


@dataclass
class Context:
    df_all: pd.DataFrame
    df: pd.DataFrame
    dataset: D.DatasetInfo
    dropped_dates: int
    models: ModelBundle
    hub: LiveHub
    period: tuple
    pres_ref: float
    state: CurrentState | None = None
    weather: Weather | None = None
    secrets: dict = field(default_factory=dict)


def load_dataset_bundle():
    """Dataset importé par l'utilisateur (session) ou dataset détecté sur disque."""
    up = st.session_state.get("uploaded_dataset")
    if up is not None:
        df, dropped = up["df"], up["dropped"]
        return df, D.DatasetInfo(None, up["name"], is_upload=True), dropped
    info = D.find_dataset()
    if info.path is None:
        return pd.DataFrame(), info, 0
    df, dropped = cached_dataset(str(info.path), info.path.stat().st_mtime)
    return df, info, dropped


def compute_state(df_all: pd.DataFrame, hub: LiveHub, pres_ref: float) -> CurrentState:
    snap = hub.snapshot()
    age = snap.age_seconds()
    fresh = snap.latest is not None and age is not None and age <= THRESHOLDS.stale_after_s
    last = df_all.iloc[-1] if not df_all.empty else None

    def ds(col, default):
        if last is None:
            return default
        v = pd.to_numeric(last.get(col), errors="coerce")
        return float(v) if pd.notna(v) else default

    if fresh:
        r = snap.latest
        values = {
            "temp": r.get("temp", ds("temp", 24.0)),
            "hum": r.get("hum", ds("hum", 45.0)),
            "moistureLevel": r.get("moistureLevel"),
            "pres": r.get("pres", ds("pres", pres_ref)),
        }
        return CurrentState(values, r.get("irrigation"), f"Temps réel · {r['source']}", "live", age, r["received_at"])

    values = {
        "temp": ds("temp", 24.0), "hum": ds("hum", 45.0),
        "moistureLevel": ds("moistureLevel", None), "pres": ds("pres", pres_ref),
    }
    irrigation, ts, src = None, None, "Dataset"
    if last is not None:
        ws = pd.to_numeric(last.get("WateringStatus"), errors="coerce")
        irrigation = bool(ws) if pd.notna(ws) and ws in (0, 1) else None
        ts = last.get("datetime")
        src = f"Dernière mesure du dataset ({ts:%d/%m/%Y %H:%M})" if pd.notna(ts) else "Dataset"
    return CurrentState(values, irrigation, src, "dataset", None, ts)


def build_context(period: tuple[date | None, date | None], df_all, info, dropped) -> Context:
    pres = pd.to_numeric(df_all["pres"], errors="coerce").dropna() if "pres" in df_all.columns else pd.Series(dtype=float)
    pres_ref = float(pres.median()) if len(pres) else 1013.0
    hub = cached_hub()
    hub.poll()
    ctx = Context(
        df_all=df_all, df=D.filter_period(df_all, *period), dataset=info, dropped_dates=dropped,
        models=cached_models(), hub=hub, period=period, pres_ref=pres_ref, secrets=read_secrets(),
    )
    ctx.state = compute_state(df_all, hub, pres_ref)
    v = ctx.state.values
    ctx.weather = Weather(
        label=detect_condition(v["temp"], v["hum"], v["pres"], pres_ref),
        temp=v["temp"], hum=v["hum"], pres=v["pres"], soil=v.get("moistureLevel"),
        source=ctx.state.source, kind=ctx.state.kind,
    )
    return ctx
