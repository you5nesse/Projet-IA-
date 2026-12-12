"""Couche dataset : découverte, nettoyage léger, filtrage, ré-échantillonnage, qualité.

Aucune dépendance à Streamlit ici : tout est testable en pur pandas.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, NUMERIC_COLUMNS, ROOT


@dataclass(frozen=True)
class DatasetInfo:
    path: Path | None
    name: str
    is_sample: bool = False
    is_upload: bool = False


def dataset_candidates() -> list[Path]:
    paths: list[Path] = []
    env = os.environ.get("AGRISMART_DATA")
    if env:
        paths.append(Path(env))
    for base in (DATA_DIR, ROOT, ROOT.parent / "dataset"):
        paths += [base / "dataset_cleaned.csv", base / "feature_engineered.csv"]
    export_dir = ROOT.parent / "dataset"
    if export_dir.is_dir():
        paths += sorted(export_dir.glob("export_*.csv"))
    return paths


def _is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as dataset_file:
        return dataset_file.read(100).startswith(b"version https://git-lfs.github.com/spec/v1")


def find_dataset() -> DatasetInfo:
    for p in dataset_candidates():
        if p.is_file():
            if _is_lfs_pointer(p):
                continue
            return DatasetInfo(p, p.name)
    sample = DATA_DIR / "sample_dataset.csv"
    if sample.is_file():
        return DatasetInfo(sample, sample.name, is_sample=True)
    return DatasetInfo(None, "aucun dataset")


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Types propres + tri chronologique. Retourne (df, nb de lignes sans date valide supprimées)."""
    df = df.copy()
    dropped = 0
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "WateringStatus" in df.columns:
        ws = pd.to_numeric(df["WateringStatus"], errors="coerce")
        if ws.notna().mean() > 0.9:
            df["WateringStatus"] = ws
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
        before = len(df)
        df = df.dropna(subset=["datetime"]).sort_values("datetime", kind="stable")
        dropped = before - len(df)
    return df.reset_index(drop=True), dropped


def read_dataset(path: Path) -> tuple[pd.DataFrame, int]:
    return prepare(pd.read_csv(path))


def filter_period(df: pd.DataFrame, start: date | None, end: date | None) -> pd.DataFrame:
    """Filtre [start, end] inclus. `df` doit être trié par datetime (garanti par prepare)."""
    if df.empty or "datetime" not in df.columns or start is None or end is None:
        return df
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    i0 = df["datetime"].searchsorted(t0, side="left")
    i1 = df["datetime"].searchsorted(t1, side="left")
    return df.iloc[i0:i1]


def resample_for_plot(df: pd.DataFrame, columns: list[str], max_points: int = 1500) -> pd.DataFrame:
    """Moyenne par fenêtre de temps pour limiter le nombre de points sans perdre la forme du signal."""
    cols = [c for c in columns if c in df.columns]
    if df.empty or "datetime" not in df.columns or not cols:
        return pd.DataFrame(columns=["datetime", *cols])
    d = df[["datetime", *cols]].set_index("datetime")
    if len(d) <= max_points:
        return d.reset_index()
    step = (d.index[-1] - d.index[0]) / max_points
    rule = max(step, pd.Timedelta(minutes=1)).ceil("min")
    return d.resample(rule).mean().dropna(how="all").reset_index()


def is_cumulative(series: pd.Series) -> bool:
    """Vrai si la série ressemble à un compteur cumulatif (quasi jamais décroissant)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 10:
        return False
    diff = s.diff().dropna()
    return bool((diff >= 0).mean() >= 0.98 and s.iloc[-1] > s.iloc[0])


def consumption_series(df: pd.DataFrame, column: str = "totalLitres") -> tuple[pd.DataFrame, str]:
    """Retourne (df[datetime, totalLitres], mode) où mode = 'cumulative' | 'per_measure' | 'missing'.

    Si la colonne est un compteur cumulatif, on la différencie pour obtenir la consommation réelle.
    """
    if column not in df.columns or "datetime" not in df.columns:
        return pd.DataFrame(columns=["datetime", column]), "missing"
    out = df[["datetime", column]].dropna().copy()
    if is_cumulative(out[column]):
        out[column] = out[column].diff().clip(lower=0)
        return out.dropna().reset_index(drop=True), "cumulative"
    return out.reset_index(drop=True), "per_measure"


def irrigation_label(series: pd.Series) -> pd.Series:
    """0/1 -> 'Arrêt'/'Marche' ; autres valeurs conservées en texte."""
    def lab(v):
        if pd.isna(v):
            return "Inconnu"
        try:
            f = float(v)
        except (TypeError, ValueError):
            return str(v)
        return {0.0: "Arrêt", 1.0: "Marche"}.get(f, str(v))

    return series.map(lab)


def quality_report(df: pd.DataFrame, dropped_dates: int = 0) -> dict:
    report: dict = {"rows": int(len(df)), "dropped_dates": int(dropped_dates)}
    if df.empty:
        return report
    if "datetime" in df.columns:
        report["start"], report["end"] = df["datetime"].min(), df["datetime"].max()
        report["duplicates"] = int(df.duplicated(subset=["datetime"]).sum())
        gaps = df["datetime"].diff().dropna()
        if len(gaps):
            med = gaps.median()
            report["median_step"] = med
            report["max_gap"] = gaps.max()
    cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    report["missing_pct"] = {c: float(df[c].isna().mean() * 100) for c in cols}
    report["columns"] = list(df.columns)
    return report


def last_value(df: pd.DataFrame, column: str, default=np.nan):
    if column not in df.columns:
        return default
    s = df[column].dropna()
    return s.iloc[-1] if len(s) else default
