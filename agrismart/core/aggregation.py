"""Agrégations temporelles réutilisables (testées dans tests/test_aggregation.py)."""
from __future__ import annotations

import pandas as pd


def aggregate_consumption_by_period(
    data: pd.DataFrame, period: str, column: str = "totalLitres"
) -> pd.DataFrame:
    if period not in {"day", "week"}:
        raise ValueError("period must be 'day' or 'week'.")
    if not {"datetime", column} <= set(data.columns):
        raise ValueError(f"data must contain datetime and {column} columns.")

    frame = data[["datetime", column]].copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce", utc=True)
    frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["datetime", column])
    if frame.empty:
        return pd.DataFrame(columns=["Période", column])

    if period == "day":
        frame["Période"] = frame["datetime"].dt.floor("D")
    else:
        frame["Période"] = frame["datetime"].dt.tz_convert(None).dt.to_period("W").dt.start_time

    return (
        frame.groupby("Période", as_index=False)[column]
        .sum()
        .sort_values("Période")
        .reset_index(drop=True)
    )
