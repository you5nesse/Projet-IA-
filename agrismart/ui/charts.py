"""Graphiques Plotly au style homogène."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.config import PALETTE, SENSORS
from core.data import resample_for_plot


def style_fig(fig, height: int = 380):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=55, b=10),
        font=dict(family="DM Sans, sans-serif", color="#27443a"), title_font_size=15,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE, legend_title_text="",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e8efeb")
    return fig


def label(col: str) -> str:
    return SENSORS.get(col, (col,))[0]


def multi_line(df: pd.DataFrame, columns: list[str], title: str, height: int = 400, max_points: int = 1500):
    d = resample_for_plot(df, columns, max_points)
    long = d.melt("datetime", var_name="col", value_name="Valeur")
    long["Indicateur"] = long["col"].map(label)
    colors = {label(c): SENSORS[c][2] for c in columns if c in SENSORS}
    fig = px.line(long, x="datetime", y="Valeur", color="Indicateur", title=title, color_discrete_map=colors)
    fig.update_layout(hovermode="x unified")
    return style_fig(fig, height)


def temp_hum(df: pd.DataFrame, height: int = 380):
    d = resample_for_plot(df, ["temp", "hum"], 1500)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=d["datetime"], y=d["temp"], name="Température (°C)", line=dict(color="#e8833a", width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=d["datetime"], y=d["hum"], name="Humidité (%)", line=dict(color="#38a3d8", width=2)), secondary_y=True)
    fig.update_yaxes(title_text="°C", secondary_y=False)
    fig.update_yaxes(title_text="%", secondary_y=True, showgrid=False)
    fig.update_layout(title="Température et humidité de l'air", hovermode="x unified")
    return style_fig(fig, height)
