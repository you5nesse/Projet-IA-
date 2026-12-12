"""Capteurs & historique : séries temporelles, distributions, corrélations, statistiques."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from core.config import PALETTE, SENSORS
from ui.charts import label, multi_line, style_fig, temp_hum
from ui.components import section


def render(ctx):
    df = ctx.df
    if df.empty:
        st.info("Aucune mesure sur la période sélectionnée.")
        return
    avail = [c for c in SENSORS if c in df.columns]
    t_hist, t_dist, t_corr, t_stats = st.tabs(["Historique", "Distribution", "Corrélations", "Statistiques"])

    with t_hist:
        sel = st.multiselect("Indicateurs", avail, default=avail[:3], format_func=label, key="sens_hist")
        if sel and "datetime" in df.columns:
            st.plotly_chart(multi_line(df, sel, "Évolution temporelle des capteurs", 440), width="stretch")
        else:
            st.info("Sélectionnez au moins un indicateur.")
        if {"temp", "hum"} <= set(df.columns):
            st.plotly_chart(temp_hum(df), width="stretch")

    with t_dist:
        sel = st.multiselect("Capteurs", avail, default=avail[:3], format_func=label, key="sens_dist")
        if sel:
            sample = df[sel].sample(min(len(df), 50_000), random_state=0)
            long = sample.melt(var_name="col", value_name="Valeur").dropna()
            long["Capteur"] = long["col"].map(label)
            fig = px.histogram(long, x="Valeur", facet_col="Capteur", facet_col_wrap=2, color="Capteur",
                               color_discrete_sequence=PALETTE, nbins=30, title="Distribution des mesures")
            fig.update_xaxes(matches=None)
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, max(320, 240 * ((len(sel) + 1) // 2))), width="stretch")

    with t_corr:
        num = df[avail].dropna(how="all", axis=1)
        if num.shape[1] >= 2:
            corr = num.corr().rename(index=label, columns=label)
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            title="Corrélations entre capteurs")
            st.plotly_chart(style_fig(fig, 460), width="stretch")
            st.caption("Une corrélation n'implique pas une causalité ; elle aide surtout à repérer les variables redondantes.")
        else:
            st.info("Au moins deux capteurs numériques sont nécessaires.")

    with t_stats:
        stats = df[avail].describe().T.rename(index=label).round(2)
        st.dataframe(stats, width="stretch")
        st.caption(f"Période couverte : {df['datetime'].min():%d/%m/%Y %H:%M} — {df['datetime'].max():%d/%m/%Y %H:%M}")
        if len(df) <= 300_000:
            st.download_button("Télécharger la période (CSV)", df.to_csv(index=False).encode("utf-8"),
                               file_name="agrismart_periode.csv", mime="text/csv")
        else:
            st.caption("Export désactivé au-delà de 300 000 lignes : réduisez la période.")
