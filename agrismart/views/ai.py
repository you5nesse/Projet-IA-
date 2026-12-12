"""Intelligence artificielle : simulateur de décision, performance et fiabilité des modèles."""
from __future__ import annotations

import streamlit as st

from core.models import build_inputs, predict, regression_features, regression_report, suspect_features
from ui.components import confidence_card, decision_card, fmt, html, icon, section, water_card


def _fill_from_state(ctx):
    v = ctx.state.values
    st.session_state.sim_temp = float(v["temp"])
    st.session_state.sim_hum = float(v["hum"])
    st.session_state.sim_moisture = float(v["moistureLevel"]) if v.get("moistureLevel") is not None else 24.0
    st.session_state.sim_pres = float(v["pres"])


def render(ctx):
    t_sim, t_perf = st.tabs(["Simulateur de décision", "Performance et fiabilité"])
    with t_sim:
        _simulator(ctx)
    with t_perf:
        _performance(ctx)


def _simulator(ctx):
    v, lo, hi = ctx.state.values, ctx.pres_ref - 15, ctx.pres_ref + 15
    st.session_state.setdefault("sim_temp", float(v["temp"]))
    st.session_state.setdefault("sim_hum", float(v["hum"]))
    st.session_state.setdefault("sim_moisture", float(v["moistureLevel"]) if v.get("moistureLevel") is not None else 24.0)
    st.session_state.setdefault("sim_pres", float(v["pres"]))
    st.session_state.setdefault("sim_hour", 14)
    st.session_state.sim_pres = min(max(st.session_state.sim_pres, lo), hi)

    top = st.columns([3, 1])
    top[0].write("Ajustez les capteurs : la décision d'irrigation et la consommation estimée se mettent à jour.")
    top[1].button("Utiliser les mesures actuelles", on_click=_fill_from_state, args=(ctx,), width="stretch")

    a, b, c, d = st.columns(4)
    temp = a.slider("Température (°C)", -10.0, 50.0, step=0.5, key="sim_temp")
    hum = b.slider("Humidité de l'air (%)", 5.0, 100.0, step=1.0, key="sim_hum")
    moisture = c.slider("Humidité du sol (%)", 0.0, 100.0, step=1.0, key="sim_moisture")
    pres = d.slider("Pression (hPa)", float(lo), float(hi), step=0.5, key="sim_pres")
    hour = st.slider("Heure", 0, 23, key="sim_hour")

    pred = predict(ctx.models, build_inputs(temp, hum, moisture, pres, hour))

    k1, k2, k3 = st.columns(3)
    with k1:
        if pred.decision is None:
            decision_card("ATTENTION", "Modèle indisponible")
        else:
            decision_card("ON" if pred.decision == 1 else "ARRET", "Classification • modèle chargé")
    with k2:
        confidence_card(pred.confidence)
    with k3:
        if pred.litres is not None:
            water_card(fmt(pred.litres, "L"), "Irrigation à l'arrêt" if pred.decision == 0 else "Estimation du modèle de régression")
        else:
            water_card("Non disponible", "Modèle de régression indisponible ou en erreur")

    for msg in pred.errors:
        st.warning(msg)
    for msg in pred.notes:
        st.caption(msg)
    if pred.decision == 1:
        html('<div class="status-warn">Le modèle indique un besoin d\'irrigation. Vérifier les conditions réelles avant toute action.</div>')
    elif pred.decision == 0:
        html('<div class="status-good">Le modèle ne recommande pas d\'activer l\'irrigation dans ce scénario.</div>')

    section("Profil du sol (règle simple)")
    label, desc, cls, ico = (
        ("Sec", "Humidité du sol inférieure à 30 %", "pf-arid", "sun") if moisture < 30
        else ("Humide", "Humidité du sol supérieure à 60 %", "pf-humid", "droplet") if moisture > 60
        else ("Équilibré", "Humidité du sol entre 30 % et 60 %", "pf-mod", "leaf")
    )
    html(f'<div class="profile {cls}"><div class="ic">{icon(ico, 30)}</div><div><div class="dec-label">Profil estimé</div>'
         f'<div class="dec-value">{label}</div><div class="dec-note">{desc} • valeur : {moisture:.0f} %</div></div></div>')


def _performance(ctx):
    report = regression_report()
    section("Régression : consommation d'eau")
    if not report:
        st.info("Aucun rapport d'entraînement trouvé dans `models/regression/` (resume_regression.json).")
    else:
        summ, m = report["summary"], report["summary"]["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Meilleur modèle", summ["best_model"])
        c2.metric("R²", f"{m['R2']:.4f}")
        c3.metric("RMSE", f"{m['RMSE']:.3f}")
        c4.metric("MAE", f"{m['MAE']:.4f}")
        if report["comparison"] is not None:
            st.dataframe(report["comparison"].round(4), width="stretch", hide_index=True)
        imgs = report["images"]
        if imgs:
            for col, img in zip(st.columns(len(imgs)), imgs):
                col.image(str(img), width="stretch")

        feats = summ.get("features") or regression_features(ctx.models.reg)
        sus = suspect_features(feats)
        if sus:
            st.warning(
                "**Risque de fuite de données (data leakage).** Le modèle de régression utilise "
                f"{', '.join(f'`{s}`' for s in sus)}, des variables qui contiennent ou dérivent de la cible `{summ['target']}`. "
                f"Un R² de {m['R2']:.3f} contre ≈ 0 pour la régression linéaire est typique de ce problème : "
                "à valider en ré-entraînant sans ces colonnes, avec un découpage chronologique (train = passé, test = futur)."
            )

    section("Fichiers de modèles")
    for key, path in ctx.models.paths.items():
        st.write(f"{'✅' if path else '⚪'} **{key}** — `{path.name if path else 'non trouvé'}`")
    for issue in ctx.models.issues:
        st.warning(issue)
