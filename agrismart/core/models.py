"""Chargement et inférence des modèles ML (classification, régression, clustering)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR, ROOT

CLF_FEATURES = ["temp", "hum", "moistureLevel", "pres", "hour", "hour_sin", "hour_cos"]
DEFAULT_WATER_FLOW = 2.5  # débit supposé quand la régression l'exige (hors capteur)
SUSPECT_KEYWORDS = ("cummul", "total", "litres", "target")
LEGACY_APP_DIR = ROOT.parent / "projet_ai-main"

_SEARCH = {
    "classification": [
        MODELS_DIR / "classification" / "best_classification_model.joblib",
        ROOT / "classification_results(watringstatut)" / "best_classification_model.joblib",
        ROOT.parent / "classification_results(watringstatut)" / "best_classification_model.joblib",
        LEGACY_APP_DIR / "classification_results(watringstatut)" / "best_classification_model.joblib",
    ],
    "regression": [
        MODELS_DIR / "regression" / "best_regression_model.joblib",
        ROOT / "regression_results(Water Consumption)" / "best_regression_model.joblib",
        ROOT / "regression_results" / "best_regression_model.joblib",
        LEGACY_APP_DIR / "regression_results(Water Consumption)" / "best_regression_model.joblib",
    ],
    "clustering": [
        MODELS_DIR / "clustering" / "clustering_model.joblib",
        ROOT / "clustering_model.joblib",
        LEGACY_APP_DIR / "clustering_model.joblib",
        LEGACY_APP_DIR / "Clustring" / "clustering_model.joblib",
    ],
}
_REPORT_DIRS = [
    MODELS_DIR / "regression",
    ROOT / "regression_results(Water Consumption)",
    ROOT / "regression_results",
    LEGACY_APP_DIR / "regression_results(Water Consumption)",
]


@dataclass
class ModelBundle:
    clf: object | None = None
    reg: object | None = None
    clu: object | None = None
    paths: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)


@dataclass
class Prediction:
    decision: int | None = None
    confidence: float = math.nan
    litres: float | None = None
    notes: list = field(default_factory=list)
    errors: list = field(default_factory=list)


def _is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(100).startswith(b"version https://git-lfs.github.com/spec/v1")


def load_models() -> ModelBundle:
    bundle = ModelBundle()
    for key, candidates in _SEARCH.items():
        bundle.paths[key] = None
        for path in candidates:
            if not path.is_file():
                continue
            if _is_lfs_pointer(path):
                bundle.issues.append(f"{key} : {path.name} est un pointeur Git LFS (lancer `git lfs pull`).")
                continue
            try:
                obj = joblib.load(path)
            except Exception as exc:  # fichier corrompu, version sklearn différente…
                bundle.issues.append(f"{key} : chargement impossible de {path.name} ({exc}).")
                continue
            setattr(bundle, {"classification": "clf", "regression": "reg", "clustering": "clu"}[key], obj)
            bundle.paths[key] = path
            break
    return bundle


def suspect_features(features: list[str]) -> list[str]:
    """Variables dont le nom évoque la cible ou un cumul : risque de fuite de données (data leakage)."""
    return [f for f in features if any(k in f.lower() for k in SUSPECT_KEYWORDS)]


def regression_features(reg) -> list[str]:
    return list(reg.get("features", [])) if isinstance(reg, dict) else []


def build_inputs(temp: float, hum: float, moisture: float, pres: float, hour: int) -> dict:
    return {
        "temp": temp, "hum": hum, "moistureLevel": moisture, "pres": pres,
        "hour": hour,
        "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
    }


def predict(bundle: ModelBundle, inputs: dict) -> Prediction:
    out = Prediction()
    clf = bundle.clf
    if clf is None:
        out.errors.append("Modèle de classification introuvable : aucune décision n'est affichée.")
        return out
    try:
        trained = list(getattr(clf, "feature_names_in_", []))
        if trained and trained != CLF_FEATURES:
            raise ValueError(f"le modèle attend {trained} au lieu de {CLF_FEATURES}")
        X = pd.DataFrame([inputs], columns=CLF_FEATURES)
        out.decision = int(clf.predict(X)[0])
        if hasattr(clf, "predict_proba"):
            out.confidence = float(np.max(clf.predict_proba(X)[0]) * 100)
    except Exception as exc:
        out.errors.append(f"Erreur du modèle de classification : {exc}")
        return out

    if out.decision == 0:
        out.litres = 0.0
        return out

    reg = bundle.reg
    if reg is None:
        out.errors.append("Modèle de régression introuvable : consommation non estimée.")
        return out
    try:
        if not isinstance(reg, dict) or reg.get("model") is None or not reg.get("features"):
            raise ValueError("format inattendu (dict avec 'model' et 'features' attendu)")
        feats = list(reg["features"])
        vals = {**inputs, "WateringStatus": out.decision, "waterFlow": DEFAULT_WATER_FLOW}
        missing = [f for f in feats if f not in vals]
        if missing:
            out.notes.append("Variables non fournies, fixées à 0 : " + ", ".join(missing))
        row = pd.DataFrame([{f: vals.get(f, 0) for f in feats}])
        out.litres = max(0.0, float(reg["model"].predict(row)[0]))
    except Exception as exc:
        out.errors.append(f"Estimation de consommation impossible : {exc}")
    return out


def regression_report() -> dict:
    """Métriques et graphiques d'entraînement de la régression, s'ils existent."""
    for d in _REPORT_DIRS:
        summary = d / "resume_regression.json"
        if summary.is_file():
            info: dict = {"dir": d, "summary": json.loads(summary.read_text(encoding="utf-8"))}
            comp = d / "resultats_regression.csv"
            info["comparison"] = pd.read_csv(comp) if comp.is_file() else None
            info["images"] = [d / n for n in ("comparaison_modeles_r2.png", "reel_vs_predit.png", "distribution_erreurs.png") if (d / n).is_file()]
            return info
    return {}
