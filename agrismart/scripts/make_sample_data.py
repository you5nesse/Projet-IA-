"""Génère data/sample_dataset.csv : jeu d'exemple réaliste pour tester le dashboard sans vos données.

    python scripts/make_sample_data.py [--days 120]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(days: int = 120, step_min: int = 15, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=days * 24 * 60 // step_min, freq=f"{step_min}min")
    hour = idx.hour + idx.minute / 60
    season = np.linspace(0, 1, len(idx))
    temp = 18 + 8 * season + 7 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.8, len(idx))
    hum = np.clip(55 - 1.4 * (temp - 18) + rng.normal(0, 4, len(idx)), 15, 95)
    pres = 965 + 3 * np.sin(np.arange(len(idx)) / 900) + rng.normal(0, 0.6, len(idx))

    soil = np.empty(len(idx)); status = np.zeros(len(idx), dtype=int)
    litres = np.zeros(len(idx)); flow = np.zeros(len(idx))
    s, on = 45.0, False
    for i in range(len(idx)):
        s -= 0.05 + 0.004 * max(temp[i] - 15, 0)          # séchage
        if s < 28:
            on = True
        if on:
            flow[i] = 2.5 + rng.normal(0, 0.1)
            litres[i] = flow[i] * step_min / 60
            s += 0.9
            if s > 55:
                on = False
        soil[i] = s + rng.normal(0, 0.3)
        status[i] = int(on)
    return pd.DataFrame({
        "datetime": idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "messageType": "irrData",
        "temp": temp.round(2), "hum": hum.round(1), "moistureLevel": np.clip(soil, 0, 100).round(1),
        "WateringStatus": status, "pres": pres.round(1), "waterFlow": flow.round(2),
        "totalLitres": litres.round(3),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    args = ap.parse_args()
    out = Path(__file__).resolve().parents[1] / "data" / "sample_dataset.csv"
    out.parent.mkdir(exist_ok=True)
    df = generate(args.days)
    df.to_csv(out, index=False)
    print(f"{len(df)} lignes écrites dans {out}")
