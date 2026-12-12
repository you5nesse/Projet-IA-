from datetime import date

import numpy as np
import pandas as pd
import pytest

from core import data as D
from core.alerts import evaluate_alerts
from core.live import ApiError, ApiState, LiveHub, make_reading, parse_api_payload
from core.mqtt_client import MQTTState
from core.models import ModelBundle, build_inputs, predict, suspect_features
from core.weather import detect_condition


def _df(n=200):
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"datetime": idx.astype(str), "temp": np.linspace(10, 30, n), "hum": 50.0,
                         "moistureLevel": 40.0, "totalLitres": 1.0, "WateringStatus": [0, 1] * (n // 2)})


def test_prepare_drops_invalid_dates_and_sorts():
    raw = _df(10)
    raw.loc[3, "datetime"] = "n/a"
    out, dropped = D.prepare(raw.iloc[::-1])
    assert dropped == 1 and out["datetime"].is_monotonic_increasing and len(out) == 9


def test_filter_period_inclusive():
    df, _ = D.prepare(_df(100))
    sub = D.filter_period(df, date(2026, 1, 2), date(2026, 1, 2))
    assert len(sub) == 24 and sub["datetime"].dt.day.eq(2).all()


def test_find_dataset_skips_git_lfs_pointer_and_uses_sample(tmp_path, monkeypatch):
    pointer = tmp_path / "dataset_cleaned.csv"
    pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\n")
    sample = tmp_path / "sample_dataset.csv"
    sample.write_text("datetime,temp\n2026-01-01,20\n", encoding="utf-8")
    monkeypatch.setattr(D, "dataset_candidates", lambda: [pointer])
    monkeypatch.setattr(D, "DATA_DIR", tmp_path)

    info = D.find_dataset()

    assert info.path == sample and info.is_sample


def test_resample_limits_points():
    df, _ = D.prepare(_df(5000))
    assert len(D.resample_for_plot(df, ["temp"], 300)) <= 400


def test_cumulative_detection_and_diff():
    df, _ = D.prepare(_df(50))
    df["totalLitres"] = np.arange(50) * 2.0
    cons, mode = D.consumption_series(df)
    assert mode == "cumulative" and cons["totalLitres"].iloc[1:].eq(2.0).all()
    df["totalLitres"] = [0.0, 1.0] * 25
    assert D.consumption_series(df)[1] == "per_measure"


def test_alerts_rules():
    a = evaluate_alerts({"moistureLevel": 10, "temp": 40}, irrigation=False)
    assert [x.level for x in a][0] == "danger" and any("chaleur" in x.title.lower() for x in a)
    assert evaluate_alerts({"moistureLevel": 70}, irrigation=True)[0].title.startswith("Irrigation active")
    assert evaluate_alerts({"moistureLevel": 40, "temp": 22, "hum": 50})[0].level == "ok"
    assert evaluate_alerts({}, age_seconds=900)[0].title.startswith("Données temps réel périmées")


def test_weather_detection():
    assert detect_condition(25, 40, 965, 965) == "Ensoleillé"
    assert detect_condition(15, 80, 955, 965) == "Pluvieux"
    assert detect_condition(0, 80, 965, 965) == "Neigeux"


def test_suspect_features():
    assert suspect_features(["temp", "cummulatedLetters", "target"]) == ["cummulatedLetters", "target"]


def test_parse_api_payload_variants():
    assert parse_api_payload({"temp": 1}) == {"temp": 1}
    assert parse_api_payload([{"a": 1}, {"temp": 2}]) == {"temp": 2}
    assert parse_api_payload({"data": {"temp": 3}}) == {"temp": 3}
    with pytest.raises(ApiError):
        parse_api_payload("oops")


def test_api_url_validation():
    with pytest.raises(ApiError):
        ApiState("ftp://x")


def test_hub_snapshot_merges_readings():
    api = ApiState("http://localhost:1/latest")
    from datetime import datetime, timezone
    api.history.append((datetime.now(timezone.utc), {"temp": 20, "hum": 50, "moistureLevel": 33, "WateringStatus": 1}))
    snap = LiveHub(api=api).snapshot()
    assert snap.latest["moistureLevel"] == 33 and snap.latest["irrigation"] is True
    assert len(snap.history) == 1 and snap.configured


def test_hub_snapshot_merges_mqtt_history():
    state = MQTTState()
    received_at = pd.Timestamp("2026-01-01T00:00:00Z").to_pydatetime()
    data = {"temp": 20, "hum": 50, "moistureLevel": 33, "WateringStatus": 1}
    state.connected = True
    state.received_at = received_at
    state.history.append((received_at, data))

    snap = LiveHub(mqtt_state=state).snapshot()

    assert snap.latest["source"] == "MQTT"
    assert snap.latest["moistureLevel"] == 33
    assert len(snap.history) == 1


def test_predict_without_models_reports_errors():
    p = predict(ModelBundle(), build_inputs(25, 40, 20, 965, 14))
    assert p.decision is None and p.errors


def test_predict_with_dummy_models():
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from core.models import CLF_FEATURES
    X = pd.DataFrame([[0] * 7, [1] * 7], columns=CLF_FEATURES)
    clf = DummyClassifier(strategy="constant", constant=1).fit(X, [0, 1])
    clf.feature_names_in_ = np.array(CLF_FEATURES)
    reg_X = pd.DataFrame({"temp": [1, 2], "cummulatedLetters": [0, 1]})
    reg = {"model": DummyRegressor(strategy="constant", constant=4.2).fit(reg_X, [1, 2]), "features": ["temp", "cummulatedLetters"]}
    p = predict(ModelBundle(clf=clf, reg=reg), build_inputs(25, 40, 20, 965, 14))
    assert p.decision == 1 and p.litres == pytest.approx(4.2) and "cummulatedLetters" in p.notes[0]
