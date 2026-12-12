"""Sources temps réel : MQTT (push) et API REST (polling), fusionnées en un seul flux."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd

from .mqtt_client import (
    MQTTClientError,
    extract_irrigation_status,
    extract_sensor_metrics,
    start_mqtt,
)


class ApiError(RuntimeError):
    pass


def make_reading(data: dict, received_at: datetime, source: str) -> dict:
    return {
        "received_at": received_at,
        "source": source,
        **extract_sensor_metrics(data),
        "irrigation": extract_irrigation_status(data),
        "raw": data,
    }


def parse_api_payload(payload) -> dict:
    """Accepte un objet, une liste d'objets (dernier élément) ou {"data": {...}}."""
    if isinstance(payload, list):
        payload = payload[-1] if payload else None
    if isinstance(payload, dict) and isinstance(payload.get("data"), (dict, list)) and len(payload) <= 3:
        return parse_api_payload(payload["data"])
    if not isinstance(payload, dict):
        raise ApiError("La réponse de l'API doit être un objet JSON (ou une liste d'objets).")
    return payload


class ApiState:
    """Interroge un endpoint REST à intervalle régulier et garde un historique en mémoire."""

    def __init__(self, url: str, token: str = "", interval: float = 5.0, timeout: float = 5.0):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ApiError("L'URL de l'API doit commencer par http:// ou https://.")
        self.url, self.token = url, token
        self.interval, self.timeout = max(1.0, float(interval)), float(timeout)
        self.lock = threading.Lock()
        self.history: deque = deque(maxlen=2000)
        self.connected: bool | None = None
        self.error: str | None = None
        self._last_poll = 0.0

    def poll(self, force: bool = False) -> None:
        with self.lock:
            if not force and time.monotonic() - self._last_poll < self.interval:
                return
            self._last_poll = time.monotonic()
        import requests

        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            resp = requests.get(self.url, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = parse_api_payload(resp.json())
        except (requests.RequestException, ValueError, ApiError) as exc:
            with self.lock:
                self.connected, self.error = False, f"API injoignable ou invalide : {exc}"
            return
        with self.lock:
            self.connected, self.error = True, None
            self.history.append((datetime.now(timezone.utc), data))

    def snapshot(self) -> dict:
        with self.lock:
            return {"connected": self.connected, "error": self.error, "history": list(self.history)}


@dataclass
class SourceStatus:
    name: str
    configured: bool
    connected: bool | None = None
    error: str | None = None
    last_received: datetime | None = None
    detail: str = ""


@dataclass
class LiveSnapshot:
    sources: list = field(default_factory=list)
    latest: dict | None = None
    history: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def configured(self) -> bool:
        return any(s.configured for s in self.sources)

    @property
    def any_connected(self) -> bool:
        return any(s.connected for s in self.sources)

    def age_seconds(self) -> float | None:
        if not self.latest:
            return None
        return (datetime.now(timezone.utc) - self.latest["received_at"]).total_seconds()


class LiveHub:
    def __init__(self, mqtt_state=None, mqtt_error=None, mqtt_detail="", api: ApiState | None = None, api_error=None):
        self.mqtt_state, self.mqtt_error, self.mqtt_detail = mqtt_state, mqtt_error, mqtt_detail
        self.api, self.api_error = api, api_error

    def poll(self, force: bool = False) -> None:
        if self.api:
            self.api.poll(force=force)

    def snapshot(self) -> LiveSnapshot:
        sources, readings = [], []
        # MQTT
        if self.mqtt_state is not None:
            s = self.mqtt_state.snapshot()
            sources.append(SourceStatus("MQTT", True, s["connected"], s["error"], s["received_at"], self.mqtt_detail))
            readings += [make_reading(d, t, "MQTT") for t, d in s["history"]]
        else:
            sources.append(SourceStatus("MQTT", False, error=self.mqtt_error))
        # API REST
        if self.api is not None:
            s = self.api.snapshot()
            last = s["history"][-1][0] if s["history"] else None
            sources.append(SourceStatus("API REST", True, s["connected"], s["error"], last, self.api.url))
            readings += [make_reading(d, t, "API") for t, d in s["history"]]
        else:
            sources.append(SourceStatus("API REST", False, error=self.api_error))

        readings.sort(key=lambda r: r["received_at"])
        hist = pd.DataFrame([{k: v for k, v in r.items() if k != "raw"} for r in readings])
        if not hist.empty:
            hist["irrigation"] = hist["irrigation"].map(lambda v: float(v) if isinstance(v, bool) else float("nan"))
        return LiveSnapshot(sources=sources, latest=readings[-1] if readings else None, history=hist)


def build_hub(secrets: dict) -> LiveHub:
    """Construit le hub à partir des sections [mqtt] et [api] des secrets."""
    mqtt_state, mqtt_error, mqtt_detail = None, None, ""
    cfg = secrets.get("mqtt") or {}
    if cfg:
        missing = [k for k in ("host", "port", "topic") if not cfg.get(k)]
        if missing:
            mqtt_error = f"Configuration MQTT incomplète : {', '.join(missing)}."
        elif not isinstance(cfg.get("tls", False), bool):
            mqtt_error = "Le paramètre MQTT `tls` doit être true ou false."
        else:
            try:
                _, mqtt_state = start_mqtt(
                    cfg["host"], cfg["port"], cfg.get("username", ""), cfg.get("password", ""),
                    cfg["topic"], cfg.get("tls", False),
                )
                mqtt_detail = f"{cfg['host']}:{cfg['port']} · topic {cfg['topic']}"
            except (MQTTClientError, ValueError) as exc:
                mqtt_error = str(exc)

    api, api_error = None, None
    api_cfg = secrets.get("api") or {}
    if api_cfg:
        if not api_cfg.get("latest_url"):
            api_error = "Configuration API incomplète : `latest_url` manquant."
        else:
            try:
                api = ApiState(api_cfg["latest_url"], api_cfg.get("token", ""),
                               api_cfg.get("interval", 5), api_cfg.get("timeout", 5))
            except ApiError as exc:
                api_error = str(exc)
    return LiveHub(mqtt_state, mqtt_error, mqtt_detail, api, api_error)
