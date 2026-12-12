import json
import math
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st


class MQTTClientError(RuntimeError):
    pass


class MQTTPayloadError(ValueError):
    pass


def read_mqtt_config(path: Path) -> dict:
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError as exc:
            raise MQTTClientError(
                "La lecture de secrets.toml nécessite tomli avec Python 3.10."
            ) from exc

    try:
        with path.open("rb") as config_file:
            config = tomllib.load(config_file)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as exc:
        raise MQTTClientError("Le fichier .streamlit/secrets.toml n'est pas un TOML valide.") from exc

    mqtt_config = config.get("mqtt", {})
    if not isinstance(mqtt_config, dict):
        raise MQTTClientError("La section [mqtt] de secrets.toml doit être une table TOML.")
    return mqtt_config


class MQTTState:
    def __init__(self):
        self.lock = threading.Lock()
        self.connected = False
        self.latest_data = None
        self.received_at = None
        self.error = None
        self.history = deque(maxlen=2000)

    def snapshot(self):
        with self.lock:
            return {
                "connected": self.connected,
                "data": self.latest_data,
                "received_at": self.received_at,
                "error": self.error,
                "history": list(self.history),
            }


def decode_mqtt_payload(payload: bytes) -> dict:
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MQTTPayloadError("Le message reçu n'est pas un JSON UTF-8 valide.") from exc

    if not isinstance(data, dict):
        raise MQTTPayloadError("Le message MQTT doit être un objet JSON.")
    return data


def extract_sensor_metrics(data: dict) -> dict:
    paths = {
        "temp": (
            "temp",
            "temperature",
            "ambientData.temperature",
            "ambiantData.temperature",
        ),
        "hum": (
            "hum",
            "humidity",
            "ambientData.humidity",
            "ambiantData.humidity",
        ),
        "pres": ("pres", "pressure", "ambientData.pressure", "ambiantData.pressure"),
        "waterFlow": ("waterFlow", "flow", "flowRate", "irrigationData.waterFlow"),
        "moistureLevel": (
            "moistureLevel",
            "soilMoisture",
            "soilData.moistureLevel",
            "soilData.moisture",
            "soilData.humidity",
        ),
    }
    metrics = {}
    for metric, candidates in paths.items():
        for path in candidates:
            value = data
            for key in path.split("."):
                if not isinstance(value, dict) or key not in value:
                    value = None
                    break
                value = value[key]

            if isinstance(value, bool) or value is None:
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric_value):
                metrics[metric] = numeric_value
                break
    return metrics


def extract_irrigation_status(data: dict) -> bool | None:
    paths = (
        "WateringStatus",
        "wateringStatus",
        "watering_status",
        "irrigationStatus",
        "irrigation_status",
        "irrigation",
        "irrigation.status",
        "irrigation.state",
        "irrigationData.status",
        "irrigationData.state",
        "irrigationData.isOn",
        "wateringData.status",
        "wateringData.state",
        "pumpStatus",
        "pump_status",
        "pump",
        "isIrrigating",
        "is_irrigating",
        "isWatering",
        "irrigationOn",
        "valveStatus",
        "actuatorData.irrigation",
        "actuatorData.pumpStatus",
        "soilData.WateringStatus",
        "soilData.irrigationStatus",
    )
    on_values = {"1", "on", "true", "active", "activated", "enabled", "marche", "en marche", "open", "ouvert"}
    off_values = {"0", "off", "false", "inactive", "deactivated", "disabled", "arrêt", "arret", "fermé", "ferme", "closed"}

    for path in paths:
        value = data
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value:
                value = None
                break
            value = value[key]

        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in on_values:
                return True
            if normalized in off_values:
                return False
    return None


@st.cache_resource(show_spinner=False)
def _start_mqtt(host, port, username, password, topic, use_tls):
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise MQTTClientError(
            "La bibliothèque MQTT est absente. Installez-la avec `pip install paho-mqtt`."
        ) from exc

    state = MQTTState()
    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)

    if username:
        client.username_pw_set(username, password)

    if use_tls:
        client.tls_set()

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code != 0:
            with state.lock:
                state.connected = False
                state.error = f"Connexion refusée par le broker : {reason_code}."
            return

        with state.lock:
            state.connected = True
            state.error = None

        result, _ = client.subscribe(topic)
        if result != mqtt.MQTT_ERR_SUCCESS:
            with state.lock:
                state.error = f"Impossible de s'abonner au topic {topic}."

    def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
        with state.lock:
            state.connected = False
            if reason_code != 0:
                state.error = f"Connexion MQTT interrompue : {reason_code}."

    def on_message(client, userdata, message):
        try:
            data = decode_mqtt_payload(message.payload)
        except MQTTPayloadError as exc:
            with state.lock:
                state.error = str(exc)
            return

        with state.lock:
            state.latest_data = data
            state.received_at = datetime.now(timezone.utc)
            state.history.append((state.received_at, data))
            state.error = None

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    try:
        client.connect(host, port, keepalive=60)
        client.loop_start()
    except (mqtt.MQTTException, OSError, RuntimeError) as exc:
        raise MQTTClientError(f"Connexion au broker MQTT impossible : {exc}") from exc

    return client, state


def start_mqtt(host, port, username, password, topic, use_tls=False):
    host = str(host).strip()
    topic = str(topic).strip()
    try:
        port = int(port)
    except (TypeError, ValueError) as exc:
        raise ValueError("Le port MQTT doit être un nombre entier.") from exc

    if not host or not topic:
        raise ValueError("L'hôte et le topic MQTT doivent être renseignés.")
    if not 1 <= port <= 65535:
        raise ValueError("Le port MQTT doit être compris entre 1 et 65535.")
    if username and not password:
        raise ValueError("Le mot de passe MQTT est requis avec un nom d'utilisateur.")

    return _start_mqtt(host, port, username, password, topic, bool(use_tls))
