import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from core.mqtt_client import (
    MQTTPayloadError,
    decode_mqtt_payload,
    extract_irrigation_status,
    extract_sensor_metrics,
    read_mqtt_config,
    start_mqtt,
)


class DecodeMqttPayloadTests(unittest.TestCase):
    def test_decodes_json_object(self):
        self.assertEqual(
            decode_mqtt_payload(b'{"temp": 28.5, "hum": 45.2}'),
            {"temp": 28.5, "hum": 45.2},
        )

    def test_extracts_metrics_from_nested_sensor_payload(self):
        payload = {
            "time": "2026-12-12T12:25:29.979Z",
            "soilData": {"humidity": 26, "temperature": 12.6},
            "ambiantData": {"humidity": 39.53223, "temperature": 16.36373},
        }

        self.assertEqual(
            extract_sensor_metrics(payload),
            {"temp": 16.36373, "hum": 39.53223, "moistureLevel": 26.0},
        )

    def test_keeps_support_for_flat_sensor_payload(self):
        self.assertEqual(
            extract_sensor_metrics(
                {"temp": 28.5, "hum": "45.2", "moistureLevel": 32}
            ),
            {"temp": 28.5, "hum": 45.2, "moistureLevel": 32.0},
        )

    def test_extracts_irrigation_state_from_common_values(self):
        self.assertIs(extract_irrigation_status({"WateringStatus": 1}), True)
        self.assertIs(extract_irrigation_status({"irrigation": "OFF"}), False)
        self.assertIs(
            extract_irrigation_status({"irrigationData": {"status": "active"}}),
            True,
        )

    def test_does_not_infer_irrigation_state_from_unknown_values(self):
        self.assertIsNone(extract_irrigation_status({"WateringStatus": 251}))
        self.assertIsNone(extract_irrigation_status({"soilData": {"humidity": 26}}))

    def test_rejects_invalid_json(self):
        with self.assertRaises(MQTTPayloadError):
            decode_mqtt_payload(b"{not-json}")

    def test_rejects_non_object_json(self):
        with self.assertRaises(MQTTPayloadError):
            decode_mqtt_payload(b"[1, 2, 3]")

    def test_rejects_invalid_port_without_connecting(self):
        with self.assertRaises(ValueError):
            start_mqtt("broker.example", 70000, "", "", "irrData")

    def test_requires_password_when_username_is_configured(self):
        with self.assertRaises(ValueError):
            start_mqtt("broker.example", 1883, "sensor", "", "irrData")

    def test_reads_mqtt_section_from_local_secrets_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "secrets.toml"
            path.write_text(
                '[mqtt]\nhost = "broker.example"\nport = 1883\ntopic = "irrData"\n',
                encoding="utf-8",
            )

            config = read_mqtt_config(path)

        self.assertEqual(config["host"], "broker.example")
        self.assertEqual(config["port"], 1883)
        self.assertEqual(config["topic"], "irrData")

    def test_missing_local_secrets_file_returns_empty_config(self):
        with TemporaryDirectory() as directory:
            config = read_mqtt_config(Path(directory) / "missing.toml")

        self.assertEqual(config, {})


if __name__ == "__main__":
    unittest.main()
