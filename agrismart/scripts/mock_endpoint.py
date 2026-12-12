"""Faux endpoint REST pour tester la page « Temps réel » sans capteur.

    python scripts/mock_endpoint.py            # http://localhost:8000/latest

Puis dans .streamlit/secrets.toml :
    [api]
    latest_url = "http://localhost:8000/latest"
"""
from __future__ import annotations

import json
import math
import random
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

_soil = 40.0


def reading() -> dict:
    global _soil
    t = time.time()
    pump = _soil < 30
    _soil += 1.2 if pump else -0.4
    _soil = max(5.0, min(80.0, _soil + random.uniform(-0.3, 0.3)))
    return {
        "time": datetime.now(timezone.utc).isoformat(),
        "soilData": {"humidity": round(_soil, 1), "temperature": 14.0},
        "ambiantData": {"humidity": round(45 + 10 * math.sin(t / 60), 1), "temperature": round(24 + 5 * math.sin(t / 90), 1)},
        "WateringStatus": int(pump),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] != "/latest":
            self.send_error(404)
            return
        body = json.dumps(reading()).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Mock endpoint sur http://localhost:8000/latest (Ctrl+C pour arrêter)")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
