import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from backend_predict import predict_tweet


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length else "{}"
        data = json.loads(body or "{}")

        text = str(data.get("text", "")).strip()
        model = str(data.get("model", "lstm")).strip().lower()

        if not text:
            self._send_json(400, {"error": "Tweet text is required."})
            return

        result = predict_tweet(text, model_choice=model)
        self._send_json(200, result)

    def _send_json(self, status_code, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
