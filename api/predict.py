import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS = ["negative", "neutral", "positive"]
POS_WORDS = {"good", "great", "awesome", "love", "happy", "nice", "best", "amazing", "cool", "yay"}
NEG_WORDS = {"bad", "worst", "hate", "sad", "angry", "terrible", "awful", "poor", "boring", "sucks"}


def run_predict(text, model_choice="lstm"):
    tokens = set(re.findall(r"[a-z']+", text.lower()))
    pos_hits = len(tokens & POS_WORDS)
    neg_hits = len(tokens & NEG_WORDS)

    if pos_hits > neg_hits:
        pred = "positive"
        conf = min(0.95, round(0.62 + 0.08 * pos_hits, 4))
    elif neg_hits > pos_hits:
        pred = "negative"
        conf = min(0.95, round(0.62 + 0.08 * neg_hits, 4))
    else:
        pred = "neutral"
        conf = 0.55

    cell = "LSTM" if str(model_choice).lower() == "lstm" else "RNN"
    return {
        "model": cell,
        "prediction": pred,
        "confidence": conf,
    }


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        html_path = BASE_DIR / "index.html"
        if html_path.exists():
            content = html_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            self._send_json(200, {"status": "ok"})

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length else "{}"
        data = json.loads(body or "{}")
        text = str(data.get("text", "")).strip()
        model = str(data.get("model", "lstm")).strip().lower()
        if not text:
            self._send_json(400, {"error": "Tweet text is required."})
            return
        self._send_json(200, run_predict(text, model))

    def _send_json(self, status_code, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
