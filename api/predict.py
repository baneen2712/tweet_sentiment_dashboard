import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS = ["negative", "neutral", "positive"]


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def run_predict(text, model_choice="lstm"):
    import torch
    import torch.nn as nn

    class BiTextClassifier(nn.Module):
        def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=3, cell_type="lstm", pad_idx=0):
            super().__init__()
            self.pad_idx = pad_idx
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
            rnn_cls = nn.LSTM if cell_type.lower() == "lstm" else nn.GRU
            self.rnn = rnn_cls(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x):
            mask = (x != self.pad_idx).unsqueeze(-1).float()
            emb = self.embedding(x) * mask
            out, _ = self.rnn(emb)
            out = out * mask
            pooled = out.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.fc(pooled)

    cell = "lstm" if model_choice.lower() == "lstm" else "rnn"
    weights_file = "lstm_tweet_eval.pt" if cell == "lstm" else "rnn_tweet_eval.pt"
    vocab = {"<pad>": 0, "<unk>": 1}
    model = BiTextClassifier(len(vocab), cell_type=cell, pad_idx=0)
    w_path = BASE_DIR / weights_file
    if w_path.exists():
        state = torch.load(w_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
    model.eval()
    ids = [vocab.get(tok, 1) for tok in tokenize(text)] or [1]
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        idx = int(torch.argmax(probs).item())
    return {
        "model": cell.upper(),
        "prediction": LABELS[idx],
        "confidence": round(float(probs[idx].item()), 4),
    }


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
        self._send_json(200, run_predict(text, model))
        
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

    def _send_json(self, status_code, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
