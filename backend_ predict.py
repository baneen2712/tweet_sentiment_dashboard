import re
import json
from pathlib import Path
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent
LABELS = ["negative", "neutral", "positive"]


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


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def load_vocab():
    vocab_path = BASE_DIR / "vocab.json"
    if vocab_path.exists():
        return json.loads(vocab_path.read_text(encoding="utf-8"))
    return {"<pad>": 0, "<unk>": 1}


def load_model(weights_name, cell_type):
    vocab = load_vocab()
    pad_idx = vocab.get("<pad>", 0)
    model = BiTextClassifier(len(vocab), cell_type=cell_type, pad_idx=pad_idx)
    weights_path = BASE_DIR / weights_name
    if weights_path.exists():
        state = torch.load(weights_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
    model.eval()
    return model, vocab


def predict_tweet(text, model_choice="lstm"):
    cell = "lstm" if model_choice.lower() == "lstm" else "rnn"
    file_name = "lstm_tweet_eval.pt" if cell == "lstm" else "rnn_tweet_eval.pt"
    model, vocab = load_vocab(), load_vocab()
    model, vocab = load_model(file_name, cell)
    unk_idx = vocab.get("<unk>", 1)
    ids = [vocab.get(tok, unk_idx) for tok in tokenize(text)] or [unk_idx]
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        idx = int(torch.argmax(probs).item())
    return {
        "model": cell.upper(),
        "prediction": LABELS[idx],
        "confidence": round(float(probs[idx].item()), 4),
    }
