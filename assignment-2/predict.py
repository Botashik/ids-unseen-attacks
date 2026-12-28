"""Score new URLs or new log blocks with the saved models.

    python predict.py input.csv output.csv

The input CSV needs a column "url" (phishing detector) or a column "events" (log detector),
for example "E5 E22 E5 E11 E9". The output has the same rows and two new columns:
score (0 to 1) and alert (0 or 1). URLs are only read as text and never opened.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):
    """Same class as in part1_phishing.ipynb."""

    def __init__(self, V, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x):
        h = self.emb(x).transpose(1, 2)
        h = torch.relu(self.conv(h))
        h = h.max(dim=2).values
        return self.out(self.drop(h)).squeeze(1)


class LogRNN(nn.Module):
    """Same class as in part2_logs.ipynb."""

    def __init__(self, E, emb=16, hidden=64, cell="LSTM"):
        super().__init__()
        self.emb = nn.Embedding(E, emb, padding_idx=0)
        self.rnn = getattr(nn, cell)(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if isinstance(h, tuple):
            h = h[0]
        return self.out(h[-1]).squeeze(1)


def encode(sequences, vocab, L):
    """Cut to L, map to numbers (1 = unknown), pad with 0. Also return the true lengths."""
    X = torch.zeros(len(sequences), L, dtype=torch.long)
    lengths = torch.zeros(len(sequences), dtype=torch.long)
    for i, seq in enumerate(sequences):
        ids = [vocab.get(item, 1) for item in seq[:L]]
        if not ids:
            raise ValueError(f"Row {i + 1} is empty")
        X[i, :len(ids)] = torch.tensor(ids)
        lengths[i] = len(ids)
    return X, lengths


def score_urls(urls):
    ck = torch.load(MODELS / "cnn.pt", weights_only=True)
    model = CharCNN(len(ck["vocab"]) + 2, kernel=ck["kernel"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X, _ = encode([u.strip() for u in urls], ck["vocab"], ck["L"])
    with torch.no_grad():
        return torch.sigmoid(model(X)).numpy(), ck["threshold"]


def score_events(events):
    ck = torch.load(MODELS / "rnn.pt", weights_only=True)
    model = LogRNN(len(ck["vocab"]) + 2, cell=ck["cell"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X, lengths = encode([re.findall(r"E\d+", e) for e in events], ck["vocab"], ck["L"])
    with torch.no_grad():
        return torch.sigmoid(model(X, lengths)).numpy(), ck["threshold"]


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python predict.py input.csv output.csv")
    df = pd.read_csv(sys.argv[1])
    if "url" in df.columns:
        score, threshold = score_urls(df["url"].fillna("").astype(str))
    elif "events" in df.columns:
        score, threshold = score_events(df["events"].fillna("").astype(str))
    else:
        sys.exit("The input needs a column 'url' or a column 'events'")
    df["score"] = score.round(6)
    df["alert"] = (score >= threshold).astype(int)
    df.to_csv(sys.argv[2], index=False)
    print(f"{len(df)} rows scored, {df['alert'].sum()} alerts, threshold {threshold:.4f}. Saved to {sys.argv[2]}")


if __name__ == "__main__":
    main()
