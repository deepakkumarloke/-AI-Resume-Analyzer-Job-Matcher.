"""Bidirectional LSTM text classifier in PyTorch (runs on CPU). Compare it with the classic models."""
import json, re, os, collections
import numpy as np, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from data_utils import load_isot

MAXLEN, VOCAB = 200, 20000

def tokenize(t): return re.findall(r"[a-z0-9']+", t.lower())

def build_vocab(texts):
    c = collections.Counter(w for t in texts for w in tokenize(t))
    return {w: i + 2 for i, (w, _) in enumerate(c.most_common(VOCAB - 2))}   # 0 = padding, 1 = unknown

def encode(text, vocab):
    ids = [vocab.get(w, 1) for w in tokenize(text)][:MAXLEN]
    return ids + [0] * (MAXLEN - len(ids))

class TextLSTM(nn.Module):
    def __init__(self, vocab_size=VOCAB, emb=100, hid=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)   # word id -> vector
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)   # reads text both directions
        self.out = nn.Linear(hid * 2, 1)
    def forward(self, x):
        _, (h, _) = self.lstm(self.emb(x))
        return self.out(torch.cat([h[0], h[1]], dim=1)).squeeze(1)   # one score; sigmoid(score) = P(fake)

if __name__ == "__main__":
    torch.manual_seed(42)
    df = load_isot()
    Xtr, Xte, ytr, yte = train_test_split(df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)
    vocab = build_vocab(Xtr)
    enc = lambda s: torch.tensor([encode(t, vocab) for t in s])
    Xtr_t, Xte_t = enc(Xtr), enc(Xte)
    ytr_t = torch.tensor(ytr.values, dtype=torch.float)
    model, loss_fn = TextLSTM(), nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for epoch in range(3):
        model.train(); perm = torch.randperm(len(Xtr_t)); total = 0
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad(); loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx]); loss.backward(); opt.step(); total += loss.item()
        print(f"epoch {epoch + 1} loss {total / (len(perm) / 64):.4f}")
    model.eval()
    with torch.no_grad(): pred = (torch.sigmoid(model(Xte_t)) > 0.5).int().numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="binary")
    print({"accuracy": accuracy_score(yte, pred), "precision": pr, "recall": rc, "f1": f1})
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/lstm.pt"); json.dump(vocab, open("models/lstm_vocab.json", "w"))
