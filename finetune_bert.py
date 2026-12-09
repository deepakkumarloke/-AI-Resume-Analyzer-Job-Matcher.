"""Fine-tune DistilBERT/BERT/RoBERTa. Best run on Google Colab (free GPU): upload this folder, then
   !pip install transformers && python finetune_bert.py --max_samples 20000
On a laptop CPU use a small subset, e.g. --max_samples 4000 --epochs 1 (slow but possible)."""
import argparse, numpy as np, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from data_utils import load_isot

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="distilbert-base-uncased")   # or bert-base-uncased, roberta-base
ap.add_argument("--max_samples", type=int, default=8000)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--max_len", type=int, default=128)
a = ap.parse_args()

df = load_isot().sample(n=a.max_samples, random_state=42) if a.max_samples else load_isot()
Xtr, Xte, ytr, yte = train_test_split(df["text"].tolist(), df["label"].tolist(), test_size=0.2, stratify=df["label"], random_state=42)
tok = AutoTokenizer.from_pretrained(a.model)

class DS(torch.utils.data.Dataset):
    def __init__(self, X, y): self.enc = tok(X, truncation=True, padding=True, max_length=a.max_len); self.y = y
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return {**{k: torch.tensor(v[i]) for k, v in self.enc.items()}, "labels": torch.tensor(self.y[i])}

def compute_metrics(p):
    pred = np.argmax(p.predictions, axis=1)
    pr, rc, f1, _ = precision_recall_fscore_support(p.label_ids, pred, average="binary")
    return {"accuracy": accuracy_score(p.label_ids, pred), "precision": pr, "recall": rc, "f1": f1}

model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2, id2label={0: "real", 1: "fake"})
args = TrainingArguments("models/bert_out", num_train_epochs=a.epochs, per_device_train_batch_size=16,
                         eval_strategy="epoch", save_strategy="no", report_to="none", logging_steps=50)
trainer = Trainer(model=model, args=args, train_dataset=DS(Xtr, ytr), eval_dataset=DS(Xte, yte), compute_metrics=compute_metrics)
trainer.train(); print(trainer.evaluate())
model.save_pretrained("models/bert"); tok.save_pretrained("models/bert")
