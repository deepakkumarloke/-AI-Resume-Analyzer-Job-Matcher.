"""Flask API. Loads whichever trained models exist in models/ and answers POST /predict.
Run:  python api.py   then open http://localhost:5000/health"""
import os, json, glob, joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
from data_utils import clean_text

app = Flask(__name__); CORS(app)
MODELS = {}   # name -> function(text) -> probability that the text is fake

for path in glob.glob("models/*.joblib"):          # classic models
    name, pipe = os.path.basename(path)[:-7], joblib.load(path)
    MODELS[name] = lambda t, p=pipe: float(p.predict_proba([clean_text(t)])[0][1])

try:                                               # optional: LSTM
    import torch
    from train_lstm import TextLSTM, encode
    if os.path.exists("models/lstm.pt"):
        vocab = json.load(open("models/lstm_vocab.json")); net = TextLSTM(); net.load_state_dict(torch.load("models/lstm.pt")); net.eval()
        MODELS["lstm"] = lambda t: float(torch.sigmoid(net(torch.tensor([encode(clean_text(t), vocab)])))[0])
except Exception as e: print("LSTM not loaded:", e)

try:                                               # optional: fine-tuned BERT
    if os.path.isdir("models/bert"):
        from transformers import pipeline
        bert = pipeline("text-classification", model="models/bert", top_k=None, truncation=True, max_length=128)
        MODELS["bert"] = lambda t: next(r["score"] for r in bert(clean_text(t))[0] if r["label"] == "fake")
except Exception as e: print("BERT not loaded:", e)

@app.get("/health")
def health(): return jsonify(models=sorted(MODELS))

@app.post("/predict")
def predict():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if len(text) < 20: return jsonify(error="Send JSON {\"text\": \"...\"} with at least 20 characters"), 400
    if not MODELS: return jsonify(error="No trained models found in models/. Run the training scripts first."), 503
    probs = {n: f(text) for n, f in MODELS.items()}   # each model's probability that the text is fake
    res = [{"model": n, "fake_probability": round(p, 4), "label": "fake" if p >= 0.5 else "real"} for n, p in probs.items()]
    avg = sum(r["fake_probability"] for r in res) / len(res)
    return jsonify(results=res, ensemble={"fake_probability": round(avg, 4), "label": "fake" if avg >= 0.5 else "real"})

if __name__ == "__main__": app.run(port=5000)
