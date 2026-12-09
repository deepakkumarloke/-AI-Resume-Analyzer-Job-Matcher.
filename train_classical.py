"""Train and compare classic ML models: TF-IDF features + Logistic Regression / Naive Bayes /
Random Forest / SVM. Saves a metrics table, confusion matrices and the trained models."""
import os, joblib
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, ConfusionMatrixDisplay
from data_utils import load_isot, load_liar

def tfidf():  # TF-IDF turns each text into numbers: how important each word/word-pair is
    return TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")

MODELS = {
    "logreg": LogisticRegression(max_iter=1000),
    "naive_bayes": MultinomialNB(),
    "random_forest": RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42),
    "svm": CalibratedClassifierCV(LinearSVC()),   # calibration adds probability scores to the SVM
}

def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(y, p), "precision": pr, "recall": rc, "f1": f1}

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)
    df = load_isot()
    Xtr, Xte, ytr, yte = train_test_split(df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)
    liar = load_liar() if os.path.exists("data/liar/train.tsv") else None
    rows = []
    for name, clf in MODELS.items():
        print("Training", name)
        pipe = make_pipeline(tfidf(), clf).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        row = {"model": name, **{f"isot_{k}": v for k, v in metrics(yte, pred).items()}}
        if liar is not None:   # generalisation test: trained on ISOT news, tested on LIAR statements
            row.update({f"liar_{k}": v for k, v in metrics(liar["label"], pipe.predict(liar["text"])).items()})
        rows.append(row)
        ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["real", "fake"], cmap="Blues")
        plt.title(name); plt.savefig(f"results/cm_{name}.png", dpi=120); plt.close()
        joblib.dump(pipe, f"models/{name}.joblib")
    out = pd.DataFrame(rows).round(4)
    out.to_csv("results/classical_metrics.csv", index=False)
    print(out.to_string(index=False))
