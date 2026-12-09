"""Loading and cleaning the datasets. Label convention everywhere: 0 = real, 1 = fake."""
import os, re
import pandas as pd

def clean_text(t):
    """Lowercase, remove URLs and punctuation, collapse spaces."""
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z0-9\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# ISOT real articles start with e.g. "WASHINGTON (Reuters) - ". Fake ones never do, so a model
# can score ~100% just by spotting it. We remove it so the model must learn real writing signals.
LEAK = re.compile(r"^[^()]{0,60}\(reuters\)\s*-?\s*", re.I)

def load_isot(folder="data/isot"):
    """ISOT 'Fake and Real News' dataset: True.csv and Fake.csv (columns title, text, subject, date)."""
    real = pd.read_csv(os.path.join(folder, "True.csv"))
    fake = pd.read_csv(os.path.join(folder, "Fake.csv"))
    real["label"], fake["label"] = 0, 1
    df = pd.concat([real, fake], ignore_index=True)
    body = df["text"].fillna("").apply(lambda s: LEAK.sub("", s))
    df["text"] = (df["title"].fillna("") + ". " + body).apply(clean_text)
    df = df[df["text"].str.len() > 20].drop_duplicates(subset="text")
    return df[["text", "label"]].sample(frac=1, random_state=42).reset_index(drop=True)

LIAR_COLS = ["id", "label6", "statement", "subject", "speaker", "job", "state", "party",
             "c1", "c2", "c3", "c4", "c5", "context"]
LIAR_FAKE = {"false", "pants-fire", "barely-true"}   # our choice: these six labels collapse to binary

def load_liar(folder="data/liar"):
    """LIAR dataset: train.tsv / valid.tsv / test.tsv, short political statements."""
    parts = [pd.read_csv(os.path.join(folder, f), sep="\t", header=None, names=LIAR_COLS)
             for f in ("train.tsv", "valid.tsv", "test.tsv") if os.path.exists(os.path.join(folder, f))]
    df = pd.concat(parts, ignore_index=True)
    df["label"] = df["label6"].isin(LIAR_FAKE).astype(int)
    df["text"] = df["statement"].apply(clean_text)
    return df[["text", "label"]]
