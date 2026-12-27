import os, re, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

os.makedirs("results", exist_ok=True)
STOP = set("का की के को में है हैं और से पर यह वह कि तो ही भी था थी थे ने एक".split())

def clean(t):
    t = re.sub(r"[\u200c\u200d]", "", str(t))
    return " ".join(re.sub(r"[^\u0900-\u0963\u0971-\u097F]", " ", t).split())

def tokens(t):
    w = t.split()
    return w + [a + "_" + b for a, b in zip(w, w[1:])] + ["END_" + w[-1]] if w else []

def tokens_nostop(t):
    return tokens(" ".join(w for w in t.split() if w not in STOP))

def vectorizer(kind, analyzer=tokens):
    return (CountVectorizer if kind == "bow" else TfidfVectorizer)(analyzer=analyzer, max_features=5000, min_df=2)

def load():
    d = pd.read_csv("processed.csv")
    return {s: d[d.split == s].reset_index(drop=True) for s in d.split.unique()}

def metrics(y, pred, score):
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), macro_f1=f1_score(y, pred, average="macro"),
                weighted_f1=f1_score(y, pred, average="weighted"),
                roc_auc=roc_auc_score(y, score) if len(set(y)) == 2 else np.nan)

def save(name):
    plt.tight_layout()
    plt.savefig(f"results/{name}.png", dpi=150)
    plt.show()
