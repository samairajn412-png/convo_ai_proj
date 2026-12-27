import json, os, tarfile, urllib.request
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from common import *

for c in [c for c in json.load(open("3_dnn.ipynb"))["cells"] if c["cell_type"] == "code"][:2]:
    exec("".join(c["source"]))

TAR = "amazon-massive-dataset-1.1.tar.gz"
if not os.path.exists(TAR):
    urllib.request.urlretrieve("https://amazon-massive-nlu-dataset.s3.amazonaws.com/" + TAR, TAR)

rng = np.random.default_rng(42)

def balance(x):
    x = x.assign(words=x.text.str.split().str.len())
    g = [v.groupby("label").sample(v.label.value_counts().min(), random_state=42) for _, v in x.groupby("words") if v.label.nunique() == 2]
    return pd.concat(g).sample(frac=1, random_state=42).reset_index(drop=True)

with tarfile.open(TAR) as t:
    name = next(n for n in t.getnames() if n.endswith("data/hi-IN.jsonl"))
    m = pd.DataFrame([json.loads(l) for l in t.extractfile(name)])
m = m[~m.utt.str.contains("[A-Za-z0-9\u0966-\u096F]")]
m = m.assign(text=m.utt.map(clean), id="m" + m.id.astype(str)).drop_duplicates("text")
m = m[m.text.str.split().str.len() >= 3]
cut = m.assign(text=[" ".join(s[:rng.integers(2, len(s))]) for s in m.text.str.split()], label=0)
m = pd.concat([m.assign(label=1), cut])[["id", "text", "label", "partition"]].drop_duplicates("text", keep=False)
mtr, mva, mte = (balance(m[m.partition == p]) for p in ("train", "dev", "test"))

d = load()
tr, va = d["train"], d["val"]
prob = cross_val_predict(make_pipeline(vectorizer("bow"), LogisticRegression(max_iter=2000)), tr.text, tr.label, groups=tr.id, cv=GroupKFold(5), method="predict_proba")[:, 1]
noisy = (tr.label == 0) & (prob > 0.8)
tr[noisy].to_csv("results/removed_noisy.csv", index=False)
cleaned = balance(tr[~noisy])
print("removed", noisy.sum())

tests = {s: d[s] for s in ("test", "real") if s in d}
tests["massive"] = mte
for f, n in [("wiki_test.csv", "wiki"), ("gold.csv", "hand")]:
    if os.path.exists(f):
        x = pd.read_csv(f)
        tests[n] = x.assign(text=x.text.map(clean))

setups = {
    "1_baseline": (tr, va, False),
    "2_cleaned": (cleaned, va, False),
    "3_plus_massive": (pd.concat([cleaned, mtr]), pd.concat([va, mva]), False),
    "4_plus_char_ngrams": (pd.concat([cleaned, mtr]), pd.concat([va, mva]), True)}

rows = []
for setup, (a, b, chars) in setups.items():
    vs = [vectorizer("bow")]
    if chars:
        vs.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=10000))
    for v in vs:
        v.fit(a.text)
    F = lambda x: hstack([v.transform(x.text) for v in vs]).tocsr()
    A = F(a)
    k = SelectKBest(chi2, k=min(2000, A.shape[1])).fit(A, a.label)
    dense = lambda x: np.log1p(k.transform(F(x)).toarray())
    net = DNN(k.k, hidden=(64, 32), l2=1e-3)
    net.fit(dense(a), a.label.values.reshape(-1, 1), dense(b), b.label.values.reshape(-1, 1), epochs=50, patience=5)
    models = {"LogisticRegression": LogisticRegression(max_iter=2000).fit(A, a.label), "SVM": LinearSVC(C=0.1).fit(A, a.label)}
    for name, x in {"val": b, **tests}.items():
        preds = {n: mm.predict(F(x)) for n, mm in models.items()}
        preds["DNN"] = net.predict(dense(x))
        rows += [(setup, n, name, f1_score(x.label, q, average="macro")) for n, q in preds.items()]
    print("done", setup)

res = pd.DataFrame(rows, columns=["setup", "model", "data", "macro_f1"])
res.to_csv("results/improvement.csv", index=False)
table = res.pivot_table(index=["model", "setup"], columns="data", values="macro_f1").round(3)
print(table)
table.drop(columns="val").groupby("setup").mean().T.plot.bar(figsize=(10, 5), title="Effect of training data changes")
save("improvement")
