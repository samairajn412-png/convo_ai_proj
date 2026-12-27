import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from common import load

d = load()
v = CountVectorizer(analyzer=lambda t: [t.split()[-1]])
m = LogisticRegression(max_iter=2000).fit(v.fit_transform(d["train"].text), d["train"].label)
for n, x in [("test", d["test"]), ("wiki", pd.read_csv("wiki_test.csv")), ("hand", pd.read_csv("gold.csv"))]:
    print(n, f1_score(x.label, m.predict(v.transform(x.text)), average="macro"))