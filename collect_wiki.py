import json, time, urllib.request, urllib.error
import pandas as pd

URL = "https://hi.wikipedia.org/w/api.php?action=query&format=json&generator=random&grnnamespace=0&grnlimit=20&prop=extracts&explaintext=1&exintro=1&exlimit=20&maxlag=5"
HEADERS = {"User-Agent": "UCS551-student-project/1.0 (samairajn412@gmail.com)"}
rows = {}
while len(rows) < 3000:
    try:
        res = json.load(urllib.request.urlopen(urllib.request.Request(URL, headers=HEADERS)))
    except urllib.error.HTTPError as e:
        if e.code not in (429, 503):
            raise
        wait = e.headers.get("Retry-After", "")
        time.sleep(int(wait) if wait.isdigit() else 60)
        continue
    for p in res.get("query", {}).get("pages", {}).values():
        for s in p.get("extract", "").replace("\n", "।").split("।"):
            if s.strip():
                rows.setdefault(s.strip(), (p["pageid"], f"https://hi.wikipedia.org/?curid={p['pageid']}", time.strftime("%Y-%m-%d %H:%M:%S")))
    pd.DataFrame([(s, *v) for s, v in rows.items()], columns=["text", "page_id", "url", "collected_at"]).to_csv("wiki_raw.csv", index=False)
    print(len(rows))
    time.sleep(5)