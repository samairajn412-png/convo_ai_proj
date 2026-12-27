import os, urllib.request

f = "hin_sentences.tsv.bz2"
if not os.path.exists(f):
    urllib.request.urlretrieve("https://downloads.tatoeba.org/exports/per_language/hin/" + f, f)
print(f, os.path.getsize(f), "bytes")
