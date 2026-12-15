"""Lấy tóm tắt công khai từ OpenAlex theo DOI (không cần khóa, chỉ gửi DOI).

Lưu ở data_external/abstracts.json {doi: tóm tắt}; có file này thì không cần gọi lại API.
"""
import json
import ssl
import time
import urllib.parse
import urllib.request
import certifi
import pandas as pd
from common import ROOT, clean_doi, load

CTX = ssl.create_default_context(cafile=certifi.where())
PATH = ROOT / "data_external" / "abstracts.json"


if __name__ == "__main__":
    data = json.loads(PATH.read_text()) if PATH.exists() else {}
    dois = sorted({c for d in pd.concat(load()).doi if (c := clean_doi(d))} - set(data))
    for k in range(0, len(dois), 50):
        batch = dois[k:k + 50]
        q = urllib.parse.urlencode({"filter": "doi:" + "|".join(batch), "select": "doi,abstract_inverted_index", "per-page": 100})
        with urllib.request.urlopen("https://api.openalex.org/works?" + q, timeout=60, context=CTX) as r:
            works = json.load(r)["results"]
        data.update({d: "" for d in batch})
        for w in works:
            inv = w["abstract_inverted_index"] or {}
            text = " ".join(t for _, t in sorted((p, t) for t, ps in inv.items() for p in ps))
            data[w["doi"].replace("https://doi.org/", "").lower()] = text
        PATH.write_text(json.dumps(data, ensure_ascii=False, indent=0))
        time.sleep(0.5)
    for name, df in zip(("train", "test"), load()):
        has = df.doi.map(lambda d: len(data.get(clean_doi(d) or "", "")) > 100)
        print(name, "có tóm tắt:", int(has.sum()), "/", len(df))
        print(has.groupby(df.venue).mean().round(2).to_dict())
