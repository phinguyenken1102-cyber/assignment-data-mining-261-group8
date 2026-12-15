"""Bù tóm tắt/TLDR từ Semantic Scholar cho bài OpenAlex không có. Lưu data_external/s2.json."""
import json
import ssl
import time
import urllib.error
import urllib.request
import certifi
import pandas as pd
from common import ROOT, clean_doi, load, s2_id
from fetch_abstracts import PATH as OA_PATH

CTX = ssl.create_default_context(cafile=certifi.where())
PATH = ROOT / "data_external" / "s2.json"
URL = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=title,abstract,tldr"


if __name__ == "__main__":
    oa = json.loads(OA_PATH.read_text())
    data = json.loads(PATH.read_text()) if PATH.exists() else {}
    need = sorted({s2_id(d) for d in pd.concat(load()).doi if s2_id(d) and len(oa.get(clean_doi(d) or "", "")) <= 100} - set(data))
    print("cần lấy", len(need), flush=True)
    for k in range(0, len(need), 400):
        batch = need[k:k + 400]
        for attempt in range(10):
            try:
                req = urllib.request.Request(URL, json.dumps({"ids": batch}).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=90, context=CTX) as r:
                    got = json.load(r)
                data.update({i: {"title": g["title"], "abstract": g.get("abstract") or "", "tldr": (g.get("tldr") or {}).get("text") or ""} if g else {} for i, g in zip(batch, got)})
                PATH.write_text(json.dumps(data, ensure_ascii=False, indent=0))
                print("xong", k + len(batch), flush=True)
                break
            except (urllib.error.URLError, TimeoutError) as e:
                print(k, e, flush=True)
                time.sleep(10 + 5 * attempt)
        time.sleep(5)
    for name, df in zip(("train", "test"), load()):
        s = df.doi.map(lambda d: data.get(s2_id(d) or "", {}))
        a = s.map(lambda r: len(r.get("abstract", "")) > 100)
        t = s.map(lambda r: len(r.get("tldr", "")) > 20)
        o = df.doi.map(lambda d: len(oa.get(clean_doi(d) or "", "")) > 100)
        print(name, "OpenAlex", o.sum(), "S2 tóm tắt", a.sum(), "chỉ TLDR", (t & ~a).sum(), "| tổng có nội dung", (o | a | t).sum(), "/", len(df))
