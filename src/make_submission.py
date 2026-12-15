"""Tạo file nộp: python src/make_submission.py v5   (hoặc v3)."""
import sys
import numpy as np
import pandas as pd
from common import OUT, ROOT, combine_v3, combine_v5, emb_models, finetuned, kernel_ridge, load, tfidf_models, to_priority

KEEP = 0.65
version = sys.argv[1] if len(sys.argv) > 1 else "v5"
train, test = load()
y = train.Label.values
E = lambda name: (np.load(OUT / f"{name}_train.npy"), np.load(OUT / f"{name}_test.npy"))

tf = [m().fit(train, y).predict(test) for m in tfidf_models().values()]
S, S_te = E("emb")
em = [m().fit(S, y).predict(S_te) for m in emb_models().values()]
ft = finetuned("test")
if version == "v3":
    score, name = combine_v3(tf, em, ft), "submission_v3_finetuned.csv"
else:
    kr = []
    for e in ("embbge", "embqweni"):
        X, X_te = E(e)
        kr.append(kernel_ridge(train, X, y, test, X_te))
    score, name = combine_v5(tf, em, kr, ft), "submission_v5_ensemble.csv"

sub = pd.DataFrame({"id": test.id, "priority": to_priority(score, KEEP).round(6)})
template = pd.read_csv(ROOT / "Submission.csv")
assert (sub.id == template.id).all() and np.isfinite(sub.priority).all() and (sub.priority >= 0).all()
sub.to_csv(OUT / name, index=False)
print(OUT / name, "| gợi ý", (sub.priority > 0).sum(), "| loại", (sub.priority == 0).sum())
