"""python src/make_submission.py --models ridge_tfidf svr_tfidf et_tfidf --keep 0.65 --out ten_file.csv"""
import argparse
import numpy as np
import pandas as pd
from common import OUT, emb_models, full_models, load, tfidf_models, to_priority

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--keep", type=float, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
train, test = load()
y = train.Label.values
total = np.zeros(len(test))
for name in args.models:
    frame_models = tfidf_models() | full_models()
    if name in frame_models:
        pred = frame_models[name]().fit(train, y).predict(test)
    elif name == "finetuned":
        pred = np.mean([np.load(OUT / f"ft_test_seed{i}.npy") for i in (0, 1)], axis=0)
    else:
        kind = "embfull" if name.endswith("full") else "emb"
        pred = emb_models()[name.removesuffix("full")]().fit(np.load(OUT / f"{kind}_train.npy"), y).predict(np.load(OUT / f"{kind}_test.npy"))
    total += (pred - pred.mean()) / pred.std()
sub = pd.DataFrame({"id": test.id, "priority": to_priority(total, args.keep).round(6)})
assert len(sub) == 596 and sub.id.is_unique and np.isfinite(sub.priority).all() and (sub.priority >= 0).all()
sub.to_csv(OUT / args.out, index=False)
print(OUT / args.out, "| gợi ý", (sub.priority > 0).sum(), "| loại", (sub.priority == 0).sum())
