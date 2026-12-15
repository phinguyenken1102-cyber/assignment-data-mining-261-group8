"""Kiểm định nội bộ bằng dự đoán ngoài phần huấn luyện (OOF) và metric cuộc thi.

Chấm trên 300 lần rút 298 bài train không thuộc ICLP (test không có ICLP), giữ 65% bài.
Các bản dùng chung phần chia và chung các lần rút.
"""
import numpy as np
from common import (OUT, combine_v3, combine_kernel, competition_score, emb_models, finetuned, folds,
                    kernel_ridge, load, tfidf_models, to_priority, z)

KEEP = 0.65
train, _ = load()
y = train.Label.values
SPLITS = [f for seed in (0, 1) for f in folds(train, seed)]


def oof(fit_predict):
    pred = np.zeros(len(y))
    for a, b in SPLITS:
        pred[b] += fit_predict(a, b) / 2
    return pred


S = np.load(OUT / "emb_train.npy")
tf = [oof(lambda a, b: m().fit(train.iloc[a], y[a]).predict(train.iloc[b])) for m in tfidf_models().values()]
em = [oof(lambda a, b: m().fit(S[a], y[a]).predict(S[b])) for m in emb_models().values()]
kr = []
for name in ("embbge", "embqweni"):
    X = np.load(OUT / f"{name}_train.npy")
    kr.append(oof(lambda a, b: kernel_ridge(train.iloc[a], X[a], y[a], train.iloc[b], X[b])))
ft = finetuned("oof")

runs = {
    "TF-IDF (Ridge + SVR + Extra Trees)": sum(map(z, tf)),
    "+ embedding SPECTER2": sum(map(z, tf)) + sum(map(z, em)),
    "v3": combine_v3(tf, em, ft),
    "v4": combine_kernel(tf, em, kr[:1], ft),
    "v5": combine_kernel(tf, em, kr, ft),
}
pool = np.flatnonzero((train.venue != "iclp").values)
rng = np.random.default_rng(1)
draws = [rng.choice(pool, 298, replace=False) for _ in range(300)]
res = {n: np.array([competition_score(y[d], to_priority(s[d], KEEP)) for d in draws]) for n, s in runs.items()}
print(f"{'':36s} score   relevance coverage  sd")
for n, r in res.items():
    print(f"{n:36s} {r[:, 0].mean():.4f}  {r[:, 1].mean():.4f}    {r[:, 2].mean():.4f}   {r[:, 0].std():.4f}")
for new in ("v4", "v5"):
    diff = res[new][:, 0] - res["v3"][:, 0]
    print(f"{new} - v3: {diff.mean():+.4f}, tốt hơn ở {100 * (diff > 0).mean():.0f}% số lần rút")
