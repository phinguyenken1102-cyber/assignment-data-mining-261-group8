"""So sánh mô hình bằng dự đoán ngoài phần huấn luyện (OOF) và metric cuộc thi.

Chấm trên 300 lần rút 298 bài train không thuộc ICLP (test không có ICLP).
Các mô hình dùng chung phần chia và chung các lần rút.
"""
import numpy as np
import pandas as pd
from common import OUT, competition_score, emb_models, folds, full_models, load, tfidf_models, to_priority

KEEPS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0]
SEEDS = [0, 1]
train, _ = load()
y = train.Label.values
z = lambda v: (v - v.mean()) / v.std()


def oof(name, make, X):
    path = OUT / f"oof_{name}.npy"
    if path.exists():
        return np.load(path)
    pred = np.zeros(len(y))
    for seed in SEEDS:
        for tr, te in folds(train, seed):
            take = (lambda i: X.iloc[i]) if hasattr(X, "iloc") else (lambda i: X[i])
            pred[te] += make().fit(take(tr), y[tr]).predict(take(te)) / len(SEEDS)
    np.save(path, pred)
    return pred


P = {n: oof(n, m, train) for n, m in (tfidf_models() | full_models()).items()}
for kind in ("emb", "embfull"):
    E = np.load(OUT / f"{kind}_train.npy")
    P |= {f"{n}full" if kind == "embfull" else n: oof(f"{n}full" if kind == "embfull" else n, m, E) for n, m in emb_models().items()}
P["finetuned"] = np.mean([np.load(OUT / f"ft_oof_seed{i}.npy") for i in SEEDS], axis=0)
BLENDS = {
    "blend_title": ["ridge_tfidf", "svr_tfidf", "et_tfidf", "ridge_emb", "svr_emb"],
    "blend_full": ["ridge_fulltf", "svr_fulltf", "ridge_embfull", "svr_embfull"],
}
BLENDS["blend_all"] = BLENDS["blend_title"] + BLENDS["blend_full"]
BLENDS["blend_title_ft"] = BLENDS["blend_title"] + ["finetuned"]
BLENDS["blend_title_ft2"] = BLENDS["blend_title"] + ["finetuned"] * 3  # tinh chỉnh có trọng số 3
P |= {b: sum(z(P[n]) for n in names) for b, names in BLENDS.items()}

pool = np.flatnonzero((train.venue != "iclp").values)
rng = np.random.default_rng(1)
draws = [rng.choice(pool, 298, replace=False) for _ in range(300)]
rows = []
for name, s in P.items():
    for k in KEEPS:
        r = np.array([competition_score(y[d], to_priority(s[d], k)) for d in draws])
        rows.append((name, k, *r.mean(0), r[:, 0].std()))
res = pd.DataFrame(rows, columns=["model", "keep", "score", "relevance", "coverage", "sd"])
res.to_csv(OUT / "cv_results.csv", index=False)
print(res.pivot(index="model", columns="keep", values="score").loc[list(P)].round(4).to_string())
print(res.loc[res.groupby("model").score.idxmax()].sort_values("score").round(4).to_string(index=False))

# So sánh cặp trên cùng các lần rút, giữ 65%
score_of = lambda n: np.array([competition_score(y[d], to_priority(P[n][d], 0.65))[0] for d in draws])
base = score_of("blend_title")
for n in ("finetuned", "blend_title_ft", "blend_title_ft2"):
    diff = score_of(n) - base
    print(f"{n} - blend_title: {diff.mean():+.4f}, tốt hơn ở {100 * (diff > 0).mean():.0f}% số lần rút")
