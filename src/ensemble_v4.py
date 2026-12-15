"""Bản kết hợp v4: 3 nhóm mô hình trên tiêu đề, chấm OOF rồi tạo file nộp.

điểm = z(TF-IDF) + z(SPECTER2 + Ridge/SVR) + z(hồi quy kernel trên BGE + TF-IDF) + 3*z(3 mô hình tinh chỉnh)
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import rbf_kernel
from common import OUT, competition_score, emb_models, folds, load, tfidf_models, to_priority

KEEP = 0.65
z = lambda v: (v - v.mean()) / v.std()
TF, EM = ["ridge_tfidf", "svr_tfidf", "et_tfidf"], ["ridge_emb", "svr_emb"]


def kernel_ridge(df, E, y, df_te, E_te, noise=1.0):
    """Hồi quy ridge với tổng kernel: BGE (RBF) + TF-IDF từ/ký tự + cùng hội nghị/năm."""
    mu, sd = E.mean(0), E.std(0) + 1e-9
    scale = lambda X: (X - mu) / sd / np.sqrt(E.shape[1])
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english").fit(df.title)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True).fit(df.title)

    def k(d, e):
        out = rbf_kernel(scale(e), scale(E), gamma=0.5)
        for v in (word, char):
            out += 0.3 * (v.transform(d.title) @ v.transform(df.title).T).toarray()
        venue = d.venue.to_numpy(dtype=object)[:, None] == df.venue.to_numpy(dtype=object)[None]
        year = d.year.to_numpy()[:, None] == df.year.to_numpy()[None]
        return out + 0.1 * venue + 0.05 * (venue & year)

    m = y.mean()
    return k(df_te, E_te) @ np.linalg.solve(k(df, E) + noise * np.eye(len(y)), y - m) + m


def combine(tf, em, kr, ft):
    return z(sum(map(z, tf))) + z(sum(map(z, em))) + z(kr) + 3 * z(ft)


train, test = load()
y = train.Label.values
L = lambda n: np.load(OUT / f"{n}.npy")
B, S = L("embbge_train"), L("emb_train")

kr = np.zeros(len(y))
for seed in (0, 1):
    for a, b in folds(train, seed):
        kr[b] += kernel_ridge(train.iloc[a], B[a], y[a], train.iloc[b], B[b]) / 2
ft = (L("ft_oof_seed0") + L("ft_oof_seed1")) / 2 + L("ftbge_oof_seed0") + L("ftmpnet_oof_seed0")
v4 = combine([L("oof_" + n) for n in TF], [L("oof_" + n) for n in EM], kr, ft)
v3 = sum(z(L("oof_" + n)) for n in TF + EM) + 3 * z(L("ft_oof_seed0") + L("ft_oof_seed1"))
pool = np.flatnonzero((train.venue != "iclp").values)
rng = np.random.default_rng(1)
draws = [rng.choice(pool, 298, replace=False) for _ in range(300)]
r = {n: np.array([competition_score(y[d], to_priority(s[d], KEEP)) for d in draws]) for n, s in (("v3", v3), ("v4", v4))}
for n, v in r.items():
    print(n, "score/relevance/coverage", v.mean(0).round(4), "sd", v[:, 0].std().round(4))
diff = r["v4"][:, 0] - r["v3"][:, 0]
print(f"v4 - v3: {diff.mean():+.4f}, tốt hơn ở {100 * (diff > 0).mean():.0f}% số lần rút")

tf_te = [tfidf_models()[n]().fit(train, y).predict(test) for n in TF]
em_te = [emb_models()[n]().fit(S, y).predict(L("emb_test")) for n in EM]
kr_te = kernel_ridge(train, B, y, test, L("embbge_test"))
ft_te = sum((L(f"{p}_test_seed0") + L(f"{p}_test_seed1")) / 2 for p in ("ft", "ftbge", "ftmpnet"))
s = combine(tf_te, em_te, kr_te, ft_te)
sub = pd.DataFrame({"id": test.id, "priority": to_priority(s, KEEP).round(6)})
ref = pd.read_csv(OUT.parent / "Submission.csv")
assert (sub.id == ref.id).all() and np.isfinite(sub.priority).all() and (sub.priority >= 0).all()
sub.to_csv(OUT / "submission_v4_ensemble.csv", index=False)
old = pd.read_csv(OUT / "submission_v3_finetuned.csv")
print("gợi ý", (sub.priority > 0).sum(), "| khác v3 ở lựa chọn:", ((sub.priority > 0) != (old.priority > 0)).sum(),
      "| tương quan hạng", round(sub.priority.corr(old.priority, method="spearman"), 3))
