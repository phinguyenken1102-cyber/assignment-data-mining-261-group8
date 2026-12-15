"""Dữ liệu, metric của cuộc thi, và các mô hình dùng chung."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 42


def load():
    return pd.read_csv(ROOT / "train.csv"), pd.read_csv(ROOT / "Test_fixed.csv")


def z(v):
    return (v - v.mean()) / v.std()


def competition_score(y, priority):
    """Trả về (score, relevance, coverage) theo trang Evaluation."""
    y, priority = np.asarray(y), np.asarray(priority)
    kept = np.flatnonzero(priority > 0)
    order = kept[np.argsort(-priority[kept], kind="stable")]
    worthwhile = (y > 1).sum()
    if len(order) == 0 or worthwhile == 0:
        return 0.0, 0.0, 0.0
    w = 1 / np.log2(np.arange(len(order)) + 2)
    q = float((w * (y[order] - 1) / 4).sum() / w.sum())
    r = float((y[order] > 1).sum() / worthwhile)
    return (2 * q * r / (q + r) if q + r else 0.0), q, r


def to_priority(score, keep):
    """Giữ tỷ lệ `keep` bài điểm cao nhất (priority 1..10), còn lại bằng 0."""
    score = np.asarray(score)
    n, k = len(score), int(round(keep * len(score)))
    p = np.zeros(n)
    p[np.argsort(-score, kind="stable")[:k]] = np.linspace(10, 1, k)
    return p


def features():
    return ColumnTransformer([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"), "title"),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True), "title"),
        ("venue", OneHotEncoder(handle_unknown="ignore"), ["venue"]),
        ("year", StandardScaler(), ["year"]),
    ])


def tfidf_models():
    return {
        "ridge_tfidf": lambda: make_pipeline(features(), Ridge(alpha=2)),
        "svr_tfidf": lambda: make_pipeline(features(), SVR(C=1)),
        "et_tfidf": lambda: make_pipeline(features(), ExtraTreesRegressor(
            300, min_samples_leaf=2, max_features=0.3, n_jobs=-1, random_state=SEED)),
    }


def emb_models():
    return {
        "ridge_emb": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1000)),
        "svr_emb": lambda: make_pipeline(StandardScaler(), SVR(C=1)),
    }


def folds(train, seed):
    """Chia 5 phần theo nhãn; các bài trùng tiêu đề luôn nằm cùng một phần."""
    groups = train.title.str.lower().str.strip()
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(train, train.Label, groups))


def kernel_ridge(df, E, y, df_te, E_te, noise=1.0):
    """Hồi quy ridge với tổng kernel: embedding (RBF) + TF-IDF từ/ký tự + cùng hội nghị/năm."""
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


def combine_v3(tf, em, ft):
    """Bản v3: 5 mô hình trên tiêu đề + SPECTER2 tinh chỉnh (trọng số 3)."""
    return sum(map(z, tf)) + sum(map(z, em)) + 3 * z(ft["specter2"])


def combine_kernel(tf, em, kr, ft):
    """Bản v4 (kr = [BGE]) và v5 (kr = [BGE, Qwen3]); ft gồm 3 mô hình tinh chỉnh."""
    return z(sum(map(z, tf))) + z(sum(map(z, em))) + sum(map(z, kr)) + 3 * z(sum(ft.values()))


def finetuned(split):
    """Trung bình 2 seed của từng mô hình tinh chỉnh; split = "oof" hoặc "test"."""
    prefix = {"specter2": "ft", "bge": "ftbge", "mpnet": "ftmpnet"}
    return {k: np.mean([np.load(OUT / f"{p}_{split}_seed{i}.npy") for i in (0, 1)], axis=0) for k, p in prefix.items()}
