"""Dữ liệu, metric của cuộc thi, và các mô hình dùng chung."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 42


def clean_doi(d):
    m = re.search(r"10\.\d{4,}/[^\s|,]+", d)
    return m.group(0).lower() if m else None


def s2_id(d):
    m = re.search(r"semanticscholar\.org/paper/([0-9a-f]{40})", d)
    return m.group(1) if m else ("DOI:" + clean_doi(d) if clean_doi(d) else None)


def load():
    """Đọc train/test; thêm cột `text` = tóm tắt OpenAlex > tóm tắt S2 > TLDR > rỗng."""
    ext = ROOT / "data_external"
    oa, s2 = [json.loads((ext / f).read_text()) if (ext / f).exists() else {} for f in ("abstracts.json", "s2.json")]

    def text(d):
        r = s2.get(s2_id(d) or "", {})
        for t, least in ((oa.get(clean_doi(d) or "", ""), 100), (r.get("abstract", ""), 100), (r.get("tldr", ""), 20)):
            if len(t) > least:
                return " ".join(re.sub(r"<[^>]+>", " ", t).split())
        return ""

    frames = pd.read_csv(ROOT / "train.csv"), pd.read_csv(ROOT / "Test_fixed.csv")
    for f in frames:
        f["text"] = f.doi.map(text)
        f["full"] = f.title + " " + f.text
    return frames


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


def full_features():
    return ColumnTransformer([
        ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"), "title"),
        ("full", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True, stop_words="english"), "full"),
        ("venue", OneHotEncoder(handle_unknown="ignore"), ["venue"]),
        ("year", StandardScaler(), ["year"]),
    ])


def full_models():
    return {
        "ridge_fulltf": lambda: make_pipeline(full_features(), Ridge(alpha=2)),
        "svr_fulltf": lambda: make_pipeline(full_features(), SVR(C=1)),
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
