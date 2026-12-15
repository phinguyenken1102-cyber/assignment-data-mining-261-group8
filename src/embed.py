"""Tạo embedding tiêu đề (emb) và tiêu đề + tóm tắt (embfull) bằng SPECTER2 base (lấy vector [CLS])."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from common import OUT, load

NAME = "allenai/specter2_base"
REV = "3447645e1def9117997203454fa4495937bfbd83"
tok = AutoTokenizer.from_pretrained(NAME, revision=REV)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModel.from_pretrained(NAME, revision=REV).eval().to(DEV)

for split, df in zip(("train", "test"), load()):
    inputs = {"emb": df.title + tok.sep_token, "embfull": df.title + tok.sep_token + df.text}
    for kind, texts in inputs.items():
        vecs = []
        with torch.no_grad():
            for i in range(0, len(df), 16):
                enc = tok(list(texts.iloc[i:i + 16]), padding=True, truncation=True, max_length=320, return_tensors="pt").to(DEV)
                vecs.append(model(**enc).last_hidden_state[:, 0].cpu().numpy())
        np.save(OUT / f"{kind}_{split}.npy", np.vstack(vecs))
        print(kind, split, len(df), flush=True)
