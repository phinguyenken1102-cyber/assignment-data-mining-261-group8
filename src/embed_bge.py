"""Embedding tiêu đề bằng BAAI/bge-base-en-v1.5 (vector [CLS]) -> outputs/embbge_*.npy."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from common import OUT, load

NAME, REV = "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
tok = AutoTokenizer.from_pretrained(NAME, revision=REV)
model = AutoModel.from_pretrained(NAME, revision=REV, attn_implementation="eager").eval()
for split, df in zip(("train", "test"), load()):
    vecs = []
    with torch.no_grad():
        for i in range(0, len(df), 32):
            enc = tok(list(df.title.iloc[i:i + 32]), padding=True, truncation=True, max_length=64, return_tensors="pt")
            vecs.append(model(**enc).last_hidden_state[:, 0].numpy())
    np.save(OUT / f"embbge_{split}.npy", np.vstack(vecs))
    print(split, len(df), flush=True)
