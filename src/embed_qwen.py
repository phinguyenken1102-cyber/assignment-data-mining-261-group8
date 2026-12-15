"""Embedding tiêu đề bằng Qwen3-Embedding-0.6B (token cuối, có câu hướng dẫn) -> outputs/embqweni_*.npy."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from common import OUT, load

NAME, REV = "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
PROMPT = "Instruct: Classify the research topic, method and application area of the given computer science paper title\nQuery:"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(NAME, revision=REV, padding_side="left")
model = AutoModel.from_pretrained(NAME, revision=REV, dtype=torch.float16 if DEV == "mps" else torch.float32).eval().to(DEV)
for split, df in zip(("train", "test"), load()):
    vecs = []
    with torch.no_grad():
        for i in range(0, len(df), 16):
            enc = tok([PROMPT + t for t in df.title.iloc[i:i + 16]], padding=True, truncation=True, max_length=96, return_tensors="pt").to(DEV)
            vecs.append(model(**enc).last_hidden_state[:, -1].float().cpu().numpy())
    np.save(OUT / f"embqweni_{split}.npy", np.vstack(vecs))
    print(split, len(df), flush=True)
