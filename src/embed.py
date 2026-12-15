"""Tạo embedding tiêu đề bằng 3 mô hình có sẵn -> outputs/emb_*, embbge_*, embqweni_*.npy."""
import gc
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from common import OUT, load

GPU = "mps" if torch.backends.mps.is_available() else "cpu"
QWEN_PROMPT = "Instruct: Classify the research topic, method and application area of the given computer science paper title\nQuery:"


def embed(out, name, rev, dev, batch, max_len, text, last_token=False, **kw):
    tok = AutoTokenizer.from_pretrained(name, revision=rev, padding_side="left" if last_token else "right")
    model = AutoModel.from_pretrained(name, revision=rev, **kw).eval().to(dev)
    for split, df in zip(("train", "test"), load()):
        texts = [text(t, tok) for t in df.title]
        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
                h = model(**enc).last_hidden_state
                vecs.append((h[:, -1] if last_token else h[:, 0]).float().cpu().numpy())
        np.save(OUT / f"{out}_{split}.npy", np.vstack(vecs))
        print(name, split, len(df), flush=True)
    del model
    gc.collect()


embed("emb", "allenai/specter2_base", "3447645e1def9117997203454fa4495937bfbd83",
      GPU, 16, 320, lambda t, tok: t + tok.sep_token)
embed("embbge", "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
      "cpu", 32, 64, lambda t, tok: t, attn_implementation="eager")
embed("embqweni", "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
      GPU, 16, 96, lambda t, tok: QWEN_PROMPT + t, last_token=True,
      dtype=torch.float16 if GPU == "mps" else torch.float32)
