"""Tinh chỉnh SPECTER2 thành mô hình hồi quy nhãn từ tiêu đề (+ hội nghị).

python src/finetune.py oof 0   -> outputs/ft_oof_seed0.npy (dự đoán OOF)
python src/finetune.py test 0  -> outputs/ft_test_seed0.npy (học toàn bộ train)
"""
import sys
import time
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from common import OUT, competition_score, folds, load, to_priority

MODELS = {
    "specter2": ("allenai/specter2_base", "3447645e1def9117997203454fa4495937bfbd83"),
    "bge": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130"),
    "bgelarge": ("BAAI/bge-large-en-v1.5", "d4aa6901d3a41ba39fb536a557fa166f842b0e09"),
}
KEY = sys.argv[3] if len(sys.argv) > 3 else "specter2"
NAME, REV = MODELS[KEY]
PREFIX = "ft" if KEY == "specter2" else f"ft{KEY}"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
EPOCHS, BS, LR = 4, 16, 3e-5
tok = AutoTokenizer.from_pretrained(NAME, revision=REV)


class Reg(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(NAME, revision=REV, attn_implementation="eager")
        # Chỉ học 1/3 số tầng trên cùng (4/12 hoặc 8/24): vừa RAM 8 GB và đỡ học vẹt trên 2.494 tiêu đề.
        for part in (self.enc.embeddings, *self.enc.encoder.layer[:len(self.enc.encoder.layer) * 2 // 3]):
            part.requires_grad_(False)
        self.drop, self.out = torch.nn.Dropout(0.1), torch.nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, **b):
        h = self.enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1)
        return self.out(self.drop((h * m).sum(1) / m.sum(1))).squeeze(-1)


def encode(df, idx):
    t = [f"{v} {tok.sep_token} {s}" for v, s in zip(df.venue.iloc[idx], df.title.iloc[idx])]
    return tok(t, padding="max_length", truncation=True, max_length=40, return_tensors="pt").to(DEV)


def fit_predict(df, y, df_te, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Reg().to(DEV)
    mu, sd = y.mean(), y.std()
    target = torch.tensor((y - mu) / sd, dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW([{"params": [p for p in net.enc.parameters() if p.requires_grad], "lr": LR}, {"params": net.out.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(y) / BS))
    sch = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    net.train()
    for _ in range(EPOCHS):
        order = rng.permutation(len(y))
        for i in range(0, len(y), BS):
            j = order[i:i + BS]
            loss = torch.nn.functional.mse_loss(net(**encode(df, j)), target[torch.as_tensor(j, device=DEV)])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
    net.eval()
    with torch.no_grad():
        p = [net(**encode(df_te, np.arange(i, min(i + 64, len(df_te))))).cpu().numpy() for i in range(0, len(df_te), 64)]
    del net, opt
    if DEV == "mps":
        torch.mps.empty_cache()
    return np.concatenate(p) * sd + mu


if __name__ == "__main__":
    mode, seed = sys.argv[1], int(sys.argv[2])
    train, test = load()
    y = train.Label.values.astype(float)
    if mode == "oof":
        pred = np.zeros(len(y))
        for f, (tr, te) in enumerate(folds(train, seed)):
            t = time.time()
            pred[te] = fit_predict(train.iloc[tr], y[tr], train.iloc[te], 100 * seed + f)
            k = te[train.venue.values[te] != "iclp"]
            print("fold", f, "score@0.65", round(competition_score(y[k], to_priority(pred[k], 0.65))[0], 4), "corr", round(np.corrcoef(pred[te], y[te])[0, 1], 3), round(time.time() - t), "s", flush=True)
    else:
        pred = fit_predict(train, y, test, seed)
    np.save(OUT / f"{PREFIX}_{mode}_seed{seed}.npy", pred)
