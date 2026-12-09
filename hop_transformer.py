"""Pipeline 3: causal Transformer that predicts the next frequency-hopping channel.

RadioML has NO hopping data, so training sequences are synthetic. Replace/extend gen() with
sequences logged from your own captures when you have them.
"""
import argparse, os
import numpy as np
import torch
import torch.nn as nn
from common import get_device, set_seed

N_CH, L = 32, 32


def gen(n, rng, n_ch=N_CH, L=L):
    X = np.zeros((n, L + 1), dtype=np.int64)
    k = np.arange(L + 1)
    for i in range(n):
        t = int(rng.integers(4))
        if t == 0:                                    # linear
            s = (rng.integers(1, n_ch) * k + rng.integers(n_ch)) % n_ch
        elif t == 1:                                  # 5-bit LFSR-like
            st, s = int(rng.integers(1, 32)), []
            for _ in range(L + 1):
                s.append(st % n_ch)
                st = ((st << 1) & 31) | (((st >> 4) ^ (st >> 2)) & 1)
            s = np.array(s)
        elif t == 2:                                  # periodic
            p = int(rng.integers(3, 9))
            s = rng.integers(0, n_ch, p)[k % p]
        else:                                         # PN-like with dwell
            p = int(rng.integers(4, 12))
            base = rng.integers(0, n_ch, p)
            dwell = int(rng.integers(1, 4))
            s = np.repeat(base, dwell)[k % (p*dwell)]
        X[i] = s
    return X


class HopTransformer(nn.Module):
    def __init__(self, n_ch=N_CH, d=128, heads=4, layers=3, L=L):
        super().__init__()
        self.emb = nn.Embedding(n_ch, d)
        self.pos = nn.Parameter(torch.randn(1, L, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, n_ch)
        self.register_buffer("mask", torch.triu(torch.ones(L, L, dtype=torch.bool), 1))

    def forward(self, x):                              # x: (B, T) channel ids -> (B, T, n_ch)
        T_ = x.shape[1]
        return self.out(self.enc(self.emb(x) + self.pos[:, :T_], mask=self.mask[:T_, :T_]))


@torch.no_grad()
def predict_next(model, history, dev="cpu"):
    """history: list of recent channel ids -> probability vector over the next channel."""
    h = torch.tensor(history[-L:], dtype=torch.long, device=dev)[None]
    return torch.softmax(model(h)[0, -1], -1).cpu().numpy()


def train_hop(steps=6000, bs=128, seed=0, out='ckpt/hop.pt', device=None, report_path=None):
    dev, rng = get_device(device), np.random.default_rng(seed)
    set_seed(seed)
    model = HopTransformer().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    warm = 8
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=max(1, steps))
    def batch(n):
        s = torch.from_numpy(gen(n, rng))
        x, tgt = s[:, :-1].clone(), s[:, 1:]
        noise = torch.from_numpy(rng.random(x.shape) < 0.05)
        x[noise] = torch.from_numpy(rng.integers(0, N_CH, int(noise.sum())))
        return x.to(dev), tgt.to(dev)
    history = []
    for step in range(steps):
        model.train()
        x, tgt = batch(bs)
        logits = model(x)[:, warm:]
        loss = nn.functional.cross_entropy(logits.reshape(-1, N_CH), tgt[:, warm:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % max(1, steps//10) == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                x, tgt = batch(min(2000, bs*8))
                top = model(x)[:, warm:].topk(3, -1).indices
                t = tgt[:, warm:, None]
                top1 = float((top[..., :1] == t).any(-1).float().mean())
                top3 = float((top == t).any(-1).float().mean())
            rec = {"step": step, "loss": float(loss.item()), "top1": top1, "top3": top3}
            history.append(rec)
            print(f"step {step:5d} loss {loss.item():.3f} top1 {top1:.3f} top3 {top3:.3f}")
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    torch.save(model.state_dict(), out)
    if report_path:
        from common import save_json
        save_json(report_path, {"history": history, "steps": steps})
    return model, history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='ckpt/hop.pt')
    ap.add_argument('--report', default='reports/hop_metrics.json')
    a = ap.parse_args()
    train_hop(steps=a.steps, bs=a.batch_size, seed=a.seed, out=a.out, report_path=a.report)
