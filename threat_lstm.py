"""Pipeline 4: LSTM that turns a short history of per-window features into a threat level.

Per-step features (all scaled to 0..1), in this order:
  [top1_conf, p_unknown, snr_norm, rel_power, class_threat_prior, hop_hit_rate]
Threat levels: 0 = non-threatening, 1 = suspicious, 2 = hostile.

No public labelled dataset for this; model is bootstrapped on simulated scenarios.
Replace gen() with sequences logged by your own system as soon as you have them.
"""
import argparse, os
import numpy as np
import torch
import torch.nn as nn
from common import get_device, set_seed

T, D = 16, 6
FEATURES = ['top1_conf','p_unknown','snr_norm','rel_power','class_threat_prior','hop_hit_rate']


def gen(n, rng):
    X = np.zeros((n, T, D), np.float32)
    y = rng.integers(0, 3, n)
    u = rng.uniform
    for i, c in enumerate(y):
        if c == 0:
            top1, unk, pw = u(.8, 1, T), u(0, .15, T), u(.05, .4, T)
            prior, hop = np.full(T, rng.choice([0, .1, .2])), u(0, .3, T)
        elif c == 1:
            top1, pw = u(.4, .9, T), u(.3, .7, T)
            unk = u(.1, .6, T) * (rng.random(T) < .6)
            prior, hop = np.full(T, rng.choice([.3, .4, .5])), u(.2, .6, T)
        else:
            pw = np.clip(np.linspace(u(.3, .6), u(.8, 1), T) + rng.normal(0, .05, T), 0, 1)
            hop = u(.6, 1, T)
            if rng.random() < .5:
                top1, unk, prior = u(.7, 1, T), u(0, .2, T), np.full(T, u(.8, 1))
            else:
                top1, unk, prior = u(.2, .6, T), u(.6, 1, T), np.full(T, u(.4, .7))
        snr = np.full(T, u(.2, 1)) + rng.normal(0, .03, T)
        X[i] = np.stack([top1, unk, snr, pw, prior, hop], 1)
    X += rng.normal(0, .05, X.shape).astype(np.float32)
    return np.clip(X, 0, 1), y.astype(np.int64)


class ThreatLSTM(nn.Module):
    def __init__(self, d=D, h=64, classes=3):
        super().__init__()
        self.lstm = nn.LSTM(d, h, 2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, classes))

    def forward(self, x):                                       # (B, T, D) -> (B, 3)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def train_threat(steps=2500, bs=128, seed=0, out='ckpt/lstm.pt', device=None, report_path=None):
    dev, rng = get_device(device), np.random.default_rng(seed)
    set_seed(seed)
    model = ThreatLSTM().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    history = []
    for step in range(steps):
        model.train()
        x, y = gen(bs, rng)
        loss = nn.functional.cross_entropy(model(torch.from_numpy(x).to(dev)), torch.from_numpy(y).to(dev))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % max(1, steps//10) == 0 or step == steps - 1:
            history.append({"step": step, "loss": float(loss.item())})
            print(f"step {step} loss {loss.item():.3f}")
    model.eval()
    x, y = gen(max(2000, bs*10), np.random.default_rng(seed+123))
    with torch.no_grad():
        pred = model(torch.from_numpy(x).to(dev)).argmax(1).cpu().numpy()
    acc = float((pred == y).mean())
    cm = np.zeros((3, 3), int)
    for t, p in zip(y, pred): cm[t, p] += 1
    print("test accuracy:", round(acc,4))
    print("confusion (rows=true 0/1/2):\n", cm)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    torch.save(model.state_dict(), out)
    if report_path:
        from common import save_json
        save_json(report_path, {"history": history, "test_acc": acc, "confusion": cm.tolist(), "steps": steps})
    return model, {"test_acc": acc, "confusion": cm.tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='ckpt/lstm.pt')
    ap.add_argument('--report', default='reports/threat_metrics.json')
    a = ap.parse_args()
    train_threat(steps=a.steps, bs=a.batch_size, seed=a.seed, out=a.out, report_path=a.report)
