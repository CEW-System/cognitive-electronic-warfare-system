import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Class order of RadioML 2018.01A (columns of Y in the HDF5 file)
MODS = ['32PSK', '16APSK', '32QAM', 'FM', 'GMSK', '32APSK', 'OQPSK', '8ASK', 'BPSK', '8PSK',
        'AM-SSB-SC', '4ASK', '16PSK', '64APSK', '128QAM', '128APSK', 'AM-DSB-SC', 'AM-SSB-WC',
        '64QAM', 'QPSK', '256QAM', 'AM-DSB-WC', 'OOK', '16QAM']


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer=None):
    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalize_iq_batch(x):
    """x: (..., 2, 1024) or (..., 1024, 2) numpy/torch; returns (N,2,1024) float32 tensor."""
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x)
    else:
        t = x
    t = t.float()
    if t.ndim == 2:  # (1024,2) or (2,1024)
        if t.shape[-1] == 2:
            t = t.transpose(0, 1)
        t = t.unsqueeze(0)
    elif t.ndim == 3 and t.shape[-1] == 2:
        t = t.transpose(1, 2)
    # per-frame RMS = 1
    rms = torch.sqrt((t ** 2).sum(dim=1).mean(dim=1, keepdim=True)).clamp_min(1e-9)
    t = t / rms.unsqueeze(-1)
    return t


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(),
                               nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c))

    def forward(self, x):
        return F.relu(x + self.f(x))


class ResNet1D(nn.Module):
    """ResNet for (B, 2, 1024) I/Q frames. Returns raw logits."""

    def __init__(self, k, c=64):
        super().__init__()
        layers, cin = [], 2
        for _ in range(6):                       # 1024 -> 16 after six max-pools
            layers += [nn.Conv1d(cin, c, 1), Res(c), Res(c), nn.MaxPool1d(2)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * 16, 128), nn.SELU(), nn.AlphaDropout(0.1),
                                  nn.Linear(128, 128), nn.SELU(), nn.Linear(128, k))

    def forward(self, x):
        return self.head(self.body(x))


@torch.no_grad()
def predict_logits(model, X, idx, dev, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        xb = X[idx[i:i + bs]]
        if isinstance(xb, np.ndarray):
            xb = torch.from_numpy(xb)
        xb = xb.to(dev).float()
        out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def save_json(path, obj):
    import json
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    import json
    with open(path) as f:
        return json.load(f)
