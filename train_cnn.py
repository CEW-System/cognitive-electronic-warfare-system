"""Pipeline 1: CNN modulation classifier on the known classes."""
import argparse, json, os, math
import numpy as np
import torch
import torch.nn as nn
from common import ResNet1D, get_device, predict_logits, set_seed, save_json


def augment_iq(x, rng):
    # x: (2,1024) float32 tensor on CPU
    # random phase rotation
    if rng.random() < 0.7:
        theta = torch.tensor(rng.uniform(-math.pi, math.pi), dtype=x.dtype)
        c, s = torch.cos(theta), torch.sin(theta)
        i, q = x[0].clone(), x[1].clone()
        x = torch.stack([i * c - q * s, i * s + q * c])
    # small frequency offset
    if rng.random() < 0.7:
        n = x.shape[-1]
        t = torch.arange(n, dtype=x.dtype)
        f_off = torch.tensor(rng.uniform(-0.01, 0.01), dtype=x.dtype)
        phi = 2 * math.pi * f_off * t
        c, s = torch.cos(phi), torch.sin(phi)
        i, q = x[0], x[1]
        x = torch.stack([i * c - q * s, i * s + q * c])
    # random time shift
    if rng.random() < 0.5:
        shift = int(rng.integers(-64, 65))
        x = torch.roll(x, shifts=shift, dims=-1)
    # AWGN
    if rng.random() < 0.5:
        snr_db = rng.uniform(0, 20)
        sig_pow = x.pow(2).mean().clamp_min(1e-9)
        noise_pow = sig_pow / (10 ** (snr_db / 10))
        x = x + torch.randn_like(x) * torch.sqrt(noise_pow)
    # renormalize
    rms = torch.sqrt((x ** 2).sum(dim=0).mean()).clamp_min(1e-9)
    return x / rms


class AugDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, idx, augment=False, seed=0):
        self.X, self.y, self.idx = X, y, idx
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        x = self.X[j].float().clone()
        if self.augment:
            x = augment_iq(x, self.rng)
        return x, int(self.y[j])


def evaluate(model, X, y, idx, dev, bs=512):
    logits = predict_logits(model, X, idx, dev, bs=bs)
    pred = logits.argmax(1)
    acc = (pred == y[idx]).mean() if len(idx) else 0.0
    return acc, pred, logits


def fit_temperature(logits, labels, max_iter=200):
    # logits/labels are numpy
    import torch.nn.functional as F
    device = 'cpu'
    logit_t = torch.tensor(logits, dtype=torch.float32, device=device)
    label_t = torch.tensor(labels, dtype=torch.long, device=device)
    T = torch.nn.Parameter(torch.ones(1, device=device))
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=max_iter)
    nll = nn.CrossEntropyLoss()
    def closure():
        opt.zero_grad()
        loss = nll(logit_t / T.clamp_min(0.05), label_t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(T.detach().clamp_min(0.05).cpu().item())


def ece_score(probs, labels, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(np.float32)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i+1])
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def plot_confusion(cm, classes, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(8, len(classes)*0.4), max(6, len(classes)*0.35)))
    im = ax.imshow(cm, interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
           xticklabels=classes, yticklabels=classes, ylabel='True', xlabel='Predicted',
           title='Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_snr(snrs, accs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(snrs, accs, marker='o')
    ax.set_xlabel('SNR (dB)'); ax.set_ylabel('Accuracy'); ax.set_title('Per-SNR Accuracy'); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--out_ckpt", default="ckpt/cnn.pt")
    p.add_argument("--reports", default="reports")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out_ckpt) or '.', exist_ok=True)
    os.makedirs(a.reports, exist_ok=True)
    set_seed(a.seed)

    dev = get_device()
    meta = json.load(open(f"{a.data}/meta.json"))
    K = len(meta["known"])
    X = torch.from_numpy(np.load(f"{a.data}/Xk.npy"))               # float16 on CPU
    y = np.load(f"{a.data}/yk.npy").astype(np.int64)
    snr = np.load(f"{a.data}/snrk.npy")
    split = np.load(f"{a.data}/split.npy")
    tr, va, te = [np.where(split == i)[0] for i in range(3)]

    model = ResNet1D(K).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = max(1, a.epochs * int(math.ceil(len(tr) / a.bs)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    train_ds = AugDataset(X, np.array(y), tr, augment=not a.no_augment, seed=a.seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=a.bs, shuffle=True, num_workers=0)

    best = -1.0
    bad = 0
    history = []
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        nseen = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(dev).float(), torch.as_tensor(yb, device=dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(yb)
            nseen += len(yb)
        val_acc, _, _ = evaluate(model, X, y, va, dev)
        rec = {"epoch": ep+1, "loss": tot/max(1,nseen), "val_acc": float(val_acc)}
        history.append(rec)
        print(f"epoch {ep+1:02d} loss {rec['loss']:.4f} val_acc {val_acc:.4f}")
        if val_acc > best:
            best = val_acc; bad = 0
            torch.save({"state": model.state_dict(), "classes": meta["known"], "config": vars(a)}, a.out_ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stopping at epoch {ep+1}")
                break

    ck = torch.load(a.out_ckpt, map_location=dev)
    model.load_state_dict(ck["state"])
    # validation logits for temperature scaling
    _, _, va_logits = evaluate(model, X, y, va, dev)
    T = fit_temperature(va_logits, y[va])
    # test
    test_acc, pred, te_logits = evaluate(model, X, y, te, dev)
    probs_raw = torch.softmax(torch.tensor(te_logits), dim=1).numpy()
    probs_cal = torch.softmax(torch.tensor(te_logits)/T, dim=1).numpy()
    ece_before = ece_score(probs_raw, y[te])
    ece_after = ece_score(probs_cal, y[te])
    print(f"\nTEST overall accuracy: {test_acc:.4f}")
    # per-SNR
    snr_rows = []
    for s in sorted(set(snr[te].tolist())):
        m = snr[te] == s
        acc_s = float((pred[m] == y[te][m]).mean()) if m.any() else 0.0
        snr_rows.append({"snr": int(s), "acc": acc_s, "n": int(m.sum())})
        print(f"  SNR {int(s):+3d} dB: {acc_s:.3f} (n={int(m.sum())})")

    # confusion matrix
    cm = np.zeros((K, K), dtype=int)
    for t, p_ in zip(y[te], pred):
        cm[t, p_] += 1
    plot_confusion(cm, meta['known'], os.path.join(a.reports, 'cnn_confusion.png'))
    plot_per_snr([r['snr'] for r in snr_rows], [r['acc'] for r in snr_rows], os.path.join(a.reports, 'cnn_per_snr.png'))

    metrics = {
        "best_val_acc": float(best),
        "test_acc": float(test_acc),
        "temperature": float(T),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "per_snr": snr_rows,
        "history": history,
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
    }
    save_json(os.path.join(a.reports, 'cnn_metrics.json'), metrics)
    save_json('ckpt/calibration.json', {"temperature": float(T), "ece_before": ece_before, "ece_after": ece_after})
    # also save confusion as csv
    import csv
    with open(os.path.join(a.reports, 'cnn_confusion.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['true\\pred'] + meta['known'])
        for i, row in enumerate(cm):
            w.writerow([meta['known'][i]] + row.tolist())
    print(f"temperature={T:.3f} ECE before={ece_before:.4f} after={ece_after:.4f}")
    print(f"saved reports to {a.reports}/")


if __name__ == "__main__":
    main()
