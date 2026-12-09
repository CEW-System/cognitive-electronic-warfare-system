"""Pipeline 2: OpenMax + baselines for open-set recognition."""
import argparse, json, os, pickle
import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score


class OpenMax:
    def __init__(self, tail=100, alpha=5):
        self.tail, self.alpha = tail, alpha

    def fit(self, logits, y):
        K = logits.shape[1]
        self.mav = np.zeros((K, K), dtype=np.float64)
        self.wb = np.zeros((K, 2), dtype=np.float64)  # (shape, scale)
        pred = logits.argmax(1)
        from scipy.stats import weibull_min
        for c in range(K):
            L = logits[(y == c) & (pred == c)]
            if len(L) < 5:
                # fallback: use all samples of class
                L = logits[y == c]
            if len(L) == 0:
                self.mav[c] = 0
                self.wb[c] = (1.0, 1.0)
                continue
            self.mav[c] = L.mean(0)
            d = np.linalg.norm(L - self.mav[c], axis=1)
            tail = np.sort(d)[-min(self.tail, len(d)):]
            tail = np.maximum(tail, 1e-6)
            try:
                shape, _, scale = weibull_min.fit(tail, floc=0)
            except Exception:
                shape, scale = 1.0, float(np.mean(tail) + 1e-6)
            self.wb[c] = (max(shape, 1e-3), max(scale, 1e-6))
        return self

    def predict(self, logits):
        """Returns (N, K+1) probabilities; last column is P(unknown)."""
        N, K = logits.shape
        alpha = min(self.alpha, K)
        order = np.argsort(-logits, 1)[:, :alpha]
        ws = np.ones((N, K), dtype=np.float64)
        rows = np.arange(N)
        for r in range(alpha):
            c = order[:, r]
            d = np.linalg.norm(logits - self.mav[c], axis=1)
            shape, scale = self.wb[c, 0], self.wb[c, 1]
            w = 1 - np.exp(-((d / scale) ** shape))
            ws[rows, c] = 1 - ((alpha - r) / alpha) * w
        v_known = logits * ws
        v_unk = (logits * (1 - ws)).sum(1, keepdims=True)
        return softmax(np.concatenate([v_known, v_unk], 1), axis=1).astype(np.float32)


class SNRConditionedOpenMax:
    """Fit separate OpenMax per SNR bin; fallback to global."""
    def __init__(self, bins, tail=100, alpha=5):
        self.bins = [tuple(b) for b in bins]
        self.tail, self.alpha = tail, alpha
        self.models = {}
        self.global_model = OpenMax(tail=tail, alpha=alpha)

    def _bin_id(self, snr):
        for i, (lo, hi) in enumerate(self.bins):
            if lo <= snr <= hi:
                return i
        return -1

    def fit(self, logits, y, snr):
        self.global_model.fit(logits, y)
        for i, (lo, hi) in enumerate(self.bins):
            m = (snr >= lo) & (snr <= hi)
            if m.sum() < 50:
                continue
            om = OpenMax(self.tail, self.alpha)
            om.fit(logits[m], y[m])
            self.models[i] = om
        return self

    def predict(self, logits, snr=None):
        if snr is None:
            return self.global_model.predict(logits)
        out = np.zeros((len(logits), logits.shape[1] + 1), dtype=np.float32)
        for i in range(len(logits)):
            bid = self._bin_id(int(snr[i]))
            model = self.models.get(bid, self.global_model)
            out[i] = model.predict(logits[i:i+1])[0]
        return out


def msp_score(logits):
    p = softmax(logits, axis=1)
    return 1 - p.max(1)

def energy_score(logits, T=1.0):
    # higher energy = more OOD in common convention? We'll use negative energy as known-score.
    # Return unknown score: -energy (so higher = more unknown)
    e = T * np.log(np.exp(logits / T).sum(1) + 1e-9)
    # normalize to [0,1]-ish by min-max later; use -e as unknownness proxy
    return -e

def mahalanobis_score(train_logits, train_y, test_logits):
    K = train_logits.shape[1]
    means = []
    for c in range(K):
        L = train_logits[train_y == c]
        means.append(L.mean(0) if len(L) else np.zeros(K))
    means = np.stack(means)
    # shared covariance
    centered = np.concatenate([train_logits[train_y == c] - means[c] for c in range(K) if (train_y==c).any()], axis=0)
    cov = np.cov(centered.T) + np.eye(K) * 1e-3
    inv = np.linalg.pinv(cov)
    # score = min mahalanobis distance
    scores = np.zeros(len(test_logits))
    for i, v in enumerate(test_logits):
        d = ((means - v) @ inv) * (means - v)
        scores[i] = np.sqrt(np.maximum(d.sum(1).min(), 0))
    return scores


def auc_and_fpr95(known_scores, unk_scores):
    # scores: higher = more unknown
    y_true = np.concatenate([np.zeros(len(known_scores)), np.ones(len(unk_scores))])
    y_score = np.concatenate([known_scores, unk_scores])
    if len(np.unique(y_true)) < 2:
        return float('nan'), float('nan')
    auroc = roc_auc_score(y_true, y_score)
    # FPR@95TPR
    thr = np.quantile(unk_scores, 0.05)  # 95% of unknowns above this
    fpr = (known_scores >= thr).mean()
    return float(auroc), float(fpr)


def eval_split(name, mask_k, mask_u, score_k, score_u):
    sk, su = score_k[mask_k], score_u[mask_u]
    auroc, fpr95 = auc_and_fpr95(sk, su)
    return {"name": name, "n_known": int(mask_k.sum()), "n_unknown": int(mask_u.sum()), "auroc": auroc, "fpr95": fpr95}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/processed')
    p.add_argument('--ckpt', default='ckpt/cnn.pt')
    p.add_argument('--out', default='reports')
    p.add_argument('--tail', type=int, default=100)
    p.add_argument('--alpha', type=int, default=5)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs('ckpt', exist_ok=True)
    from common import ResNet1D, get_device, predict_logits, save_json

    dev = get_device()
    meta = json.load(open(f"{args.data}/meta.json"))
    K = len(meta['known'])
    X = torch.from_numpy(np.load(f"{args.data}/Xk.npy"))
    y = np.load(f"{args.data}/yk.npy")
    snr = np.load(f"{args.data}/snrk.npy")
    split = np.load(f"{args.data}/split.npy")
    Xu = torch.from_numpy(np.load(f"{args.data}/Xu.npy"))
    snru = np.load(f"{args.data}/snru.npy")
    va, te = np.where(split == 1)[0], np.where(split == 2)[0]

    model = ResNet1D(K).to(dev)
    ck = torch.load(args.ckpt, map_location=dev)
    model.load_state_dict(ck['state'])
    Lva = predict_logits(model, X, va, dev)
    Lte = predict_logits(model, X, te, dev)
    Lun = predict_logits(model, Xu, np.arange(len(Xu)), dev)

    om = OpenMax(tail=min(args.tail, max(10, len(va)//K//2)), alpha=args.alpha).fit(Lva, y[va])
    snr_bins = [(-20,-1),(0,9),(10,30)]
    om_snr = SNRConditionedOpenMax(snr_bins, tail=om.tail, alpha=args.alpha).fit(Lva, y[va], snr[va])
    pickle.dump(om, open('ckpt/openmax.pkl','wb'))
    pickle.dump(om_snr, open('ckpt/openmax_snr.pkl','wb'))

    pu_k = om.predict(Lte)[:,-1]; pu_u = om.predict(Lun)[:,-1]
    pus_k = om_snr.predict(Lte, snr[te])[:,-1]; pus_u = om_snr.predict(Lun, snru)[:,-1]
    msp_k, msp_u = msp_score(Lte), msp_score(Lun)
    eng_k, eng_u = energy_score(Lte), energy_score(Lun)
    maha_k = mahalanobis_score(Lva, y[va], Lte)
    maha_u = mahalanobis_score(Lva, y[va], Lun)

    methods = {
        'openmax': (pu_k, pu_u),
        'openmax_snr': (pus_k, pus_u),
        'msp': (msp_k, msp_u),
        'energy': (eng_k, eng_u),
        'mahalanobis': (maha_k, maha_u),
    }
    bands = [('all', -99), ('snr>=0', 0), ('snr>=10', 10)]
    rows = []
    for mname, (sk, su) in methods.items():
        for bname, lo in bands:
            mk, mu = snr[te] >= lo, snru >= lo
            r = eval_split(f'{mname}/{bname}', mk, mu, sk, su)
            r['method'] = mname; r['band'] = bname
            rows.append(r)

    # threshold from val
    va_probs = om.predict(Lva)[:,-1]
    thr = float(np.quantile(va_probs, 0.95))
    # detection rates at threshold
    for bname, lo in bands:
        mk, mu = snr[te] >= lo, snru >= lo
        rows.append({'method':'openmax','band':bname,'name':f'openmax/{bname}/rates',
                     'tpr_unknown': float((pu_u[mu] > thr).mean()) if mu.any() else None,
                     'fpr_known': float((pu_k[mk] > thr).mean()) if mk.any() else None,
                     'threshold': thr})

    save_json('ckpt/openmax_thr.json', {'t_unk': thr, 'tail': om.tail, 'alpha': args.alpha})
    save_json(os.path.join(args.out,'openmax_metrics.json'), {'threshold': thr, 'rows': rows})
    # print summary
    print(f"threshold P(unknown)={thr:.3f} (val 95% quantile)")
    for r in rows:
        if 'auroc' in r:
            print(f"{r['method']:12s} {r['band']:7s} AUROC={r['auroc']:.3f} FPR@95={r['fpr95']:.3f} n_k={r['n_known']} n_u={r['n_unknown']}")
    print(f"saved {args.out}/openmax_metrics.json")

if __name__ == '__main__':
    main()
