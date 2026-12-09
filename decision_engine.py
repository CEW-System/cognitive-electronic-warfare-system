"""Decision engine: chains CNN -> OpenMax -> Transformer -> LSTM and logs a response.

Receive-only: COUNTER is only a *logged recommendation*. Nothing is transmitted.
"""
import json, pickle, time, threading
from collections import deque
from pathlib import Path
import numpy as np
import torch
from common import ResNet1D, get_device, normalize_iq_batch
from hop_transformer import HopTransformer, predict_next, N_CH
from threat_lstm import ThreatLSTM, T

# Mission-specific prior risk per modulation (0..1). EDIT THIS for your scenario.
THREAT_PRIOR = {"FM": 0.2, "AM-DSB-WC": 0.2, "AM-DSB-SC": 0.2, "BPSK": 0.4, "QPSK": 0.4}
DEFAULT_PRIOR = 0.3


def dominant_channel(iq, n_ch=N_CH):
    """Hop token = index of the strongest of n_ch equal sub-bands in this window's spectrum."""
    x = np.asarray(iq)[:1024]
    psd = np.abs(np.fft.fftshift(np.fft.fft(x))) ** 2
    n = len(psd) // n_ch * n_ch
    return int(psd[:n].reshape(n_ch, -1).sum(1).argmax())


def estimate_snr_db(iq):
    x = np.asarray(iq)[:1024]
    psd = np.abs(np.fft.fft(x)) ** 2
    noise = np.median(psd) + 1e-12
    sig = np.maximum(psd - noise, 0).sum()
    return float(10 * np.log10(sig / (noise * len(psd)) + 1e-9))


class Engine:
    def __init__(self, ckpt="ckpt", dev=None):
        self.dev = get_device(dev)
        self.ckpt = Path(ckpt)
        self.lock = threading.Lock()
        self._load()

    def _load(self):
        dev = self.dev
        ck = torch.load(self.ckpt / "cnn.pt", map_location=dev)
        self.classes = ck["classes"]
        self.cnn = ResNet1D(len(self.classes)).to(dev).eval()
        self.cnn.load_state_dict(ck["state"])
        with open(self.ckpt / "openmax.pkl", "rb") as f:
            try:
                self.om = pickle.load(f)
            except Exception:
                # fallback: if saved from __main__
                import openmax as _om
                import sys
                sys.modules['__main__'].OpenMax = _om.OpenMax
                sys.modules['__main__'].SNRConditionedOpenMax = _om.SNRConditionedOpenMax
                f.seek(0)
                self.om = pickle.load(f)
        self.t_unk = float(json.load(open(self.ckpt / "openmax_thr.json"))["t_unk"])
        self.hop = HopTransformer().to(dev).eval()
        self.hop.load_state_dict(torch.load(self.ckpt / "hop.pt", map_location=dev))
        self.lstm = ThreatLSTM().to(dev).eval()
        self.lstm.load_state_dict(torch.load(self.ckpt / "lstm.pt", map_location=dev))
        self.calib_T = 1.0
        cal = self.ckpt / 'calibration.json'
        if cal.exists():
            try:
                self.calib_T = float(json.load(open(cal)).get('temperature', 1.0))
            except Exception:
                self.calib_T = 1.0
        self.reset_state()

    def reset_state(self):
        self.hops, self.hits, self.feats = deque(maxlen=32), deque(maxlen=8), deque(maxlen=T)
        self.last_pred, self.floor_db, self.log = None, None, []

    def _preprocess(self, iq):
        iq = np.asarray(iq, dtype=np.complex64).reshape(-1)[:1024]
        if len(iq) < 1024:
            iq = np.pad(iq, (0, 1024-len(iq)))
        x = np.stack([iq.real, iq.imag]).astype(np.float32)  # (2,1024)
        x = torch.from_numpy(x)
        rms = torch.sqrt((x**2).sum(dim=0).mean()).clamp_min(1e-9)
        x = (x / rms).unsqueeze(0)  # (1,2,1024)
        return x, iq

    @torch.no_grad()
    def process(self, iq):
        with self.lock:
            return self._process_locked(iq)

    def _process_locked(self, iq):
        t0 = time.perf_counter()
        x, iq = self._preprocess(iq)
        logits = self.cnn(x.to(self.dev)).cpu().numpy()
        logits = logits / max(self.calib_T, 1e-3)
        probs = self.om.predict(logits)[0]
        p_unk, k = float(probs[-1]), int(probs[:-1].argmax())
        name, conf = self.classes[k], float(probs[:-1].max())
        ch = dominant_channel(iq)
        if self.last_pred is not None:
            self.hits.append(float(self.last_pred == ch))
        self.hops.append(ch)
        next_ch = None
        if len(self.hops) >= 8:
            next_ch = int(predict_next(self.hop, list(self.hops), self.dev).argmax())
        self.last_pred = next_ch
        hop_rate = float(np.mean(self.hits)) if self.hits else 0.0
        p_db = float(10 * np.log10((np.abs(iq) ** 2).mean() + 1e-12))
        self.floor_db = p_db if self.floor_db is None else min(self.floor_db + 0.01, p_db)
        feat = [conf, p_unk, float(np.clip((estimate_snr_db(iq) + 20) / 50, 0, 1)),
                float(np.clip((p_db - self.floor_db) / 30, 0, 1)), THREAT_PRIOR.get(name, DEFAULT_PRIOR), hop_rate]
        self.feats.append(feat)
        seq = list(self.feats)
        seq = [seq[0]] * (T - len(seq)) + seq
        threat = int(self.lstm(torch.tensor([seq], dtype=torch.float32, device=self.dev)).argmax(1).item())
        kind = "unknown" if p_unk >= self.t_unk else ("known" if threat > 0 else "non-threatening")
        action = self.decide(kind, threat)
        res = dict(ts=time.strftime("%H:%M:%S"), kind=kind, cls=name, conf=conf, p_unknown=p_unk,
                   threat=threat, next_channel=next_ch, hop_rate=hop_rate, action=action,
                   class_probs=dict(zip(self.classes, probs[:-1].round(3).tolist())),
                   latency_ms=(time.perf_counter() - t0) * 1000)
        self.log.append(res)
        return res

    @staticmethod
    def decide(kind, threat):
        if kind == "unknown":
            return "ALERT" if threat == 2 else "MONITOR"
        if threat == 0:
            return "IGNORE"
        return "COUNTER" if threat == 2 else "MONITOR"  # COUNTER = logged recommendation only


if __name__ == "__main__":
    eng = Engine()
    rng = np.random.default_rng(0)
    for _ in range(20):
        iq = (rng.normal(size=1024) + 1j * rng.normal(size=1024)).astype(np.complex64)
        r = eng.process(iq)
        print(f"{r['ts']} {r['kind']:15s} {r['cls']:10s} p_unk={r['p_unknown']:.2f} "
              f"threat={r['threat']} -> {r['action']:8s} ({r['latency_ms']:.1f} ms)")
