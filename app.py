"""
COGNITIVE ELECTRONIC WARFARE — Live RF Monitoring Console
Single-screen, dense, military-grade dashboard (MacBook Air M2 friendly).
Live updates via st.fragment(run_every=...).

Sources: Simulation (synthetic), File replay (.npy/.cfile), GNU Radio ZMQ.
Receive-only: COUNTER is only a logged recommendation. Nothing is transmitted.

Run: streamlit run app.py
"""

import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stream_bridge import ZMQIQReceiver, is_csv_iq_file, load_iq_file

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    layout="wide",
    page_title="CEW Command Center",
    page_icon="📡",
    initial_sidebar_state="collapsed",
    menu_items={
        "Get help": None,
        "Report a bug": None,
        "About": "CEW Live RF Console — receive-only demo. COUNTER is a logged recommendation only.",
    },
)

BG = "#090A0F"
CARD = "#12151E"
BORDER = "#2A2E36"
CYAN = "#00E5FF"
AMBER = "#FFB300"
RED = "#FF2A2A"
GREEN = "#00E676"
MAGENTA = "#FF4FD8"
TEXT = "#E8EDF2"
MUTED = "#98A3AE"
GRID = "#232834"

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
SOURCES = ["Simulation", "File replay", "GNU Radio ZMQ"]
IQ_SUFFIXES = {".npy", ".cfile", ".cf32", ".fc32", ".raw", ".iq", ".bin", ".cu8", ".cs16", ".s16", ".u8", ".csv"}

# -----------------------------------------------------------------------------
# Styling (dark console + visible Streamlit toolbar: Deploy + ⋮ menu)
# -----------------------------------------------------------------------------
st.markdown(
    f"""
<style>
#MainMenu {{ visibility: visible; }}
footer {{ visibility: hidden; }}
[data-testid="stHeader"] {{
    background: rgba(9,10,15,0.94);
    border-bottom: 1px solid #171C26;
    backdrop-filter: blur(6px);
}}
[data-testid="stToolbar"] {{ background: transparent; right: 0.5rem; }}
[data-testid="stAppDeployButton"] button,
[data-testid="stMainMenu"] button {{ color: #C9D2DC; }}
[data-testid="stAppDeployButton"] button:hover,
[data-testid="stMainMenu"] button:hover {{ color: {CYAN}; background: rgba(0,229,255,0.10); }}
.block-container {{
    padding-top: 3.85rem !important;
    padding-bottom: 0rem !important;
    padding-left: 0.9rem !important;
    padding-right: 0.9rem !important;
    max-width: 100% !important;
    max-height: 100vh;
    overflow-y: auto;
    overflow-x: hidden;
    scrollbar-width: none;
}}
.block-container::-webkit-scrollbar {{ display: none; }}
div[data-testid="stVerticalBlock"] {{ gap: 0.38rem; }}
div[data-testid="stHorizontalBlock"] {{ gap: 0.45rem; }}
[data-testid="stSidebar"] {{ background:#0E1118; border-right:1px solid {BORDER}; }}
[data-testid="stSidebar"] * {{ color:{TEXT}; }}
.stApp {{ background:{BG}; color:{TEXT}; }}

/* compact ops navbar */
.st-key-ops_bar {{
    background:#0D1119; border:1px solid #1E2430; border-radius:6px;
    padding:4px 8px 4px 8px;
}}
.st-key-ops_bar div[data-testid="stVerticalBlock"] {{ gap: 0.1rem; }}
.st-key-ops_bar button, .st-key-ops_bar div[data-testid="stPopover"] button {{
    min-height: 1.95rem; padding: 0.1rem 0.55rem; font-size: 0.72rem;
    border-radius: 4px; font-weight: 700; letter-spacing: 0.03em;
}}
.st-key-ops_bar div[data-testid="stSegmentedControl"] button {{
    font-size: 0.70rem; padding: 0.05rem 0.5rem; min-height: 1.95rem; font-weight: 700;
}}
.st-key-ops_bar div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
    min-height: 1.95rem; font-size: 0.72rem;
}}
.st-key-ops_bar label {{ display: none; }}
.st-key-stop_ops button {{ background:#2A1114 !important; border-color:#6A2328 !important; color:#FF6B6B !important; }}
.st-key-start_ops button {{ background:#0E2A1D !important; border-color:#1E5B3E !important; color:{GREEN} !important; }}
.ops-hint {{ color:{MUTED}; font-size:0.68rem; letter-spacing:0.10em; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; padding-top:4px; }}

.cew-card, [class*="st-key-card_"] {{ background:{CARD}; border:1px solid {BORDER}; border-radius:6px; padding:8px 11px; margin:0; box-sizing:border-box; align-self:stretch !important; }}
[class*="st-key-card_"] div[data-testid="stVerticalBlock"] {{ gap:0.1rem; }}
.st-key-card_decision {{ min-height:217px !important; }}
.cew-title {{ color:#E2E9F1; font-size:0.74rem; font-weight:700; letter-spacing:0.03em; text-transform:uppercase; line-height:1.25; margin-bottom:2px; overflow-wrap:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
.cmd-title {{ font-size:1.2rem; font-weight:900; letter-spacing:0.04em; margin:0; line-height:1.05; color:{TEXT}; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
.status-chip {{
    display:flex; flex-direction:column; justify-content:center; gap:3px;
    width:100%; min-height:3.15rem; padding:7px 10px; box-sizing:border-box;
    background:#0D1119; border:1px solid {BORDER}; border-radius:6px;
    margin-bottom:0.75rem;
}}
.status-chip-label {{
    color:{MUTED}; font-size:0.59rem; font-weight:700; letter-spacing:0.09em;
    line-height:1.1; text-transform:uppercase;
}}
.status-chip-value {{
    font-size:0.82rem; font-weight:800; line-height:1.15; white-space:nowrap;
}}
.st-key-card_det .cew-title, .st-key-card_log .cew-title {{
    color:#FFFFFF; font-size:0.90rem; font-weight:800; letter-spacing:0.07em;
    margin-bottom:7px; padding-bottom:6px; border-bottom:1px solid {BORDER};
}}
.dashboard-heading {{
    margin:0 0 0.5rem; padding:0.2rem 0 0.65rem;
    border-bottom:1px solid {BORDER}; color:{TEXT};
    font:900 1.25rem/1.1 ui-monospace,SFMono-Regular,Menlo,monospace;
    letter-spacing:0.04em;
}}
.st-key-card_det, .st-key-card_log {{ min-height:235px; }}
.dot {{ display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:6px; vertical-align:middle; box-shadow:0 0 0 rgba(0,230,118,0.8); animation:pulse 1.2s infinite; }}
@keyframes pulse {{ 0% {{ box-shadow:0 0 0 0 rgba(0,230,118,0.8); opacity:1; }} 70% {{ box-shadow:0 0 0 7px rgba(0,230,118,0); opacity:0.45; }} 100% {{ box-shadow:0 0 0 0 rgba(0,230,118,0); opacity:1; }} }}
.decision-big {{ font-size:2.2rem; font-weight:900; line-height:1; margin:4px 0 6px 0; letter-spacing:0.03em; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
.decision-sub {{ font-size:0.7rem; color:{MUTED}; margin-bottom:8px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
.alert-box {{ border-top:1px solid #232834; padding-top:6px; margin-top:4px; min-height:56px; }}
.alert-row {{ font-size:0.65rem; padding:3px 0; border-bottom:1px solid #1E2430; line-height:1.25; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
.alert-row:last-child {{ border-bottom:none; }}
div[data-testid="stPlotlyChart"] {{ margin-bottom:0px; }}
div[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:4px; overflow:hidden; }}
.small-muted {{ color:{MUTED}; font-size:0.66rem; }}
.empty-state {{ height:140px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:5px;
    border:1px dashed #2E3542; border-radius:4px; background:linear-gradient(180deg, rgba(0,229,255,0.025), rgba(0,0,0,0)); }}
.empty-ico {{ color:#435063; font-size:1.25rem; line-height:1; }}
.empty-title {{ color:#E2E9F1; font-size:0.70rem; font-weight:800; letter-spacing:0.10em; }}
.empty-hint {{ color:#7C8794; font-size:0.66rem; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
.empty-hint b {{ color:{CYAN}; }}
</style>
""",
    unsafe_allow_html=True,
)

MODS = ["QPSK", "16QAM", "BPSK", "8PSK", "FM", "GMSK", "64QAM", "OOK", "AM-DSB"]


# -----------------------------------------------------------------------------
# Frame model + sources
# -----------------------------------------------------------------------------
@dataclass
class RFFrame:
    ts: str
    iq: np.ndarray
    spectrum: np.ndarray
    freq_mhz: float
    modulation: str
    confidence: float
    unknown_pct: float
    threat_label: str
    threat_pct: float
    decision: str
    latency_ms: int
    samples_per_sec: float
    center_mhz: float
    sample_rate_msps: float
    source: str
    source_label: str = ""


def _decide(unknown_pct: float, threat_label: str, tick: int) -> str:
    if threat_label == "LOW":
        return "IGNORE" if (tick % 7 == 0) else "MONITOR"
    if threat_label == "HIGH":
        # Mirrors decision_engine.decide(): unknown + hostile -> ALERT;
        # known + hostile -> COUNTER (logged recommendation only, never TX).
        return "ALERT" if unknown_pct >= 70.0 else "COUNTER"
    return "MONITOR"


def spectrum_of(iq: np.ndarray) -> tuple[np.ndarray, float]:
    """Windowed FFT -> normalized dB spectrum (0 dB = peak) + peak bin index."""
    n = len(iq)
    w = np.hanning(n)
    X = np.fft.fftshift(np.fft.fft(iq * w))
    s = 20 * np.log10(np.abs(X) + 1e-9)
    s = (s - s.max()).astype(np.float32)
    return s, int(np.argmax(s))


class MockDataSource:
    """Synthetic moving RF source for live demo (receive-only monitoring)."""

    def __init__(self):
        self.rng = np.random.default_rng(42)
        self.tick = 0
        self.phase = 0.0

    def next_frame(self, center_mhz: float, sample_rate_msps: float, window: int, source: str, label: str = "") -> RFFrame:
        self.tick += 1
        n = int(window)
        sr = sample_rate_msps * 1e6
        t = np.arange(n) / max(sr, 1)

        sweep = -0.38 + 0.76 * ((self.tick % 160) / 160.0)
        hop_seq = [-0.30, -0.10, 0.08, 0.26, 0.34, 0.14, -0.18]
        hop = hop_seq[(self.tick // 5) % len(hop_seq)]
        micro = 0.04 * np.sin(self.tick / 7.0)
        f1 = (sweep + micro) * sr * 0.45
        f2 = hop * sr * 0.35
        f3 = (0.18 * np.sin(self.tick / 15.0)) * sr * 0.20

        sig = 0.90 * np.exp(1j * (2 * np.pi * f1 * t + self.phase))
        sig += 0.55 * np.exp(1j * (2 * np.pi * f2 * t + self.tick * 0.25))
        sig += 0.18 * np.exp(1j * (2 * np.pi * f3 * t + 0.4))
        noise = 0.14 * (self.rng.normal(size=n) + 1j * self.rng.normal(size=n))
        iq = (sig + noise).astype(np.complex64)
        self.phase += 0.18

        spectrum, peak_idx = spectrum_of(iq)
        freq_mhz = center_mhz + ((peak_idx / max(1, len(spectrum) - 1)) - 0.5) * sample_rate_msps

        unknown_pct = float(np.clip(68 + 18 * np.sin(self.tick / 10.0) + self.rng.normal() * 4, 2, 98))
        threat_pct = float(np.clip(72 + 20 * np.sin(self.tick / 12.0 + 0.8) + self.rng.normal() * 3, 5, 99))
        threat_label = "HIGH" if threat_pct >= 67 else ("MEDIUM" if threat_pct >= 34 else "LOW")
        decision = _decide(unknown_pct, threat_label, self.tick)
        modulation = MODS[(self.tick // 6 + int(unknown_pct) // 10) % len(MODS)]
        confidence = float(np.clip(0.93 - (unknown_pct / 220.0) + self.rng.normal() * 0.03, 0.15, 0.99))
        latency_ms = int(np.clip(42 + 7 * np.sin(self.tick / 5.0) + self.rng.normal() * 2, 18, 95))
        if source == "GNU Radio ZMQ":
            latency_ms = min(140, latency_ms + 8)
        elif source == "File replay":
            latency_ms = max(12, latency_ms - 5)

        return RFFrame(
            ts=datetime.now().strftime("%H:%M:%S.%f")[:-3],
            iq=iq, spectrum=spectrum, freq_mhz=float(freq_mhz),
            modulation=modulation, confidence=confidence,
            unknown_pct=unknown_pct, threat_label=threat_label, threat_pct=threat_pct,
            decision=decision, latency_ms=latency_ms,
            samples_per_sec=sample_rate_msps * 1_000_000,
            center_mhz=center_mhz, sample_rate_msps=sample_rate_msps,
            source=source, source_label=label or source.upper(),
        )


class ReplaySource:
    """Cycles windows from a recorded IQ file (.npy / .cfile / .cu8 / .cs16)."""

    def __init__(self):
        self.path: Path | None = None
        self.iq: np.ndarray | None = None
        self.pos = 0
        self.error = ""

    def window(self, path: Path, window: int) -> np.ndarray | None:
        if self.path != path or self.iq is None:
            self.iq = np.asarray(load_iq_file(path)).reshape(-1)
            self.pos = 0
            self.path = path
        if self.iq.size == 0:
            self.error = "The selected file contains no IQ samples."
            return None
        if not np.all(np.isfinite(self.iq)):
            self.error = "The selected file contains non-finite IQ samples."
            return None
        if self.iq.size < window:
            self.iq = np.tile(self.iq, int(np.ceil(window / self.iq.size)))
        if self.pos + window > self.iq.size:
            self.pos = 0
        w = self.iq[self.pos:self.pos + window].copy()
        self.pos = (self.pos + window) % max(1, self.iq.size - window + 1)
        self.error = ""
        return w


class ZMQSource:
    """Receives complex float32 IQ from a GNU Radio ZMQ PUB sink."""

    def __init__(self):
        self.rx: ZMQIQReceiver | None = None
        self.addr: str | None = None
        self.last: np.ndarray | None = None
        self.status = "idle"
        self.detail = ""

    def window(self, addr: str, window: int) -> np.ndarray | None:
        try:
            if self.rx is None or self.addr != addr:
                if self.rx is not None:
                    self.rx.close()
                self.rx = ZMQIQReceiver(addr, timeout_ms=120)
                self.addr = addr
            w = self.rx.recv_window(window)
            if w is not None and len(w) == window:
                self.last = w
                self.status = "streaming"
                self.detail = ""
                return w
            self.status = "waiting"
            self.detail = "no samples yet"
        except Exception as exc:  # missing pyzmq, bad address, ...
            self.status = "error"
            self.detail = str(exc)
            self.rx = None
        return None


def replay_files() -> list[str]:
    """All replay captures, relative to data/ (uploads/ included)."""
    files: list[str] = []
    for base in (DATA_DIR, UPLOAD_DIR):
        if not base.exists():
            continue
        for p in sorted(base.iterdir()):
            if (
                p.is_file()
                and p.suffix.lower() in IQ_SUFFIXES
                and (p.suffix.lower() != ".csv" or is_csv_iq_file(p))
            ):
                files.append(p.relative_to(DATA_DIR).as_posix())
    npy_stems = {str(Path(f).with_suffix("")) for f in files if f.lower().endswith(".npy")}
    return [f for f in files if not (f.lower().endswith(".cfile") and str(Path(f).with_suffix("")) in npy_stems)]


def save_upload(uploaded) -> str | None:
    """Persist an uploaded capture under data/uploads/ and return its relative name."""
    if uploaded is None:
        return None
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(uploaded.name).name).strip("._")
    if not safe:
        raise ValueError("Choose a file with a valid name.")
    if Path(safe).suffix.lower() not in IQ_SUFFIXES:
        raise ValueError(f"Unsupported IQ file type: {Path(safe).suffix or '(no extension)'}")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    original = Path(safe)
    target = UPLOAD_DIR / safe
    suffix = 1
    while target.exists():
        target = UPLOAD_DIR / f"{original.stem}_{suffix}{original.suffix}"
        suffix += 1
    target.write_bytes(uploaded.getbuffer())
    try:
        samples = np.asarray(load_iq_file(target)).reshape(-1)
    except (OSError, ValueError, EOFError) as exc:
        target.unlink(missing_ok=True)
        raise ValueError(f"Could not read {safe}: {exc}") from exc
    if samples.size == 0:
        target.unlink(missing_ok=True)
        raise ValueError(f"{safe} contains no IQ samples.")
    if not np.all(np.isfinite(samples)):
        target.unlink(missing_ok=True)
        raise ValueError(f"{safe} contains non-finite IQ samples.")
    return target.relative_to(DATA_DIR).as_posix()


def _ema(key: str, value: float, alpha: float = 0.4) -> float:
    prev = float(st.session_state.get(key, value))
    out = alpha * float(value) + (1 - alpha) * prev
    st.session_state[key] = out
    return out


def frame_from_iq(iq: np.ndarray, center_mhz: float, sample_rate_msps: float,
                  source: str, label: str, sr_label: str = "") -> RFFrame:
    """Build a frame from real IQ: spectrum + heuristic signal metrics.

    Class labels here are lightweight feature heuristics for demo/replay use,
    not outputs of a trained model. Unknown/threat values are smoothed.
    """
    iq = np.asarray(iq, dtype=np.complex64)
    n = len(iq)
    spectrum, peak_idx = spectrum_of(iq)
    freq_mhz = center_mhz + ((peak_idx / max(1, n - 1)) - 0.5) * sample_rate_msps

    w = np.hanning(n)
    psd = np.abs(np.fft.fftshift(np.fft.fft(iq * w))) ** 2
    p = psd / max(float(psd.sum()), 1e-12)
    entropy = float(-np.sum(p * np.log2(p + 1e-12)) / np.log2(n))  # 0..1

    env = np.abs(iq)
    env_cv = float(env.std() / max(float(env.mean()), 1e-9))
    noise_floor = float(np.median(np.sort(spectrum)[: max(1, n // 2)]))
    snr_db = float(spectrum.max() - noise_floor)
    concentration = float(np.sort(p)[-16:].sum())

    unknown = float(np.clip(18 + 62 * entropy + 12 * min(env_cv, 1.5), 3, 96))
    threat = float(np.clip(2 + 58 * concentration + 10 * min(env_cv, 1.5) + 18 * min(snr_db / 50, 1), 2, 98))
    unknown = _ema("ema_unknown", unknown)
    threat = _ema("ema_threat", threat)

    if entropy > 0.82 and concentration < 0.30:
        modulation, confidence = "NOISE", 0.50 + 0.2 * entropy
    elif env_cv > 0.65:
        modulation, confidence = "AM-DSB", 0.52 + 0.2 * min(env_cv - 0.65, 0.3)
    elif concentration > 0.55:
        modulation, confidence = "GMSK", 0.45 + 0.35 * min(concentration, 0.4)
    elif entropy > 0.9:
        modulation, confidence = "QPSK", 0.44
    else:
        modulation, confidence = "16QAM", 0.40
    confidence = float(np.clip(confidence, 0.25, 0.88))

    threat_label = "HIGH" if threat >= 67 else ("MEDIUM" if threat >= 34 else "LOW")
    tick = int(st.session_state.get("tick", 0)) + 1
    decision = _decide(unknown, threat_label, tick)
    latency_ms = int(np.clip(30 + 0.6 * n / 1024 * 8 + (6 if source == "GNU Radio ZMQ" else 0), 12, 140))

    return RFFrame(
        ts=datetime.now().strftime("%H:%M:%S.%f")[:-3],
        iq=iq, spectrum=spectrum, freq_mhz=float(freq_mhz),
        modulation=modulation, confidence=confidence,
        unknown_pct=unknown, threat_label=threat_label, threat_pct=threat,
        decision=decision, latency_ms=latency_ms,
        samples_per_sec=sample_rate_msps * 1_000_000,
        center_mhz=center_mhz, sample_rate_msps=sample_rate_msps,
        source=source, source_label=label,
    )


@st.cache_resource
def get_mock_source() -> MockDataSource:
    return MockDataSource()


def get_replay_source() -> ReplaySource:
    if "replay_source" not in st.session_state:
        st.session_state["replay_source"] = ReplaySource()
    return st.session_state["replay_source"]


@st.cache_resource
def get_zmq_source() -> ZMQSource:
    return ZMQSource()


# -----------------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------------
def init_state():
    ss = st.session_state
    defaults = {
        "running": False,
        "tick": 0,
        "sweep": 0,
        "last_frame": None,
        "spectrum_hist": deque(maxlen=8),
        "waterfall": deque(maxlen=42),
        "detections": deque(maxlen=300),
        "logs": deque(maxlen=300),
        "alerts": deque(maxlen=30),
        "center_mhz": 433.92,
        "sample_rate_msps": 2.4,
        "window": 1024,
        "max_rows": 300,
        "refresh_ms": 400,
        "source": "Simulation",
        "src_seg": "Simulation",
        "replay_file": None,
        "zmq_addr": "tcp://127.0.0.1:5555",
        "zmq_status": "idle",
        "source_notice": "",
    }
    for k, v in defaults.items():
        ss.setdefault(k, v)
    if ss.replay_file is None:
        files = replay_files()
        ss.replay_file = files[0] if files else None


init_state()
ss = st.session_state
mock_src = get_mock_source()
replay_src = get_replay_source()
zmq_src = get_zmq_source()


def reset_live_buffers():
    ss.spectrum_hist.clear()
    ss.waterfall.clear()
    ss.last_frame = None
    for k in ("ema_unknown", "ema_threat"):
        ss.pop(k, None)


# -----------------------------------------------------------------------------
# Data tick
# -----------------------------------------------------------------------------
def tick_once():
    src = ss.source
    iq = None
    label = src.upper()
    ss.source_notice = ""

    if src == "File replay":
        files = replay_files()
        name = ss.replay_file if ss.replay_file in files else (files[0] if files else None)
        if name:
            ss.replay_file = name
            try:
                iq = replay_src.window(DATA_DIR / name, int(ss.window))
            except (OSError, ValueError, EOFError) as exc:
                replay_src.iq = None
                replay_src.path = None
                replay_src.error = str(exc)
            label = f"FILE · {name}"
            if replay_src.error:
                ss.source_notice = f"Cannot replay {name}: {replay_src.error}"
        else:
            ss.source_notice = "No IQ captures found. Upload a capture in File replay to begin."
        if iq is None and not ss.source_notice:
            ss.source_notice = "No IQ samples available in the selected file."
    elif src == "GNU Radio ZMQ":
        iq = zmq_src.window(ss.zmq_addr, int(ss.window))
        ss.zmq_status = zmq_src.status
        if iq is not None:
            label = "ZMQ · LIVE IQ"
        else:
            ss.source_notice = (
                f"No live IQ samples received ({zmq_src.status}: {zmq_src.detail}). "
                "Check the feed, address, and matching sample rate."
            )

    if iq is not None:
        frame = frame_from_iq(iq, ss.center_mhz, ss.sample_rate_msps, src, label)
        push_frame(frame)
    elif src == "Simulation":
        push_frame(mock_src.next_frame(ss.center_mhz, ss.sample_rate_msps, int(ss.window), src, label))
    else:
        ss.last_frame = None
        ss.spectrum_hist.clear()
        ss.waterfall.clear()


def push_frame(frame: RFFrame):
    ss.last_frame = frame
    ss.tick += 1
    ss.spectrum_hist.append(frame.spectrum)
    ss.waterfall.append(frame.spectrum)
    ss.detections.append({
        "Time": frame.ts, "Freq (MHz)": f"{frame.freq_mhz:.3f}", "Mod": frame.modulation,
        "Conf": f"{frame.confidence:.2f}", "Unk%": f"{frame.unknown_pct:.0f}%",
        "Threat": frame.threat_label, "Decision": frame.decision,
        "Input": frame.source, "Feed": frame.source_label,
    })
    dot = {"COUNTER": "RED", "ALERT": "RED", "MONITOR": "AMBER", "IGNORE": "GRAY"}.get(frame.decision, "GRAY")
    ss.logs.append({
        "Time": frame.ts, "Level": dot, "Action": frame.decision,
        "Detail": f"{frame.modulation} @ {frame.freq_mhz:.2f} MHz | unk {frame.unknown_pct:.0f}% | thr {frame.threat_label} | {frame.source_label}",
        "Input": frame.source,
    })
    if frame.decision in ("COUNTER", "ALERT") or (frame.threat_label == "HIGH" and frame.unknown_pct > 60):
        ss.alerts.append({
            "ts": frame.ts, "decision": frame.decision, "input": frame.source,
            "detail": f"{frame.modulation} {frame.freq_mhz:.2f} MHz  unk={frame.unknown_pct:.0f}%  thr={frame.threat_label}",
        })
    while len(ss.detections) > ss.max_rows:
        ss.detections.popleft()
    while len(ss.logs) > ss.max_rows:
        ss.logs.popleft()
    while len(ss.alerts) > ss.max_rows:
        ss.alerts.popleft()


# -----------------------------------------------------------------------------
# CSV exports
# -----------------------------------------------------------------------------
def detections_df(limit: int | None = None) -> pd.DataFrame:
    rows = list(ss.detections)
    if limit:
        rows = rows[-limit:]
    cols = ["Time", "Freq (MHz)", "Mod", "Conf", "Unk%", "Threat", "Decision", "Input", "Feed"]
    df = pd.DataFrame(rows, columns=cols)
    return df.iloc[::-1].reset_index(drop=True) if len(df) else df


def logs_df(limit: int | None = None) -> pd.DataFrame:
    rows = list(ss.logs)
    if limit:
        rows = rows[-limit:]
    df = pd.DataFrame(rows, columns=["Time", "Level", "Action", "Detail", "Input"])
    return df.iloc[::-1].reset_index(drop=True) if len(df) else df


def iq_df() -> pd.DataFrame:
    iq = ss.last_frame.iq if ss.last_frame is not None else np.zeros(0, dtype=np.complex64)
    return pd.DataFrame({"sample": np.arange(len(iq)), "i": np.real(iq), "q": np.imag(iq)})


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _on_iq_upload():
    """Called when a new IQ capture is uploaded (before the next rerun)."""
    try:
        rel = save_upload(st.session_state.get("iq_upload"))
    except (OSError, ValueError) as exc:
        st.session_state["upload_err"] = str(exc)
        return
    if not rel:
        st.session_state["upload_err"] = "Choose an IQ capture to upload."
        return
    st.session_state.replay_file = rel
    st.session_state.replay_pick = rel
    st.session_state["load_upload_now"] = True
    st.session_state["running"] = True
    st.session_state["upload_msg"] = rel


def render_zmq_guide():
    st.markdown("**LIVE RTL-SDR → CEW** · receive-only · real over-the-air I/Q")
    st.markdown(
        "1. Connect the antenna to the RTL-SDR and plug it into USB. This is receive-only; "
        "never connect a transmitter.\n"
        "2. In GNU Radio Companion, make this flowgraph:\n"
        "   **Osmocom Source (RTL-SDR) → ZMQ PUB Sink**. Set the source's center frequency "
        "and sample rate (e.g. 433.92 MHz and 2.4 MS/s).\n"
        "3. Set the ZMQ PUB Sink address to `tcp://127.0.0.1:5555`. Its input "
        "must be connected to the source's **complex** output. Run the flowgraph.\n"
        "4. Here, set **Center Freq** and **Sample Rate** to the same values, choose "
        "**GNU Radio ZMQ**, then press **START**."
    )
    with st.expander("GNU Radio Companion: build the flowgraph"):
        st.markdown(
            "In GNU Radio Companion, create a receive-only flowgraph with these two blocks:\n\n"
            "1. Add **Osmocom Source**. Choose your RTL-SDR device; set **Sample Rate** "
            "to `2.4e6` and **Ch0: Frequency** to `433.92e6` (or your locally permitted band).\n"
            "2. Add **ZMQ PUB Sink**. Set **Address** to `tcp://127.0.0.1:5555`. "
            "This block is a PUB sink; connect its input to the source's complex output.\n"
            "3. Click **Run**.\n"
            "4. Set the dashboard's center frequency and sample rate to those same values, "
            "select **GNU Radio ZMQ**, then press **START**."
        )
        st.caption("Use GNU Radio Companion's installed Python environment; the project's .venv may not include GNU Radio.")
    st.markdown("**No GNU Radio installed? Use the RTL-SDR bridge**")
    st.caption("Terminal 1 — install the RTL-SDR tools and start the receiver; leave it running.")
    st.code(
        "brew install librtlsdr\n"
        "rtl_tcp -a 127.0.0.1 -p 1234 -f 433920000 -s 2400000",
        language="bash",
    )
    st.caption("Terminal 2 — start the I/Q-to-ZMQ bridge.")
    st.code(
        ".venv/bin/python scripts/rtl_tcp_to_zmq.py --freq 433.92e6 --rate 2.4e6",
        language="bash",
    )
    st.caption(
        "STREAMING means fresh I/Q samples are arriving. WAITING means no real samples arrived; "
        "the dashboard will not substitute simulation data. Signal labels and threat scores "
        "are heuristic estimates, not validated threat detection. `COUNTER` is only a log entry."
    )


# -----------------------------------------------------------------------------
# Ops navbar (outside the live fragment so widgets don't flicker on refresh)
# -----------------------------------------------------------------------------
def render_ops_bar():
    with st.container(key="ops_bar"):
        c1, c2, c3, c4 = st.columns([2.15, 1.85, 0.85, 1.0], gap="small", vertical_alignment="center")
        with c1:
            sel = st.segmented_control(
                "Input source", SOURCES, key="src_seg", label_visibility="collapsed",
            )
            if sel and sel != ss.source:
                ss.source = sel
                reset_live_buffers()
                if sel == "File replay":
                    ss.running = True
                tick_once()
        with c2:
            if ss.source == "File replay":
                files = replay_files()
                s_col, u_col = st.columns([1.5, 0.75], gap="small", vertical_alignment="center")
                with s_col:
                    if files:
                        cur = ss.replay_file if ss.replay_file in files else files[0]
                        picked = st.selectbox(
                            "Replay file", files, index=files.index(cur),
                            key="replay_pick", label_visibility="collapsed",
                        )
                        if picked != ss.replay_file:
                            ss.replay_file = picked
                            reset_live_buffers()
                            ss.running = True
                            tick_once()
                    else:
                        st.markdown('<div class="ops-hint">NO CAPTURES YET</div>', unsafe_allow_html=True)
                with u_col:
                    with st.popover("⬆ UPLOAD", use_container_width=True):
                        st.markdown(
                            '<div class="small-muted">Upload a real IQ capture. It is saved to '
                            '<code>data/uploads/</code> and starts replay automatically.</div>',
                            unsafe_allow_html=True,
                        )
                        st.file_uploader(
                            "IQ capture",
                            type=["npy", "cfile", "cf32", "fc32", "raw", "iq", "bin", "cu8", "cs16", "s16", "u8", "csv"],
                            key="iq_upload", label_visibility="collapsed", on_change=_on_iq_upload,
                        )
                        st.caption(".npy · complex float32 .cfile/.cf32 · .cu8/.bin (RTL-SDR uint8) · .cs16 · .csv (I/Q)")
            elif ss.source == "GNU Radio ZMQ":
                h_col, g_col = st.columns([1.55, 0.65], gap="small", vertical_alignment="center")
                with h_col:
                    st.markdown(
                        f'<div class="ops-hint">ZMQ SUB ⇦ {ss.zmq_addr.replace("tcp://", "")}</div>',
                        unsafe_allow_html=True,
                    )
                with g_col:
                    with st.popover("SETUP", use_container_width=True):
                        render_zmq_guide()
            else:
                st.markdown('<div class="ops-hint">SYNTHETIC IQ · RECEIVE-ONLY</div>', unsafe_allow_html=True)
        with c3:
            if ss.running:
                if st.button("■ STOP", key="stop_ops", use_container_width=True, help="Stop acquisition"):
                    ss.running = False
                    st.rerun()
            else:
                if st.button("▶ START", key="start_ops", use_container_width=True, type="primary", help="Start acquisition"):
                    ss.running = True
                    st.rerun()
        with c4:
            with st.popover("⬇ DOWNLOAD CSV", use_container_width=True):
                st.markdown('<div class="small-muted">RF signal logs (latest session)</div>', unsafe_allow_html=True)
                st.download_button(
                    "Signal observations CSV", csv_bytes(detections_df()),
                    file_name=f"cew_observations_{stamp()}.csv", mime="text/csv",
                    use_container_width=True, key="dl_det",
                )
                st.download_button(
                    "Decision log CSV", csv_bytes(logs_df()),
                    file_name=f"cew_decision_log_{stamp()}.csv", mime="text/csv",
                    use_container_width=True, key="dl_log",
                )
                st.download_button(
                    "Raw IQ window (last frame)", csv_bytes(iq_df()),
                    file_name=f"cew_iq_window_{stamp()}.csv", mime="text/csv",
                    use_container_width=True, key="dl_iq",
                )
                st.caption("Files contain the current in-memory session; source labels distinguish live IQ, replay, and simulation.")


st.markdown(
    '<div class="dashboard-heading">COGNITIVE ELECTRONIC WARFARE</div>',
    unsafe_allow_html=True,
)
render_ops_bar()

if ss.pop("load_upload_now", False):
    replay_src.path = None
    replay_src.iq = None
    reset_live_buffers()
    tick_once()
if ss.get("upload_err"):
    st.toast(ss.pop("upload_err"), icon="⚠️")
if ss.get("upload_msg"):
    st.toast(f"Loaded {ss.pop('upload_msg')} — replaying", icon="📡")

# -----------------------------------------------------------------------------
# Sidebar (advanced settings)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## CONTROL PANEL")
    st.caption(f"SOURCE: {ss.source.upper()}")
    ss.center_mhz = st.slider("Center Freq (MHz)", 50.0, 6000.0, float(ss.center_mhz), 0.01)
    ss.sample_rate_msps = st.slider("Sample Rate (MS/s)", 0.2, 20.0, float(ss.sample_rate_msps), 0.1)
    ss.window = st.select_slider("Window size", options=[256, 512, 1024, 2048, 4096], value=int(ss.window))
    ss.max_rows = st.slider("Max log rows", 50, 1000, int(ss.max_rows), 10)
    ss.refresh_ms = st.slider("Live Refresh interval (ms)", 200, 2000, int(ss.refresh_ms), 50)
    ss.zmq_addr = st.text_input("GNU Radio ZMQ address", value=ss.zmq_addr)
    with st.expander("GNU Radio / RTL-SDR setup"):
        render_zmq_guide()

    b1, b2 = st.columns(2)
    if b1.button("▶ START", use_container_width=True, key="start_side", disabled=ss.running):
        ss.running = True
        st.rerun()
    if b2.button("■ STOP", use_container_width=True, key="stop_side", disabled=not ss.running):
        ss.running = False
        st.rerun()
    if st.button("CLEAR LOGS", use_container_width=True):
        ss.detections.clear(); ss.logs.clear(); ss.alerts.clear()
        reset_live_buffers(); ss.last_frame = None
    st.caption("Receive-only monitoring. COUNTER = logged recommendation only.")
    st.caption("File replay / ZMQ class labels are heuristic demo estimates, not trained-model scores.")


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------
def tight_layout(height: int, title: str = "", x_title: str = "", y_title: str = ""):
    """Chart layout. Panel names are rendered as HTML .cew-title above each
    chart, so `title` is normally empty (avoids a duplicate in-plot title)."""
    layout = dict(
        height=height,
        margin=dict(l=10, r=10, t=28 if title else 18, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0E1118",
        font=dict(color=TEXT, family="ui-monospace,SFMono-Regular,Menlo,monospace", size=10),
        xaxis=dict(title=x_title, gridcolor=GRID, zerolinecolor=GRID, color=MUTED, tickfont=dict(size=8), title_font=dict(size=9)),
        yaxis=dict(title=y_title, gridcolor=GRID, zerolinecolor=GRID, color=MUTED, tickfont=dict(size=8), title_font=dict(size=9)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, font=dict(size=8), bgcolor="rgba(0,0,0,0)"),
        uirevision="cew-live",
    )
    if title:
        layout["title"] = dict(text=title, x=0.01, y=0.98, xanchor="left", yanchor="top", font=dict(size=10, color=MUTED))
    return layout


def fig_spectrum(frame: RFFrame | None):
    fig = go.Figure()
    if frame is None or not ss.spectrum_hist:
        fig.add_annotation(text="AWAITING RF STREAM...", x=0.5, y=0.5, showarrow=False, font=dict(color=MUTED, size=12))
        fig.update_layout(**tight_layout(190, "", "Frequency (MHz)", "Power (dB)"))
        return fig
    latest = np.array(frame.spectrum)
    x = np.linspace(frame.center_mhz - frame.sample_rate_msps / 2, frame.center_mhz + frame.sample_rate_msps / 2, len(latest))
    hist = list(ss.spectrum_hist)[:-1]
    for i, old in enumerate(hist):
        alpha = 0.06 + 0.10 * (i / max(1, len(hist) - 1))
        fig.add_trace(go.Scatter(x=x, y=np.array(old), mode="lines", line=dict(color=f"rgba(0,229,255,{alpha:.2f})", width=1), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=latest, mode="lines", name="LIVE", line=dict(color=CYAN, width=2.2), fill="tozeroy", fillcolor="rgba(0,229,255,0.07)"))
    pk = int(np.argmax(latest))
    fig.add_trace(go.Scatter(x=[x[pk]], y=[latest[pk]], mode="markers", marker=dict(size=7, color=AMBER, line=dict(color="#FFFFFF", width=1)), showlegend=False, hoverinfo="skip"))
    ss.sweep = (ss.sweep + max(2, len(x) // 45)) % len(x)
    fig.add_vline(x=x[ss.sweep], line_width=1, line_color="rgba(255,179,0,0.20)")
    fig.update_layout(**tight_layout(190, "", "Frequency (MHz)", "Power (dB)"))
    fig.update_yaxes(range=[min(-90, float(np.min(latest)) - 4), 5])
    return fig


def fig_waterfall(frame: RFFrame | None):
    fig = go.Figure()
    if frame is None or not ss.waterfall:
        fig.add_annotation(text="AWAITING WATERFALL...", x=0.5, y=0.5, showarrow=False, font=dict(color=MUTED, size=12))
        fig.update_layout(**tight_layout(190, "", "Frequency (MHz)", "Time"))
        return fig
    z = np.array(ss.waterfall).copy()
    rows, cols = z.shape
    for i in range(rows):
        j = (i * 3 + ss.tick * 4) % cols
        j2 = (i * 7 - ss.tick * 2) % cols
        z[i, max(0, j - 2):min(cols, j + 3)] = np.maximum(z[i, max(0, j - 2):min(cols, j + 3)], -16)
        z[i, max(0, j2 - 1):min(cols, j2 + 2)] = np.maximum(z[i, max(0, j2 - 1):min(cols, j2 + 2)], -26)
    x = np.linspace(frame.center_mhz - frame.sample_rate_msps / 2, frame.center_mhz + frame.sample_rate_msps / 2, cols)
    y = list(range(rows))
    fig.add_trace(go.Heatmap(z=z, x=x, y=y, colorscale=[[0.0, "#050B18"], [0.25, "#0A3D91"], [0.5, "#00C8E0"], [0.75, "#FFE066"], [1.0, "#FF2A2A"]], showscale=False, zsmooth=False, hovertemplate="f=%{x:.3f} MHz<br>t=%{y}<br>p=%{z:.1f} dB<extra></extra>"))
    fig.update_layout(**tight_layout(190, "", "Frequency (MHz)", "Time (frames)"))
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_iq(frame: RFFrame | None):
    fig = go.Figure()
    if frame is None:
        fig.add_annotation(text="NO IQ DATA", x=0.5, y=0.5, showarrow=False, font=dict(color=MUTED))
        fig.update_layout(**tight_layout(168, "", "Sample", "Amp"))
        return fig
    n = min(220, len(frame.iq))
    iq = frame.iq[:n]
    x = np.arange(n)
    fig.add_trace(go.Scatter(x=x, y=np.real(iq), mode="lines", name="I", line=dict(color=CYAN, width=1.4)))
    fig.add_trace(go.Scatter(x=x, y=np.imag(iq), mode="lines", name="Q", line=dict(color=MAGENTA, width=1.2)))
    fig.add_vline(x=(ss.tick * 7) % n, line_width=1, line_color="rgba(255,255,255,0.10)")
    fig.update_layout(**tight_layout(168, "", "Sample", "Amp"))
    fig.update_yaxes(range=[-1.8, 1.8])
    return fig


def fig_constellation(frame: RFFrame | None):
    fig = go.Figure()
    if frame is None:
        fig.add_annotation(text="NO CONSTELLATION", x=0.5, y=0.5, showarrow=False, font=dict(color=MUTED))
        fig.update_layout(**tight_layout(168, "", "I", "Q"))
        return fig
    pts = frame.iq[::4] * np.exp(1j * (ss.tick * 0.03))
    fig.add_trace(go.Scattergl(x=np.real(pts), y=np.imag(pts), mode="markers", marker=dict(size=4, color=np.linspace(0, 1, len(pts)), colorscale=[[0.0, "#124B5A"], [1.0, CYAN]], opacity=0.85, line=dict(width=0)), showlegend=False, hoverinfo="skip"))
    fig.add_hline(y=0, line_color="#1F2632", line_width=1)
    fig.add_vline(x=0, line_color="#1F2632", line_width=1)
    fig.update_layout(**tight_layout(168, "", "I", "Q"))
    fig.update_xaxes(range=[-1.8, 1.8], zeroline=False)
    fig.update_yaxes(range=[-1.8, 1.8], scaleanchor="x", scaleratio=1, zeroline=False)
    return fig


def fig_gauge(value: float, color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(value),
        number={"font": {"color": color, "size": 25}, "suffix": "%", "valueformat": ".0f"},
        gauge={
            "shape": "angular",
            # Hide the angular tick labels: at this compact size they collided
            # with the big "%" readout. The arc + threshold marker still show
            # where the value sits on the 0-100 scale.
            "axis": {"range": [0, 100], "showticklabels": False, "tickwidth": 0},
            "bar": {"color": color, "thickness": 0.30},
            "bgcolor": "#0D1118",
            "borderwidth": 1,
            "bordercolor": BORDER,
            "steps": [{"range": [0, 35], "color": "#102219"}, {"range": [35, 70], "color": "#2A2110"}, {"range": [70, 100], "color": "#2E1216"}],
            "threshold": {"line": {"color": "#FFFFFF", "width": 3}, "thickness": 0.72, "value": float(value)},
        },
    ))
    fig.update_layout(height=168, margin=dict(l=8, r=8, t=18, b=8), paper_bgcolor="rgba(0,0,0,0)", font=dict(family="ui-monospace,SFMono-Regular,Menlo,monospace", color=TEXT))
    return fig


# -----------------------------------------------------------------------------
# Dashboard rendering (live fragment)
# -----------------------------------------------------------------------------
def style_decision(val: str):
    if val == "COUNTER":
        return f"color: {RED}; font-weight: 800; background-color: rgba(255,42,42,0.10);"
    if val == "ALERT":
        return f"color: {RED}; font-weight: 700;"
    if val == "MONITOR":
        return f"color: {AMBER}; font-weight: 700;"
    if val == "IGNORE":
        return "color: #8A93A1; font-weight: 600;"
    return ""


def style_threat(val: str):
    if val == "HIGH":
        return f"color: {RED}; font-weight: 700;"
    if val == "MEDIUM":
        return f"color: {AMBER};"
    return f"color: {GREEN};"


def render_dashboard():
    frame = ss.last_frame
    latency = f"{frame.latency_ms} ms" if frame else "—"

    if not ss.running:
        sdr_color, sdr_text = MUTED, "STOPPED"
    elif ss.source == "Simulation":
        sdr_color, sdr_text = GREEN, "CONNECTED"
    elif ss.source == "File replay":
        sdr_color, sdr_text = GREEN, "REPLAY"
    else:
        ok = ss.zmq_status == "streaming"
        sdr_color, sdr_text = (GREEN, "STREAMING") if ok else (AMBER, "WAITING")

    status_cols = st.columns([1.0, 1.1, 1.1, 0.9, 1.0], gap="small")
    statuses = [
        ("SDR", sdr_text, sdr_color),
        ("CENTER FREQ", f"{ss.center_mhz:.2f} MHz", CYAN),
        ("SAMPLE RATE", f"{ss.sample_rate_msps:.2f} MS/s", CYAN),
        ("LATENCY", latency, AMBER),
        ("WINDOW", f"{ss.window:,} IQ samples", GREEN),
    ]
    for column, (label, value, color) in zip(status_cols, statuses):
        with column:
            st.markdown(
                f'<div class="status-chip"><span class="status-chip-label">{label}</span>'
                f'<span class="status-chip-value" style="color:{color};">{value}</span></div>',
                unsafe_allow_html=True,
            )
    if ss.source_notice and (ss.running or ss.source == "File replay"):
        st.warning(ss.source_notice)
    # Row 1
    r1c1, r1c2, r1c3 = st.columns([1.3, 1.3, 1.0])
    with r1c1:
        with st.container(key="card_spectrum"):
            st.markdown('<div class="cew-title">LIVE RF SPECTRUM</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_spectrum(frame), use_container_width=True, config={"displayModeBar": False})
    with r1c2:
        with st.container(key="card_waterfall"):
            st.markdown('<div class="cew-title">SPECTRUM WATERFALL</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_waterfall(frame), use_container_width=True, config={"displayModeBar": False})
    with r1c3:
        decision = frame.decision if frame else "—"
        d_color = {"COUNTER": RED, "ALERT": RED, "MONITOR": AMBER, "IGNORE": GREEN}.get(decision, AMBER)
        threat = frame.threat_label if frame else "—"
        unk = frame.unknown_pct if frame else 0.0
        t_color = RED if threat == "HIGH" else (AMBER if threat == "MEDIUM" else GREEN)
        unk_color = AMBER if unk > 50 else CYAN
        alert_html = ""
        recent_alerts = [a for a in ss.alerts if a.get("input") == ss.source][-1:]
        if recent_alerts:
            for a in reversed(recent_alerts):
                ac = RED if a["decision"] in ("COUNTER", "ALERT") else AMBER
                alert_html += f'<div class="alert-row"><span style="color:{ac};font-weight:700;">&#9679; {a["decision"]}</span> <span style="color:{MUTED};">{a["ts"]}</span><br><span style="color:#D7DDE3;">{a["detail"]}</span></div>'
        else:
            alert_html = '<div class="alert-row" style="color:#6B7280;">No flagged threats. Sector clear.</div>'
        with st.container(key="card_decision"):
            st.markdown(
                f"""<div>
                  <div class="cew-title">SYSTEM DECISION</div>
                  <div style="padding:6px 2px 2px 2px;">
                    <div style="color:{MUTED};font-size:0.62rem;letter-spacing:0.14em;">RECOMMENDED ACTION</div>
                    <div class="decision-big" style="color:{d_color}; text-shadow:0 0 20px {d_color}44;">{decision}</div>
                    <div class="decision-sub">THREAT: <span style="color:{t_color};font-weight:700;">{threat}</span> &nbsp;|&nbsp; UNKNOWN: <span style="color:{unk_color};font-weight:700;">{unk:.2f}%</span></div>
                  </div>
                  <div class="alert-box"><div class="cew-title" style="margin-bottom:4px;">ALERT PANEL</div>{alert_html}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    # Row 2
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    with r2c1:
        with st.container(key="card_iq"):
            st.markdown('<div class="cew-title">I/Q OSCILLOSCOPE TRACE</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_iq(frame), use_container_width=True, config={"displayModeBar": False})
    with r2c2:
        with st.container(key="card_const"):
            st.markdown('<div class="cew-title">CONSTELLATION (LIVE)</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_constellation(frame), use_container_width=True, config={"displayModeBar": False})
    with r2c3:
        unk_val = frame.unknown_pct if frame else 0.0
        with st.container(key="card_unk"):
            st.markdown('<div class="cew-title">UNKNOWN PROBABILITY</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_gauge(unk_val, AMBER), use_container_width=True, config={"displayModeBar": False})
    with r2c4:
        threat_val = frame.threat_pct if frame else 0.0
        t_gauge_color = RED if threat_val >= 67 else (AMBER if threat_val >= 34 else GREEN)
        t_label = "HIGH" if threat_val >= 67 else ("MED" if threat_val >= 34 else "LOW")
        with st.container(key="card_threat"):
            st.markdown(
                f'<div class="cew-title" style="display:flex;justify-content:space-between;align-items:center;gap:6px;">'
                f'<span>THREAT LEVEL</span>'
                f'<span style="color:{t_gauge_color};font-weight:800;">{t_label}</span></div>',
                unsafe_allow_html=True,
            )
            gfig = fig_gauge(threat_val, t_gauge_color)
            st.plotly_chart(gfig, use_container_width=True, config={"displayModeBar": False})

    # Row 3
    r3c1, r3c2 = st.columns([1, 1])
    with r3c1:
        with st.container(key="card_det"):
            st.markdown('<div class="cew-title">RECENT DETECTIONS</div>', unsafe_allow_html=True)
            current_detections = [d for d in ss.detections if d.get("Input") == ss.source]
            if current_detections:
                det_df = pd.DataFrame(current_detections[-20:]).iloc[::-1]
                try:
                    styler = det_df.style.map(style_decision, subset=["Decision"]).map(style_threat, subset=["Threat"]).set_properties(
                        **{"background-color": "#12151E", "color": "#D7DDE3", "font-size": "11px", "border-color": "#232834"}
                    ).set_table_styles([{"selector": "th", "props": [("background-color", "#0D1119"), ("color", "#98A3AE"), ("font-size", "10px"), ("border-color", "#232834")]}])
                    st.dataframe(styler, use_container_width=True, hide_index=True, height=140)
                except Exception:
                    st.dataframe(det_df, use_container_width=True, hide_index=True, height=140)
            else:
                if ss.source == "File replay":
                    empty_hint = (
                        "Replay is processing the selected capture"
                        if ss.replay_file
                        else "Upload an IQ capture to start replay"
                    )
                elif ss.source == "GNU Radio ZMQ" and ss.running:
                    empty_hint = "Waiting for live I/Q samples"
                else:
                    empty_hint = "Press <b>▶ START</b> to begin acquisition"
                st.markdown(
                    '<div class="empty-state"><div class="empty-ico">◎</div>'
                    '<div class="empty-title">NO DETECTIONS YET</div>'
                    f'<div class="empty-hint">{empty_hint}</div></div>',
                    unsafe_allow_html=True,
                )
    with r3c2:
        with st.container(key="card_log"):
            st.markdown('<div class="cew-title">DECISION LOG</div>', unsafe_allow_html=True)
            current_logs = [entry for entry in ss.logs if entry.get("Input") == ss.source]
            if current_logs:
                log_df = pd.DataFrame(current_logs[-20:]).iloc[::-1].copy()
                log_df["Level"] = log_df["Level"].map({"RED": "● RED", "AMBER": "● AMBER", "GRAY": "● GRAY"}).fillna("●")
                try:
                    def style_level(v):
                        if "RED" in str(v):
                            return f"color: {RED}; font-weight: 700;"
                        if "AMBER" in str(v):
                            return f"color: {AMBER}; font-weight: 700;"
                        return "color: #8A93A1;"

                    styler = log_df.style.map(style_level, subset=["Level"]).map(style_decision, subset=["Action"]).set_properties(
                        **{"background-color": "#12151E", "color": "#D7DDE3", "font-size": "11px", "border-color": "#232834"}
                    ).set_table_styles([{"selector": "th", "props": [("background-color", "#0D1119"), ("color", "#98A3AE"), ("font-size", "10px"), ("border-color", "#232834")]}])
                    st.dataframe(styler, use_container_width=True, hide_index=True, height=140)
                except Exception:
                    st.dataframe(log_df, use_container_width=True, hide_index=True, height=140)
            else:
                st.markdown(
                    '<div class="empty-state"><div class="empty-ico">≡</div>'
                    '<div class="empty-title">NO DECISION EVENTS YET</div>'
                    '<div class="empty-hint">Events appear here as frames are processed</div></div>',
                    unsafe_allow_html=True,
                )


@st.fragment(run_every=ss.refresh_ms / 1000.0)
def live_panel():
    if ss.running:
        tick_once()
    render_dashboard()


live_panel()
