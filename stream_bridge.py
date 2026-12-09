"""Bridges IQ sources (ZMQ from GNU Radio, .cfile, .npy) into 1024-sample windows."""
from __future__ import annotations
import csv
import time
from pathlib import Path
import numpy as np

try:
    import zmq
except Exception:  # optional until ZMQ mode is used
    zmq = None


def windows_from_array(iq: np.ndarray, window: int = 1024, hop: int = 1024):
    iq = np.asarray(iq).reshape(-1)
    for start in range(0, max(0, len(iq) - window + 1), hop):
        yield iq[start:start + window]


def read_cfile(path: str | Path, dtype=np.complex64) -> np.ndarray:
    """Read complex-float captures or interleaved RTL-SDR 8/16-bit I/Q bytes."""
    path = Path(path)
    # common conventions: .cfile complex64, .cu8 rtl-sdr raw
    if path.suffix.lower() in {'.bin', '.cu8', '.u8'}:
        raw = np.fromfile(path, dtype=np.uint8).astype(np.float32)
        if raw.size % 2:
            raise ValueError(f"{path.name} must contain interleaved I/Q byte pairs.")
        raw = (raw - 127.5) / 127.5
        return raw[::2] + 1j * raw[1::2]
    if path.suffix.lower() in {'.cs16', '.s16'}:
        raw = np.fromfile(path, dtype=np.int16).astype(np.float32) / 32768.0
        if raw.size % 2:
            raise ValueError(f"{path.name} must contain interleaved I/Q sample pairs.")
        return raw[::2] + 1j * raw[1::2]
    return np.fromfile(path, dtype=dtype).astype(np.complex64)


def read_npy_iq(path: str | Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    if np.iscomplexobj(arr):
        return arr.astype(np.complex64).reshape(-1)
    arr = np.asarray(arr)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return (arr[:, 0].astype(np.float32) + 1j * arr[:, 1].astype(np.float32)).astype(np.complex64)
    if arr.ndim == 2 and arr.shape[0] == 2:
        return (arr[0].astype(np.float32) + 1j * arr[1].astype(np.float32)).astype(np.complex64)
    return arr.astype(np.complex64).reshape(-1)


def _csv_iq_columns(path: str | Path) -> tuple[int, int, int] | None:
    """Return row offset and I/Q column indexes for a supported CSV capture."""
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source):
            if line.strip():
                fields = next(csv.reader([line]))
                break
        else:
            return None

    names = [field.strip().casefold() for field in fields]
    if "i" in names and "q" in names:
        return line_number + 1, names.index("i"), names.index("q")
    if len(fields) >= 2:
        try:
            float(fields[0])
            float(fields[1])
        except ValueError:
            return None
        return line_number, 0, 1
    return None


def is_csv_iq_file(path: str | Path) -> bool:
    """Check a CSV's first non-empty row for numeric I/Q values or I/Q headers."""
    return _csv_iq_columns(path) is not None


def read_csv_iq(path: str | Path) -> np.ndarray:
    """Read I,Q columns from a CSV capture; a leading sample column is allowed."""
    path = Path(path)
    columns = _csv_iq_columns(path)
    if columns is None:
        if path.stat().st_size == 0:
            return np.zeros(0, dtype=np.complex64)
        raise ValueError("CSV capture must have numeric I,Q columns, optionally with headers.")
    skip_rows, i_column, q_column = columns
    values = np.loadtxt(
        path, delimiter=",", skiprows=skip_rows,
        usecols=(i_column, q_column), dtype=np.float64, ndmin=2,
    )
    if values.size == 0:
        return np.zeros(0, dtype=np.complex64)
    if not np.all(np.isfinite(values)):
        raise ValueError("CSV capture contains non-finite I/Q samples.")
    return (values[:, 0] + 1j * values[:, 1]).astype(np.complex64)


def load_iq_file(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() == '.npy':
        return read_npy_iq(path)
    if path.suffix.lower() == '.csv':
        return read_csv_iq(path)
    return read_cfile(path)


class ZMQIQReceiver:
    """Receives complex IQ samples from GNU Radio ZMQ PUB/SUB.

    GNU Radio side (recommended): ZMQ PUB Sink with complex float32.
    Address example: tcp://127.0.0.1:5555
    """

    def __init__(self, address: str = "tcp://127.0.0.1:5555", timeout_ms: int = 1000, rcvhwm: int = 100):
        if zmq is None:
            raise RuntimeError("pyzmq is required for ZMQ mode. Install with: pip install pyzmq")
        self.address = address
        self.timeout_ms = timeout_ms
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.RCVHWM, rcvhwm)
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sock.connect(address)
        self.poller = zmq.Poller()
        self.poller.register(self.sock, zmq.POLLIN)
        self._buf = np.zeros((0,), dtype=np.complex64)

    def close(self):
        try:
            self.poller.unregister(self.sock)
        except Exception:
            pass
        self.sock.close(0)

    def recv_window(self, window: int = 1024) -> np.ndarray | None:
        # Drain available messages quickly; return one full window when ready.
        deadline = time.time() + (self.timeout_ms / 1000.0)
        while len(self._buf) < window:
            remaining = max(0, int((deadline - time.time()) * 1000))
            events = dict(self.poller.poll(remaining))
            if self.sock not in events:
                return None
            while True:
                try:
                    msg = self.sock.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                # GNU Radio ZMQ PUB sink sends raw complex float32 bytes
                arr = np.frombuffer(msg, dtype=np.complex64)
                if arr.size == 0:
                    continue
                self._buf = np.concatenate([self._buf, arr]) if self._buf.size else arr
                if len(self._buf) >= window:
                    break
        out = self._buf[:window].copy()
        self._buf = self._buf[window:]
        return out


def replay_file(path: str | Path, window: int = 1024, hop: int = 1024, realtime: bool = False, sample_rate: float = 1e6):
    iq = load_iq_file(path)
    for w in windows_from_array(iq, window=window, hop=hop):
        yield w
        if realtime:
            time.sleep(len(w) / float(sample_rate))
