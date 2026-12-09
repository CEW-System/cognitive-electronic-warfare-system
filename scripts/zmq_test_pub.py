#!/usr/bin/env python3
"""Synthetic complex64 ZMQ publisher for testing the CEW live path.

No SDR or GNU Radio needed. It publishes a moving two-tone signal exactly like
a GNU Radio ZMQ PUB Sink, so you can verify the dashboard end-to-end:

    python scripts/zmq_test_pub.py
    # dashboard: source = GNU Radio ZMQ, press START
    # subtitle should read "ZMQ · LIVE" and the SDR pill "STREAMING"

Requires: numpy, pyzmq.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

try:
    import zmq
except ImportError:
    raise SystemExit("pyzmq is required: pip install pyzmq")


def main() -> None:
    p = argparse.ArgumentParser(description="Synthetic ZMQ complex64 publisher (receive-only test)")
    p.add_argument("--addr", default="tcp://127.0.0.1:5555")
    p.add_argument("--freq", type=float, default=433.92e6, help="display only")
    p.add_argument("--rate", type=float, default=2.4e6)
    p.add_argument("--chunk", type=int, default=4096, help="complex samples per message")
    p.add_argument("--period", type=float, default=0.02, help="seconds between messages")
    args = p.parse_args()

    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 100)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(args.addr)
    print(f"PUB {args.addr} | synthetic {args.freq/1e6:.3f} MHz @ {args.rate/1e6:.3f} MS/s | Ctrl-C to stop")

    rng = np.random.default_rng(7)
    sr = args.rate
    t = np.arange(args.chunk) / sr
    phase = 0.0
    sent = 0
    try:
        while True:
            f1 = (0.18 + 0.10 * np.sin(phase)) * sr
            f2 = (-0.12 + 0.06 * np.sin(phase * 0.7)) * sr
            iq = 0.9 * np.exp(1j * (2 * np.pi * f1 * t + phase))
            iq += 0.5 * np.exp(1j * (2 * np.pi * f2 * t + phase * 1.7))
            iq += 0.12 * (rng.normal(size=args.chunk) + 1j * rng.normal(size=args.chunk))
            pub.send(iq.astype(np.complex64).tobytes())
            sent += args.chunk
            phase += 0.05
            time.sleep(args.period)
    except KeyboardInterrupt:
        print(f"\nstopped after {sent/1e6:.2f}M samples")
    finally:
        pub.close(0)
        ctx.term()


if __name__ == "__main__":
    main()
