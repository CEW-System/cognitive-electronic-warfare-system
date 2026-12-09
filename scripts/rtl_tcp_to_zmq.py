#!/usr/bin/env python3
"""RTL-SDR -> ZMQ bridge using rtl_tcp (no GNU Radio required).

Receive-only: this script never transmits. It connects to an rtl_tcp server,
converts the 8-bit I/Q stream to complex float32 and publishes it on a ZMQ PUB
socket, which is exactly what the CEW dashboard's "GNU Radio ZMQ" source reads.

macOS quick start
-----------------
    brew install librtlsdr
    rtl_tcp -a 127.0.0.1 -p 1234 -f 433920000 -s 2400000
    python scripts/rtl_tcp_to_zmq.py --freq 433.92e6 --rate 2.4e6

Then in the dashboard: source = GNU Radio ZMQ, START. The SDR pill shows
STREAMING when real samples arrive. Keep the sidebar Center Freq / Sample Rate
equal to --freq / --rate.

Requires: numpy, pyzmq (pip install -r requirements.txt).
"""
from __future__ import annotations

import argparse
import socket
import struct
import sys
import time

import numpy as np

try:
    import zmq
except ImportError:
    raise SystemExit("pyzmq is required: pip install pyzmq")

HEADER = 12
CMD_FREQ = 0x01
CMD_RATE = 0x02
CMD_GAIN_MODE = 0x03
CMD_GAIN = 0x04
CMD_PPM = 0x05
CMD_DIRECT_SAMPLING = 0x09
CMD_BIAS_TEE = 0x0E


def send_cmd(sock: socket.socket, cmd: int, value: int) -> None:
    sock.sendall(struct.pack(">BI", cmd, int(value)))


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("rtl_tcp closed the connection")
        buf += chunk
    return bytes(buf)


def connect(args) -> socket.socket:
    sock = socket.create_connection((args.rtl_host, args.rtl_port), timeout=10)
    sock.settimeout(5)
    try:
        header = recv_exact(sock, HEADER)
        magic = header[:4]
        tuner = struct.unpack(">I", header[4:8])[0]
        gains = struct.unpack(">I", header[8:12])[0]
        print(f"rtl_tcp connected: magic={magic!r} tuner={tuner} gain_steps={gains}")
    except Exception:
        # Some servers don't send the header; keep going.
        pass
    send_cmd(sock, CMD_RATE, int(args.rate))
    send_cmd(sock, CMD_FREQ, int(args.freq))
    if args.ppm:
        send_cmd(sock, CMD_PPM, int(args.ppm))
    if args.gain is not None:
        send_cmd(sock, CMD_GAIN_MODE, 1)  # manual
        send_cmd(sock, CMD_GAIN, int(round(args.gain * 10)))  # tenths of dB
    else:
        send_cmd(sock, CMD_GAIN_MODE, 0)  # automatic
    if args.direct_sampling is not None:
        send_cmd(sock, CMD_DIRECT_SAMPLING, int(args.direct_sampling))
    if args.bias_tee:
        send_cmd(sock, CMD_BIAS_TEE, 1)
    sock.settimeout(None)
    return sock


def main() -> None:
    p = argparse.ArgumentParser(description="rtl_tcp -> ZMQ complex64 bridge (receive-only)")
    p.add_argument("--rtl-host", default="127.0.0.1")
    p.add_argument("--rtl-port", type=int, default=1234)
    p.add_argument("--zmq-addr", default="tcp://127.0.0.1:5555")
    p.add_argument("--freq", type=float, default=433.92e6, help="center frequency in Hz")
    p.add_argument("--rate", type=float, default=2.4e6, help="sample rate in samples/s")
    p.add_argument("--gain", type=float, default=None, help="manual tuner gain in dB (omit for AGC)")
    p.add_argument("--ppm", type=int, default=0, help="frequency correction")
    p.add_argument("--direct-sampling", type=int, choices=[0, 1, 2], default=None)
    p.add_argument("--bias-tee", action="store_true", help="enable bias tee (if supported)")
    p.add_argument("--chunk", type=int, default=16384, help="complex samples per ZMQ message")
    args = p.parse_args()

    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 100)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(args.zmq_addr)
    print(f"PUB {args.zmq_addr} | {args.freq/1e6:.3f} MHz @ {args.rate/1e6:.3f} MS/s | receive-only")

    total = 0
    t0 = time.time()
    try:
        while True:
            try:
                sock = connect(args)
                pending = np.zeros(0, dtype=np.complex64)
                while True:
                    data = sock.recv(65536)
                    if not data:
                        raise ConnectionError("rtl_tcp stream ended")
                    usable = len(data) - (len(data) % 2)
                    if usable <= 0:
                        continue
                    raw = np.frombuffer(data[:usable], dtype=np.uint8).astype(np.float32)
                    iq = ((raw[0::2] - 127.5) / 127.5 + 1j * (raw[1::2] - 127.5) / 127.5).astype(np.complex64)
                    pending = np.concatenate([pending, iq]) if pending.size else iq
                    while pending.size >= args.chunk:
                        pub.send(pending[:args.chunk].tobytes())
                        pending = pending[args.chunk:]
                        total += args.chunk
                    if pending.size > 4_000_000:  # never let a stalled SUB grow memory
                        pending = pending[-1_000_000:]
                    now = time.time()
                    if now - t0 >= 2.0:
                        print(f"  streaming  {total/1e6:.2f}M samples  {total/(now-t0)/1e6:.2f} MS/s", flush=True)
                        total, t0 = 0, now
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"rtl_tcp disconnected ({exc}); retrying in 2 s", file=sys.stderr)
                time.sleep(2)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        pub.close(0)
        ctx.term()


if __name__ == "__main__":
    main()
