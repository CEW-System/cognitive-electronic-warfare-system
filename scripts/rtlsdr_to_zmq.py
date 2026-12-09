#!/usr/bin/env python3
"""Receive-only: RTL-SDR -> (optional decimation) -> ZMQ PUB (complex64).

Run this, then start the Streamlit dashboard and select "GNU Radio ZMQ".
Requires: GNU Radio + gr-osmosdr + pyzmq.
"""
import argparse
from gnuradio import gr, blocks, zeromq
try:
    import osmosdr
except Exception as e:
    raise SystemExit("gr-osmosdr/osmosdr Python bindings not found. Install GNU Radio + gr-osmosdr.") from e


class Top(gr.top_block):
    def __init__(self, args):
        gr.top_block.__init__(self, "RTLSDR_to_CEW_ZMQ")
        self.src = osmosdr.source(args="numchan=1 " + args.device_args)
        self.src.set_sample_rate(args.sample_rate)
        self.src.set_center_freq(args.freq)
        self.src.set_gain(args.gain)
        self.src.set_if_gain(args.if_gain)
        self.src.set_bb_gain(args.bb_gain)
        # optional decimation by keeping every Nth sample (simple). For better quality use rational_resampler.
        self.decim = blocks.keep_one_in_n(gr.sizeof_gr_complex, args.decim)
        self.pub = zeromq.pub_sink(gr.sizeof_gr_complex, 1, args.zmq_addr, 100, False, -1, '', True, True)
        self.connect(self.src, self.decim, self.pub)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--freq', type=float, default=100e6, help='Center frequency Hz (e.g. 100e6 for FM)')
    p.add_argument('--sample-rate', type=float, default=2.048e6)
    p.add_argument('--decim', type=int, default=4, help='Keep 1 of N samples before ZMQ')
    p.add_argument('--gain', type=float, default=20)
    p.add_argument('--if-gain', type=float, default=20)
    p.add_argument('--bb-gain', type=float, default=20)
    p.add_argument('--device-args', default='', help='osmosdr device args, e.g. rtl=0')
    p.add_argument('--zmq-addr', default='tcp://127.0.0.1:5555')
    a = p.parse_args()
    tb = Top(a)
    print(f"RX only. freq={a.freq} sr={a.sample_rate} decim={a.decim} -> {a.zmq_addr}")
    tb.start()
    try:
        tb.wait()
    except KeyboardInterrupt:
        pass
    tb.stop(); tb.wait()


if __name__ == '__main__':
    main()
