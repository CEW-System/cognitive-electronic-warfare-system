# Connect a real RTL-SDR to the CEW dashboard (live RF, receive-only)

> **Receive-only / legal safety:** passive monitoring only. Do **not** transmit or jam.
> `COUNTER` in the app is a **logged recommendation only**.

This guide connects an **RTL-SDR antenna/dongle** to the CEW dashboard so the
spectrum, waterfall, I/Q, constellation and decision panels run on **live over-the-air
IQ** — not on the RadioML dataset and not on the demo `.npy` files.

There are two feeds. Use **A** if you want the quickest working setup; use **B** if
you specifically want GNU Radio.

| | Feed | Needs | Publishes to |
|---|---|---|---|
| **A** | `rtl_tcp` → ZMQ bridge | RTL-SDR + `librtlsdr` + Python | `tcp://127.0.0.1:5555` |
| **B** | GNU Radio → ZMQ PUB Sink | GNU Radio + gr-osmosdr | `tcp://127.0.0.1:5555` |

Both end in the same place: the dashboard's **GNU Radio ZMQ** source. It is the
same ZMQ input either way, so you can switch between A and B without changing the app.

---

## 0) One-time install (macOS)

```bash
brew install librtlsdr          # provides rtl_test and rtl_tcp
cd "/Users/yoganandgajananpatgar/Downloads/files 2/ced_pipeline"
.venv/bin/pip install -r requirements.txt
```

Plug the dongle in, attach an antenna (433 MHz whip or the supplied telescopic
antenna), then verify the dongle is detected:

```bash
rtl_test -s 2400000
```

You should see gain values and no "No supported devices found". Stop with `Ctrl+C`.

> Keep the dongle away from other SDR apps (SDR#, CubicSDR, GQRX). Only one process
> can open it at a time.

---

## A) Easiest live path — `rtl_tcp` → ZMQ (no GNU Radio)

### A1. Start the dongle server (terminal 1)

```bash
rtl_tcp -a 127.0.0.1 -p 1234 -f 433920000 -s 2400000
```

- `-f 433920000` = 433.92 MHz (ISM band). For FM broadcast try `-f 100000000`.
- `-s 2400000` = 2.4 MS/s. Keep this value; you will enter the same in the app.
- Leave this terminal running.

### A2. Start the bridge (terminal 2)

```bash
cd "/Users/yoganandgajananpatgar/Downloads/files 2/ced_pipeline"
.venv/bin/python scripts/rtl_tcp_to_zmq.py --freq 433.92e6 --rate 2.4e6
```

Expected output:

```
rtl_tcp connected: magic=b'RTL0' tuner=... gain_steps=...
PUB tcp://127.0.0.1:5555 | 433.920 MHz @ 2.400 MS/s | receive-only
  streaming  3.27M samples  2.40 MS/s
```

If you see `disconnected ... retrying`, check that `rtl_tcp` is still running and
that no other program opened the dongle. Optional flags: `--gain 28` (manual gain),
`--ppm 0` (frequency correction), `--direct-sampling 2` (HF).

### A3. Start the dashboard (terminal 3)

```bash
cd "/Users/yoganandgajananpatgar/Downloads/files 2/ced_pipeline"
.venv/bin/streamlit run app.py
```

In the browser:

1. Input source → **GNU Radio ZMQ**.
2. Sidebar → **Center Freq = 433.92**, **Sample Rate = 2.4** (must match A2).
3. Press **START** (top bar or sidebar), then wait 1–2 s.

The subtitle changes to **`ZMQ · LIVE IQ`**, the SDR pill shows **STREAMING**, and the
spectrum/waterfall move with the real signal. That is live RF, not a recording.

If the SDR pill shows **WAITING**, no live samples have arrived. The dashboard now
keeps live mode waiting instead of substituting simulated data. Use the **SETUP**
button next to the source selector and check that the publisher and dashboard use
the same address and sample rate.

---

## B) GNU Radio live path (ZMQ PUB Sink)

### B1. Install GNU Radio

```bash
brew install gnuradio
# If your tap has it:
brew install gr-osmosdr
```

Check that the Python that runs the script can see GNU Radio:

```bash
python3 -c "from gnuradio import gr; print('gnuradio ok')"
python3 -c "import osmosdr; print('osmosdr ok')"
```

If the second check fails, use the **A) rtl_tcp** path instead — it gives you the
same live RF in the dashboard without gr-osmosdr.

### B2. Option 1 — run the included script

Use the Python environment where GNU Radio is installed:

```bash
cd "/Users/yoganandgajananpatgar/Downloads/files 2/ced_pipeline"
python3 scripts/rtlsdr_to_zmq.py \
  --freq 433.92e6 --sample-rate 2.4e6 --decim 1 \
  --zmq-addr tcp://127.0.0.1:5555
```

`--decim 1` keeps the full 2.4 MS/s. If you use `--decim 4`, the ZMQ rate becomes
`2.4/4 = 0.6 MS/s`, so set the app's Sample Rate to **0.6** to match.

### B3. Option 2 — GNU Radio Companion (GUI)

Build this receive-only flowgraph in GNU Radio Companion:

```
Osmocom Source (RTL-SDR; complex output)
   Sample Rate: 2.4e6
   Center Frequency: 433.92e6
        │
        └─ ZMQ PUB Sink (PUB; address tcp://127.0.0.1:5555)
```

In GRC, add **Osmocom Source** and **ZMQ PUB Sink** from the block search, set
the source frequency and sample rate, set the PUB sink address, and connect the
source's complex output directly to the sink. Run the flowgraph. In the dashboard,
set the same center frequency and sample rate, select **GNU Radio ZMQ**, then
press **START**. The app's ZMQ SUB connects to the PUB sink at
`tcp://127.0.0.1:5555`.

---

## Test the live path without hardware

If you don't have the dongle connected yet, prove the whole live path works with
a synthetic ZMQ publisher:

```bash
cd "/Users/yoganandgajananpatgar/Downloads/files 2/ced_pipeline"
.venv/bin/python scripts/zmq_test_pub.py
```

Dashboard → **GNU Radio ZMQ** → **START**. You should see `ZMQ · LIVE IQ` and a
moving two-tone signal. This test signal is synthetic, not an SDR capture. Stop
the publisher: the dashboard switches to **WAITING** and does not create fake
detections. The receiver path is the same code path the real SDR uses.

---

## File replay + uploads (no hardware)

Select **File replay** in the top bar. A dropdown lists every capture in `data/`,
and **⬆ UPLOAD** accepts a capture that is not in the repo:

- `.npy` — complex64 `(N,)` (recommended) or `(N,2)/(2,N)` I/Q
- `.cfile`, `.cf32`, `.fc32`, `.iq`, `.raw` — raw complex float32
- `.cu8`, `.u8` — RTL-SDR unsigned 8-bit IQ
- `.cs16`, `.s16` — signed 16-bit IQ
- `.csv` — `I,Q` columns (header optional)

Uploads are saved to `data/uploads/` and replayed immediately. This mode is for
recorded captures; the **GNU Radio ZMQ** source is the live one.

---

## What is live vs demo — say this in your report

- **GNU Radio ZMQ** consumes live complex IQ from the SDR. If samples stop, the UI
  shows **WAITING** instead of pretending simulated samples are real.
- The modulation/unknown/threat values in the dashboard are lightweight feature
  heuristics in the live demo. The trained `decision_engine.py` models require
  RadioML training checkpoints before you can quote accuracy/AUROC numbers.
- File replay and simulation are not live RF. Do not present them as field captures.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `rtl_test`: no devices found | Replug dongle, try another USB port, close other SDR apps |
| Bridge says `disconnected ... retrying` | `rtl_tcp` stopped or another app holds the dongle |
| Dashboard: `WAITING` / no live samples | Bridge/flowgraph not running, wrong ZMQ address, or app Sample Rate ≠ feed rate |
| SDR pill `WAITING` but bridge prints `streaming` | Wrong ZMQ address; both must use `tcp://127.0.0.1:5555` |
| `pyzmq is required` | `.venv/bin/pip install pyzmq` |
| Spectrum looks flat | Antenna not connected / wrong band / gain too low; try `--gain 30` |
| GNU Radio script: `osmosdr not found` | Use path **A** (`rtl_tcp`) or install gr-osmosdr for your GNU Radio Python |
| Everything is `NOISE`/`IGNORE` | Demo heuristics + no trained checkpoint; expected on unknown signals |

---

## Real training (optional, for meaningful model metrics)

```bash
cd "/Users/yoganandgajananpatgar/Downloads/files 2/ced_pipeline"
.venv/bin/python prep_data.py --h5 "/path/to/GOLD_XYZ_OSC.0001_1024.hdf5" --out data/processed
.venv/bin/python train_cnn.py --data data/processed --epochs 15 --bs 512
.venv/bin/python openmax.py --data data/processed --ckpt ckpt/cnn.pt --out reports
.venv/bin/python hop_transformer.py --steps 6000
.venv/bin/python threat_lstm.py --steps 2500
```

Only report detection accuracy/AUROC after training and evaluating on real
RadioML data — never from the synthetic smoke checkpoints.
