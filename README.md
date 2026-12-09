# Cognitive EW testbed: four-model pipeline (RadioML 2018.01A)

Run in this order (from this folder):

```
pip install -r requirements.txt
python prep_data.py --h5 /path/GOLD_XYZ_OSC.0001_1024.hdf5 --per_block 1024   # 4 classes held out as "unknown"
python train_cnn.py            # pipeline 1: ResNet CNN, accuracy per SNR
python openmax.py              # pipeline 2: Weibull/OpenMax, AUROC known-vs-unknown, saves threshold
python hop_transformer.py      # pipeline 3: next-hop prediction (synthetic hop patterns)
python threat_lstm.py          # pipeline 4: threat level (simulated scenarios)
python decision_engine.py      # chains all four; feed it RTL-SDR I/Q from GNU Radio
```

Launch the browser demo (after setup):

```
source .venv/bin/activate
streamlit run app.py
```

Dashboard controls (top navbar):
- **Input source** — `Simulation` (synthetic demo), `File replay` (choose a capture or upload your own IQ file), or `GNU Radio ZMQ` (live complex-IQ input at `tcp://127.0.0.1:5555`).
- **START / STOP** — starts or pauses acquisition. Charts freeze on the last frame when stopped.
- **DOWNLOAD CSV** — exports signal observations, the decision log, or the last raw IQ window; rows include the input source.
- The Streamlit toolbar (Deploy + `⋮` menu) stays visible; advanced settings live in the collapsed sidebar.

In GNU Radio ZMQ mode, the dashboard shows **WAITING** until live samples arrive; it does not substitute simulation data. For the RTL-SDR and GNU Radio connection steps, see [HOW_TO_CONNECT_RTLSDR_GNURADIO.md](HOW_TO_CONNECT_RTLSDR_GNURADIO.md).

Receive-only: `COUNTER` is a logged recommendation only. File-replay/ZMQ modulation and threat labels are lightweight feature heuristics, not validated detections or trained-model scores. The GNU Radio ZMQ source is live RF only when connected to an actual receiver; simulation and file replay are not live RF.

Files: common.py (model, classes), prep_data.py, train_cnn.py, openmax.py, hop_transformer.py,
threat_lstm.py, decision_engine.py (Engine.process(iq) -> dict for Streamlit).

Known limits (say these in your report/viva):
- RadioML is simulated with channel impairments; RTL-SDR (8-bit ADC, <=2.4 MS/s) will differ. Fine-tune on your own captures.
- Hopping and threat models are bootstrapped on synthetic data; replace gen() with logged sequences.
- COUNTER is a log entry only. The system never transmits.
