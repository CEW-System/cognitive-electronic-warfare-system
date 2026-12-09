"""
Build a high-fidelity, 16:9, laptop-framed mockup of the CEW dashboard as
real HTML + Plotly, ready for a headless Chrome screenshot.

Output: reports/cew_mockup.html
"""

import math
import os
from pathlib import Path

import numpy as np
import plotly
import plotly.graph_objects as go

OUT = Path(__file__).resolve().parent
BG = "#0E1117"
CARD = "#1A1D24"
BORDER = "#2A2E36"
CYAN = "#00E5FF"
AMBER = "#FFB300"
RED = "#FF3B30"
GREEN = "#00E676"
MAGENTA = "#FF4FD8"
TEXT = "#E8EDF2"
MUTED = "#8B95A3"
GRID = "#232A36"

FONT = "-apple-system, 'SF Pro Display', 'Helvetica Neue', Inter, Roboto, Arial, sans-serif"

rng = np.random.default_rng(7)


def layout(width, height, xt="", yt="", left=46):
    return dict(
        width=width,
        height=height,
        margin=dict(l=left, r=12, t=6, b=26),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color="#AEB8C6", size=10),
        showlegend=False,
        xaxis=dict(
            title=dict(text=xt, font=dict(size=9.5, color=MUTED)),
            gridcolor=GRID,
            zeroline=False,
            linecolor=GRID,
            tickcolor=GRID,
            tickfont=dict(size=9, color="#77828F"),
            ticks="outside",
            ticklen=3,
        ),
        yaxis=dict(
            title=dict(text=yt, font=dict(size=9.5, color=MUTED)),
            gridcolor=GRID,
            zeroline=False,
            linecolor=GRID,
            tickcolor=GRID,
            tickfont=dict(size=9, color="#77828F"),
            ticks="outside",
            ticklen=3,
        ),
        hovermode=False,
    )


# ---------------------------------------------------------------------------
# 1) LIVE RF SPECTRUM
# ---------------------------------------------------------------------------
f = np.linspace(432.72, 435.12, 560)
base = -93.5 + 1.6 * np.sin(f * 11.0) + rng.normal(0, 1.15, f.size)
peaks = [
    (433.18, -50, 0.014),
    (433.92, -41, 0.010),
    (434.55, -57, 0.017),
    (434.04, -65, 0.0065),
    (434.82, -72, 0.010),
]
y = base.copy()
for c, amp, w in peaks:
    y += amp * np.exp(-0.5 * ((f - c) / w) ** 2)
y = np.clip(y, -104, -34)

spec = go.Figure()
# trailing ghosts
for i, (dx, dy, op) in enumerate([(-0.018, 2.4, 0.16), (-0.010, 1.2, 0.22), (-0.004, -0.8, 0.30)]):
    spec.add_trace(
        go.Scatter(
            x=f + dx,
            y=y + dy,
            mode="lines",
            line=dict(color=f"rgba(0,229,255,{op})", width=1),
            hoverinfo="skip",
        )
    )
# area + glow + line
spec.add_trace(
    go.Scatter(
        x=f,
        y=y,
        mode="lines",
        line=dict(color=CYAN, width=1.6),
        fill="tozeroy",
        fillcolor="rgba(0,229,255,0.055)",
    )
)
spec.add_trace(
    go.Scatter(
        x=f,
        y=y,
        mode="lines",
        line=dict(color="rgba(0,229,255,0.18)", width=6),
        hoverinfo="skip",
    )
)
# peak markers + labels
for c, amp, w, label in [
    (433.92, -41, 0.010, "433.92"),
    (433.18, -50, 0.014, "433.18"),
    (434.55, -57, 0.017, "434.55"),
]:
    idx = int(np.argmin(np.abs(f - c)))
    spec.add_trace(
        go.Scatter(
            x=[f[idx]],
            y=[y[idx]],
            mode="markers+text",
            marker=dict(size=5, color=AMBER, line=dict(color="#FFFFFF", width=1)),
            text=[f"{label}"],
            textposition="top center",
            textfont=dict(size=8.5, color="#C9D3DE"),
            hoverinfo="skip",
        )
    )
L = layout(992, 178, "Frequency (MHz)", "Power (dB)")
L["yaxis"]["range"] = [-105, -28]
L["xaxis"]["tickvals"] = [432.8, 433.2, 433.6, 434.0, 434.4, 434.8, 435.1]
L["shapes"] = [
    dict(type="line", x0=432.72, x1=435.12, y0=-60, y1=-60,
         line=dict(color="rgba(255,179,0,0.30)", width=1, dash="dot")),
]
L["annotations"] = [
    dict(x=435.07, y=-58.2, text="detect threshold", showarrow=False,
         font=dict(size=8, color="rgba(255,179,0,0.75)"), xanchor="right"),
]
spec.update_layout(**L)

# ---------------------------------------------------------------------------
# 2) SPECTRUM WATERFALL
# ---------------------------------------------------------------------------
rows, cols = 78, 380
fx = np.linspace(432.72, 435.12, cols)
z = -97 + rng.normal(0, 2.1, (rows, cols))
z += 3.0 * np.exp(-0.5 * ((fx - 434.0) / 0.7) ** 2)[None, :] * rng.uniform(0.4, 1.0, (rows, 1))
signals = [
    (0.79, 433.18, 0.050, 48, 0.00110),
    (0.66, 433.92, 0.034, 42, -0.00070),
    (0.58, 434.55, 0.055, 54, 0.00140),
    (0.44, 434.05, 0.020, 60, -0.00040),
    (0.36, 434.83, 0.030, 66, 0.00060),
]
for strength, c0, w, amp, drift in signals:
    for i in range(rows):
        c = c0 + drift * (i - rows / 2)
        z[i] += strength * amp * 1.35 * np.exp(-0.5 * ((fx - c) / w) ** 2)
# weak horizontal carriers -> continuous streaks
z += 5.0 * np.exp(-0.5 * ((fx - 433.62) / 0.012) ** 2)[None, :]
z = np.clip(z, -100, -34)

wf = go.Figure(
    go.Heatmap(
        z=z,
        x=fx,
        y=np.arange(rows),
        colorscale=[
            [0.00, "#05070F"],
            [0.18, "#0A1B3D"],
            [0.38, "#0A4F8A"],
            [0.58, "#00A6C8"],
            [0.74, "#00E5FF"],
            [0.88, "#FFD54A"],
            [1.00, "#FF3B30"],
        ],
        zmin=-100,
        zmax=-38,
        showscale=False,
        hoverinfo="skip",
        xgap=0,
        ygap=0,
    )
)
L = layout(992, 166, "Frequency (MHz)", "Time")
L["yaxis"].update(autorange="reversed", tickvals=[0, 20, 40, 60, 77],
                  ticktext=["now", "-2s", "-4s", "-6s", "-8s"])
L["xaxis"]["tickvals"] = [432.8, 433.2, 433.6, 434.0, 434.4, 434.8, 435.1]
wf.update_layout(**L)

# ---------------------------------------------------------------------------
# 3) MODULATION CLASSIFICATION
# ---------------------------------------------------------------------------
mod_labels = ["QPSK", "QAM16", "BPSK", "GFSK", "8PSK", "QAM64"]
mod_vals = [0.82, 0.09, 0.04, 0.02, 0.01, 0.01]
colors = [CYAN, "#33465C", "#33465C", "#33465C", "#33465C", "#33465C"]
mod = go.Figure(
    go.Bar(
        x=mod_vals,
        y=mod_labels,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        width=0.58,
        text=[f"{v:.2f}" for v in mod_vals],
        textposition="outside",
        textfont=dict(size=10, color="#C9D3DE"),
        cliponaxis=False,
    )
)
L = layout(448, 166, "", "", left=58)
L["margin"]["r"] = 26
L["xaxis"].update(range=[0, 1.0], tickvals=[0, 0.25, 0.5, 0.75, 1.0],
                  gridcolor=GRID, title=None)
L["yaxis"].update(autorange="reversed", tickfont=dict(size=10, color="#C9D3DE"),
                  gridcolor="rgba(0,0,0,0)")
L["bargap"] = 0.42
mod.update_layout(**L)

# ---------------------------------------------------------------------------
# 4) I/Q TRACE + CONSTELLATION INSET
# ---------------------------------------------------------------------------
n = 280
t = np.arange(n)
iq_i = 0.66 * np.sin(2 * np.pi * 5.2 * t / n) + 0.03 * rng.normal(size=n)
iq_q = 0.58 * np.cos(2 * np.pi * 4.6 * t / n + 0.55) + 0.03 * rng.normal(size=n)

iq = go.Figure()
for dx, op in [(-0.012, 0.16), (-0.006, 0.24)]:
    iq.add_trace(go.Scatter(x=t, y=iq_i + dx * 8, mode="lines",
                            line=dict(color=f"rgba(0,229,255,{op})", width=1), hoverinfo="skip"))
    iq.add_trace(go.Scatter(x=t, y=iq_q + dx * 8, mode="lines",
                            line=dict(color=f"rgba(255,79,216,{op})", width=1), hoverinfo="skip"))
iq.add_trace(go.Scatter(x=t, y=iq_i, mode="lines",
                        line=dict(color="rgba(0,229,255,0.20)", width=4), hoverinfo="skip"))
iq.add_trace(go.Scatter(x=t, y=iq_i, mode="lines",
                        line=dict(color=CYAN, width=1.5)))
iq.add_trace(go.Scatter(x=t, y=iq_q, mode="lines",
                        line=dict(color="rgba(255,79,216,0.20)", width=4), hoverinfo="skip"))
iq.add_trace(go.Scatter(x=t, y=iq_q, mode="lines",
                        line=dict(color=MAGENTA, width=1.5)))
# constellation inset
clusters = np.array([[0.45, 0.45], [-0.45, 0.45], [-0.45, -0.45], [0.45, -0.45]])
pts = np.vstack([c + rng.normal(0, 0.055, (46, 2)) for c in clusters])
iq.add_trace(
    go.Scatter(
        x=pts[:, 0],
        y=pts[:, 1],
        mode="markers",
        xaxis="x2",
        yaxis="y2",
        marker=dict(size=2.6, color=CYAN, opacity=0.55, line=dict(width=0)),
        hoverinfo="skip",
    )
)
# scatter rings/annotations
iq.add_annotation(x=0.905, y=0.93, xref="paper", yref="paper",
                  text="CONSTELLATION", showarrow=False,
                  font=dict(size=7.5, color=MUTED))
L = layout(992, 146, "Sample", "Amplitude")
L["xaxis"].update(domain=[0, 0.72], range=[0, n], tickvals=[0, 64, 128, 192, 256])
L["yaxis"].update(range=[-1.8, 1.8], tickvals=[-1.5, -0.75, 0, 0.75, 1.5])
L["xaxis2"] = dict(domain=[0.755, 0.985], range=[-1.05, 1.05], visible=False)
L["yaxis2"] = dict(domain=[0.02, 0.82], range=[-1.05, 1.05], visible=False)
L["shapes"] = [
    dict(type="rect", xref="paper", yref="paper", x0=0.748, y0=0.0, x1=0.992, y1=0.97,
         line=dict(color="#2E3642", width=1), fillcolor="rgba(10,13,19,0.9)", layer="below"),
]
L["margin"] = dict(l=46, r=12, t=6, b=26)
iq.update_layout(**L)

# ---------------------------------------------------------------------------
# FIG EMBEDS
# ---------------------------------------------------------------------------
plotlyjs = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
JS = plotlyjs.read_text()


def embed(fig):
    return fig.to_html(
        include_plotlyjs=False,
        full_html=False,
        config={"displayModeBar": False, "staticPlot": True, "responsive": False},
    )


# ---------------------------------------------------------------------------
# GAUGES (hand-built SVG for crisp, compact display)
# ---------------------------------------------------------------------------
def gauge_svg(idx, value, color):
    cx, cy, r = 110.0, 105.0, 84.0

    def pt(v):
        a = math.radians(180 - v / 100 * 180)
        return cx + r * math.cos(a), cy - r * math.sin(a)

    def arc(v0, v1, stroke, width, cap="round", extra=""):
        x0, y0 = pt(v0)
        x1, y1 = pt(v1)
        large = 1 if abs(v1 - v0) > 100 else 0
        return (
            f'<path d="M {x0:.1f} {y0:.1f} A {r} {r} 0 {large} 1 {x1:.1f} {y1:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linecap="{cap}" {extra}/>'
        )

    tipx, tipy = pt(value)
    zones = [
        arc(0, 35, "#1B3B27", 13, cap="butt"),
        arc(35, 70, "#3D3014", 13, cap="butt"),
        arc(70, 100, "#40181B", 13, cap="butt"),
    ]
    zx, zy = pt(70.0)
    ox, oy = pt(0)
    nx, ny = pt(100)
    return f"""
<svg viewBox="0 0 220 122" preserveAspectRatio="xMidYMid meet" class="gauge-svg">
  <defs>
    <filter id="glow{idx}" x="-60%" y="-60%" width="220%" height="220%">
      <feGaussianBlur stdDeviation="3.2" result="blur"/>
      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
  </defs>
  {''.join(zones)}
  {arc(0, value, color, 7, extra=f'filter="url(#glow{idx})"')}
  <line x1="{zx:.1f}" y1="{zy:.1f}" x2="{cx + (r - 13) * math.cos(math.radians(180 - 70 / 100 * 180)):.1f}"
        y2="{cy - (r - 13) * math.sin(math.radians(180 - 70 / 100 * 180)):.1f}"
        stroke="#E8EDF2" stroke-width="1.1" opacity="0.65"/>
  <circle cx="{tipx:.1f}" cy="{tipy:.1f}" r="4.2" fill="{color}" stroke="#FFFFFF" stroke-width="1"/>
  <text x="{ox + 6:.1f}" y="{oy - 2:.1f}" fill="#6F7B89" font-size="9" text-anchor="middle" font-family="{FONT}">0</text>
  <text x="{nx - 6:.1f}" y="{ny - 2:.1f}" fill="#6F7B89" font-size="9" text-anchor="middle" font-family="{FONT}">100</text>
</svg>
"""


gauge_unknown = gauge_svg(1, 68, AMBER)
gauge_threat = gauge_svg(2, 86, RED)

# ---------------------------------------------------------------------------
# TABLES
# ---------------------------------------------------------------------------
det_rows = [
    ("14:32:07.412", "434.921", "QPSK", "0.82", "68%", "HIGH", "ALERT"),
    ("14:32:07.008", "433.204", "QAM16", "0.71", "74%", "HIGH", "COUNTER"),
    ("14:32:06.604", "435.560", "GFSK", "0.64", "41%", "MED", "MONITOR"),
    ("14:32:06.201", "432.887", "BPSK", "0.77", "22%", "LOW", "IGNORE"),
    ("14:32:05.797", "434.332", "8PSK", "0.59", "57%", "MED", "MONITOR"),
    ("14:32:05.394", "433.671", "QAM64", "0.55", "31%", "LOW", "IGNORE"),
]
DCOL = {"ALERT": "#FF7A1A", "COUNTER": RED, "MONITOR": AMBER, "IGNORE": "#8B95A3"}
TCOL = {"HIGH": RED, "MED": AMBER, "LOW": GREEN}

det_html = "".join(
    f"""<tr>
      <td class="mono">{ts}</td><td class="mono num">{freq}</td><td>{modn}</td>
      <td class="mono num">{conf}</td><td class="mono num">{unk}</td>
      <td><span class="threat" style="color:{TCOL[thr]}">{thr}</span></td>
      <td><span class="dec" style="color:{DCOL[dec]}">{dec}</span></td>
    </tr>"""
    for ts, freq, modn, conf, unk, thr, dec in det_rows
)

log_rows = [
    ("14:32:07.412", "ALERT", RED, "Unknown modulation, high threat"),
    ("14:32:07.210", "COUNTER", RED, "Unknown >70% + HIGH threat (logged only)"),
    ("14:32:06.604", "MONITOR", AMBER, "GFSK 435.560 MHz · confidence 0.64"),
    ("14:32:06.201", "IGNORE", "#8B95A3", "BPSK 432.887 MHz · known emitter"),
    ("14:32:05.797", "MONITOR", AMBER, "8PSK 434.332 MHz · unknown 57%"),
    ("14:32:05.394", "IGNORE", "#8B95A3", "QAM64 433.671 MHz · low threat"),
    ("14:32:04.990", "MONITOR", AMBER, "Scan sweep 432.7 – 435.1 MHz complete"),
]
log_html = "".join(
    f"""<div class="log-row">
      <span class="log-dot" style="background:{c}; box-shadow:0 0 6px {c}88;"></span>
      <span class="log-time">{ts}</span>
      <span class="log-act" style="color:{c}">{act}</span>
      <span class="log-txt">{txt}</span>
    </div>"""
    for ts, act, c, txt in log_rows
)

# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
html = f"""<!doctype html>
<html><head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 1600px; height: 1000px; overflow: hidden; background: #030407; }}
  body {{ font-family: {FONT}; -webkit-font-smoothing: antialiased; }}
  .stage {{
    width: 1600px; height: 1000px; display: flex; align-items: center; justify-content: center;
    background: radial-gradient(1200px 700px at 50% 42%, #0B0D13 0%, #050609 55%, #020305 100%);
  }}
  .laptop {{
    width: 1584px; height: 966px; border-radius: 24px; background: #0A0B10;
    border: 1px solid #262932; padding: 18px 22px 22px; position: relative;
    box-shadow: 0 32px 90px rgba(0,0,0,0.85), 0 2px 0 rgba(255,255,255,0.03) inset,
                0 0 0 1px #1A1D24;
  }}
  .cam {{
    position: absolute; top: 7px; left: 50%; transform: translateX(-50%);
    width: 4px; height: 4px; border-radius: 50%; background: #1E2430;
    box-shadow: 0 0 0 1px #05060A;
  }}
  .screen {{
    width: 100%; height: 100%; background: {BG}; border-radius: 8px;
    padding: 12px 16px; display: flex; flex-direction: column; gap: 10px;
    border: 1px solid #151922; position: relative; overflow: hidden;
  }}
  .screen:after {{
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background: linear-gradient(180deg, rgba(255,255,255,0.018), transparent 18%);
    border-radius: 8px;
  }}

  /* header */
  .hdr {{ height: 58px; display: flex; align-items: center; justify-content: space-between; gap: 16px; }}
  .title {{ color: #F3F6FA; font-size: 21px; font-weight: 700; letter-spacing: 0.1px; line-height: 1.1; }}
  .sub {{ color: #6F7B89; font-size: 9.5px; font-weight: 600; letter-spacing: 1.55px; margin-top: 5px; }}
  .pills {{ display: flex; align-items: center; gap: 8px; flex-wrap: nowrap; }}
  .pill {{
    background: #12151E; border: 1px solid {BORDER}; border-radius: 999px;
    padding: 5px 11px; font-size: 10.5px; color: #9AA5B3; white-space: nowrap;
    display: flex; align-items: center; gap: 5px; box-shadow: 0 1px 0 rgba(255,255,255,0.02) inset;
  }}
  .pill b {{ font-weight: 600; }}
  .dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
  .dot.green {{ background: {GREEN}; box-shadow: 0 0 8px {GREEN}aa, 0 0 2px {GREEN}; }}
  .cyan {{ color: {CYAN}; }} .amber {{ color: {AMBER}; }} .green {{ color: {GREEN}; }} .red {{ color: {RED}; }}

  /* grid */
  .grid {{
    flex: 1; min-height: 0; display: grid;
    grid-template-columns: 2.15fr 1fr;
    grid-template-rows: 218px 206px 186px 190px;
    gap: 10px;
  }}
  .card {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
    box-shadow: 0 10px 24px rgba(0,0,0,0.30), inset 0 1px 0 rgba(255,255,255,0.025);
    padding: 9px 12px 10px; min-height: 0; overflow: hidden; position: relative;
    display: flex; flex-direction: column;
  }}
  .card-h {{
    display: flex; align-items: center; justify-content: space-between;
    color: #AEB8C6; font-size: 10.5px; font-weight: 600; letter-spacing: 0.35px;
    margin-bottom: 3px; white-space: nowrap; flex: 0 0 auto;
  }}
  .tag {{
    font-size: 8px; font-weight: 700; letter-spacing: 0.7px; padding: 2px 6px;
    border-radius: 4px; border: 1px solid #2A2E36; color: #7C8795; background: #14171F;
  }}
  .tag.amber {{ color: {AMBER}; border-color: rgba(255,179,0,0.30); background: rgba(255,179,0,0.07); }}
  .tag.red {{ color: {RED}; border-color: rgba(255,59,48,0.30); background: rgba(255,59,48,0.07); }}
  .tag.cyan {{ color: {CYAN}; border-color: rgba(0,229,255,0.25); background: rgba(0,229,255,0.06); }}
  .plot {{ flex: 1; min-height: 0; }}
  .plot .js-plotly-plot, .plot .plotly {{ width: 100% !important; }}
  .plot .main-svg {{ background: transparent !important; }}

  /* right stack */
  .rstack {{ display: flex; flex-direction: column; gap: 10px; min-height: 0; }}
  .gauge-card {{ padding: 7px 12px 8px; }}
  .gauge-row {{ flex: 1; min-height: 0; display: flex; align-items: center; gap: 4px; }}
  .gauge-wrap {{ width: 138px; flex: 0 0 138px; height: 72px; }}
  .gauge-svg {{ width: 138px; height: 72px; display: block; }}
  .gauge-side {{ flex: 1; min-width: 0; padding-left: 6px; }}
  .gauge-val {{ font-size: 27px; font-weight: 700; line-height: 1.0; letter-spacing: -0.4px; }}
  .gauge-val .pct {{ font-size: 14px; font-weight: 600; margin-left: 1px; color: #8B95A3; }}
  .gauge-meta {{ font-size: 9px; color: #77828F; margin-top: 4px; white-space: nowrap; }}
  .gauge-meta b {{ color: #B7C1CE; font-weight: 600; }}
  .gauge-status {{ font-size: 8.5px; font-weight: 700; letter-spacing: 1px; margin-top: 3px; }}

  /* decision */
  .decision {{ padding: 9px 12px 8px; }}
  .decision-main {{ display: flex; align-items: baseline; gap: 12px; padding: 2px 2px 0; }}
  .big {{ font-size: 40px; font-weight: 800; letter-spacing: 0.5px; line-height: 1.0; color: {RED};
          text-shadow: 0 0 22px rgba(255,59,48,0.45); }}
  .reason {{ font-size: 10.5px; color: #A7B1BF; line-height: 1.25; max-width: 250px; }}
  .alert-panel {{ margin-top: 7px; border-top: 1px solid #232A36; padding-top: 5px; flex: 1; min-height: 0; }}
  .alert-h {{ display: flex; justify-content: space-between; color: #8B95A3; font-size: 8px;
              font-weight: 700; letter-spacing: 1px; margin-bottom: 3px; }}
  .alert-row {{ display: flex; align-items: center; gap: 6px; font-size: 9.5px; padding: 3.5px 0;
                border-bottom: 1px solid #1E2330; color: #C6CFDA; white-space: nowrap; overflow: hidden; }}
  .alert-row:last-child {{ border-bottom: none; }}
  .a-time {{ color: #77828F; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 9px; }}
  .a-txt {{ flex: 1; overflow: hidden; text-overflow: ellipsis; }}
  .a-badge {{ font-size: 7.5px; font-weight: 700; letter-spacing: 0.5px; color: {RED};
              border: 1px solid rgba(255,59,48,0.35); background: rgba(255,59,48,0.08);
              border-radius: 3px; padding: 1px 4px; }}

  /* detections table */
  table.det {{ width: 100%; border-collapse: collapse; font-size: 10.5px; color: #C9D3DE; }}
  table.det th {{
    text-align: left; font-size: 8.5px; font-weight: 700; letter-spacing: 0.8px;
    color: #7C8795; padding: 0 0 5px; border-bottom: 1px solid #2A303B; text-transform: uppercase;
  }}
  table.det td {{ padding: 4.4px 0; border-bottom: 1px solid #1E2330; }}
  table.det tr:nth-child(even) td {{ background: rgba(255,255,255,0.012); }}
  table.det tr:last-child td {{ border-bottom: none; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 9.8px; }}
  .num {{ text-align: right; padding-right: 14px !important; }}
  .threat {{ font-weight: 700; font-size: 9.5px; letter-spacing: 0.4px; }}
  .dec {{ font-weight: 700; font-size: 9.8px; letter-spacing: 0.5px; }}

  /* log */
  .log {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .log-row {{ display: flex; align-items: center; gap: 7px; padding: 4.2px 1px;
              border-bottom: 1px solid #1E2330; font-size: 9.6px; white-space: nowrap; overflow: hidden; }}
  .log-row:last-child {{ border-bottom: none; }}
  .log-dot {{ width: 5px; height: 5px; border-radius: 50%; flex: 0 0 5px; }}
  .log-time {{ color: #77828F; font-size: 9.3px; }}
  .log-act {{ font-weight: 700; width: 62px; font-size: 9.3px; letter-spacing: 0.3px; }}
  .log-txt {{ color: #AEB8C6; overflow: hidden; text-overflow: ellipsis; }}
</style>
<script>{JS}</script>
</head>
<body>
<div class="stage"><div class="laptop"><div class="cam"></div>
<div class="screen">
  <div class="hdr">
    <div>
      <div class="title">Cognitive Electronic Warfare &mdash; Live RF Dashboard</div>
      <div class="sub">LIVE RF MONITORING &nbsp;&middot;&nbsp; SPECTRUM INTELLIGENCE &nbsp;&middot;&nbsp; RECEIVE-ONLY</div>
    </div>
    <div class="pills">
      <div class="pill"><span class="dot green"></span>SDR: <b class="green">Connected</b></div>
      <div class="pill">Center: <b class="cyan">433.92 MHz</b></div>
      <div class="pill">Sample Rate: <b class="cyan">2.4 MS/s</b></div>
      <div class="pill">Latency: <b class="amber">42 ms</b></div>
      <div class="pill">Samples/s: <b class="green">2.4M</b></div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-h"><span>Live RF Spectrum</span><span class="tag cyan">FFT 4096</span></div>
      <div class="plot">{embed(spec)}</div>
    </div>

    <div class="rstack">
      <div class="card gauge-card">
        <div class="card-h"><span>Unknown Signal Probability</span><span class="tag amber">ELEVATED</span></div>
        <div class="gauge-row">
          <div class="gauge-wrap">{gauge_unknown}</div>
          <div class="gauge-side">
            <div class="gauge-val amber">68<span class="pct">%</span></div>
            <div class="gauge-meta">Threshold <b>70%</b> &nbsp;&middot;&nbsp; open-set</div>
            <div class="gauge-meta" style="color:{AMBER}; opacity:.85">&#9650; 4.2% / 10 s</div>
          </div>
        </div>
      </div>
      <div class="card gauge-card">
        <div class="card-h"><span>Threat Level</span><span class="tag red">CRITICAL</span></div>
        <div class="gauge-row">
          <div class="gauge-wrap">{gauge_threat}</div>
          <div class="gauge-side">
            <div class="gauge-val red">86<span class="pct">%</span></div>
            <div class="gauge-meta">Classification <b class="red">HIGH</b> &nbsp;&middot;&nbsp; hostile</div>
            <div class="gauge-meta" style="color:{RED}; opacity:.85">&#9650; 9.1% / 10 s</div>
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-h"><span>Spectrum Waterfall</span><span class="tag">8 s HISTORY</span></div>
      <div class="plot">{embed(wf)}</div>
    </div>

    <div class="card">
      <div class="card-h"><span>Modulation Classification</span><span class="tag cyan">CNN + OPENMAX</span></div>
      <div class="plot">{embed(mod)}</div>
    </div>

    <div class="card">
      <div class="card-h"><span>I/Q Signal</span>
        <span style="display:flex;gap:12px;align-items:center;font-size:9px;color:#77828F">
          <span><span style="display:inline-block;width:10px;height:2px;background:{CYAN};vertical-align:middle"></span> I</span>
          <span><span style="display:inline-block;width:10px;height:2px;background:{MAGENTA};vertical-align:middle"></span> Q</span>
          <span class="tag">2.4 MS/s</span>
        </span>
      </div>
      <div class="plot">{embed(iq)}</div>
    </div>

    <div class="card decision">
      <div class="card-h"><span>System Decision</span><span class="tag red">ACTION REQUIRED</span></div>
      <div class="decision-main">
        <div class="big">ALERT</div>
        <div class="reason">Unknown modulation,<br>high threat signature</div>
      </div>
      <div class="alert-panel">
        <div class="alert-h"><span>ALERT PANEL</span><span style="color:{RED}">3 FLAGGED</span></div>
        <div class="alert-row"><span class="log-dot" style="background:{RED}"></span><span class="a-time">14:32:07</span>
          <span class="a-txt">434.921 MHz &middot; QPSK &middot; unknown 68%</span><span class="a-badge">HIGH</span></div>
        <div class="alert-row"><span class="log-dot" style="background:{RED}"></span><span class="a-time">14:32:07</span>
          <span class="a-txt">433.204 MHz &middot; QAM16 &middot; unknown 74%</span><span class="a-badge">HIGH</span></div>
        <div class="alert-row"><span class="log-dot" style="background:{AMBER}"></span><span class="a-time">14:32:06</span>
          <span class="a-txt">435.560 MHz &middot; GFSK &middot; unknown 41%</span>
          <span class="a-badge" style="color:{AMBER};border-color:rgba(255,179,0,.35);background:rgba(255,179,0,.08)">MED</span></div>
      </div>
    </div>

    <div class="card">
      <div class="card-h"><span>Recent Detections</span>
        <span style="font-size:9px;color:#77828F;letter-spacing:0">1 284 events &nbsp;&middot;&nbsp; 6 shown</span></div>
      <table class="det">
        <thead><tr>
          <th>Timestamp</th><th style="text-align:right;padding-right:14px">Freq (MHz)</th><th>Modulation</th>
          <th style="text-align:right;padding-right:14px">Confidence</th><th style="text-align:right;padding-right:14px">Unknown Prob</th>
          <th>Threat</th><th>Decision</th>
        </tr></thead>
        <tbody>{det_html}</tbody>
      </table>
    </div>

    <div class="card">
      <div class="card-h"><span>Decision Log</span><span class="tag">STREAMING</span></div>
      <div class="log">{log_html}</div>
    </div>
  </div>
</div></div></div>
</body></html>
"""

(OUT / "cew_mockup.html").write_text(html)
print("wrote", OUT / "cew_mockup.html", len(html), "bytes")
