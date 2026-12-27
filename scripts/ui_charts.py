"""Interactive plots for the local audio review app."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import stft

TEAL = "#00867D"
RED = "#D3482C"
BLUE = "#4458C8"


def envelope(y, rate, offset=0):
    # Preserve both extremes per bin, including very short impulses.
    stride = max(1, int(np.ceil(len(y) / 3500)))
    start = np.arange(0, len(y), stride)
    if stride == 1:
        return (offset + start) / rate, y
    low, high = np.minimum.reduceat(y, start), np.maximum.reduceat(y, start)
    return np.repeat((start + offset) / rate, 2), np.column_stack((low, high)).ravel()


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=8, r=14, b=10, t=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#F6F9FC",
                      font=dict(color="#40526A", size=12), showlegend=False,
                      dragmode="zoom", hovermode="closest")
    fig.update_xaxes(gridcolor="#DFE7F0", zeroline=False)
    fig.update_yaxes(gridcolor="#DFE7F0", zeroline=False)
    return fig


def waveform(y, rate, hits, truth, candidates=None, threshold=None, offset=0):
    scored = candidates is not None
    fig = make_subplots(rows=2 if scored else 1, cols=1, shared_xaxes=True,
                        row_heights=[.68, .32] if scored else [1], vertical_spacing=.05)
    x, z = envelope(y, rate, offset)
    fig.add_trace(go.Scatter(x=x, y=z, mode="lines", line=dict(color=TEAL, width=1),
                             hovertemplate="%{x:.5f} s · %{y:.4f}<extra></extra>"), row=1, col=1)
    fig.update_yaxes(title_text="振幅", row=1, col=1)
    if scored:
        times = [p["time_s"] for p in candidates]
        scores = [p["score"] for p in candidates]
        fig.add_trace(go.Scatter(x=times, y=scores, mode="markers",
                                 marker=dict(size=6, color=[RED if s >= threshold else "#91A4BB" for s in scores]),
                                 hovertemplate="%{x:.6f} s · 分数 %{y:.4f}<extra></extra>"), row=2, col=1)
        fig.add_hline(y=threshold, line_color="#67778E", line_dash="dash", row=2, col=1,
                      exclude_empty_subplots=False)
        ceiling = max([1., threshold, *scores])
        fig.update_yaxes(title_text="分数", range=[-.04 * ceiling, 1.06 * ceiling], row=2, col=1)
    begin, end = offset / rate, (offset + len(y)) / rate
    for times, color, dash, width in ((truth, BLUE, "dash", 4), (hits, RED, "solid", 1.6)):
        # One trace per layer keeps long lists of markers responsive.
        stamps = [t for t in times if begin <= t <= end]
        if stamps:
            amplitude = max(float(np.max(abs(z))), .0001) * 1.06
            fig.add_trace(go.Scatter(x=[v for t in stamps for v in (t, t, None)],
                                     y=[-amplitude, amplitude, None] * len(stamps), mode="lines",
                                     line=dict(color=color, dash=dash, width=width),
                                     hovertemplate="%{x:.7f} s<extra></extra>"), row=1, col=1)
    fig.update_xaxes(range=[begin, end])
    fig.update_xaxes(title_text="时间（秒）", row=2 if scored else 1, col=1)
    return style(fig, 370 if scored else 225)


def timeline(y, rate, results, truth):
    """One horizontal lane per scheme with a shared waveform time axis."""
    tracks = {s: r["predicted_times"] for s, r in results.items()}
    if truth:
        tracks["标注"] = truth
    height = 38 * len(tracks)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.035,
                        row_heights=[135, height])
    x, z = envelope(y, rate)
    fig.add_trace(go.Scatter(x=x, y=z, mode="lines", line=dict(color=TEAL, width=1),
                             hovertemplate="%{x:.5f} s<extra></extra>"), row=1, col=1)
    for i, (name, times) in enumerate(tracks.items()):
        fig.add_trace(go.Scatter(x=times, y=[i] * len(times), mode="markers",
                                 marker=dict(symbol="line-ns", size=17, line=dict(width=3,
                                             color=BLUE if name == "标注" else RED)),
                                 hovertemplate=name + " · %{x:.7f} s<extra></extra>"), row=2, col=1)
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(tracks))), ticktext=list(tracks),
                     range=[len(tracks)-.5, -.5], fixedrange=True, row=2, col=1)
    fig.update_xaxes(range=[0, len(y) / rate])
    fig.update_xaxes(title_text="时间（秒）", row=2, col=1)
    return style(fig, 215 + height)


def spectrum(y, rate, offset, point):
    n = min(len(y), 2 ** int(np.ceil(np.log2(rate * .025))))
    freqs, times, spec = stft(y, fs=rate, nperseg=n, noverlap=3*n//4)
    db = 20 * np.log10(np.maximum(abs(spec), 1e-6))
    skip = max(1, len(freqs) // 350)
    fig = go.Figure(go.Heatmap(x=times + offset / rate, y=freqs[::skip] / 1000,
                               z=db[::skip], colorscale="Magma", zmin=-100, zmax=-15,
                               colorbar=dict(title="dB"), hovertemplate="%{x:.4f} s · %{y:.2f} kHz<extra></extra>"))
    fig.add_vline(x=point, line_color="cyan", line_dash="dot")
    fig.update_xaxes(title_text="时间（秒）")
    fig.update_yaxes(title_text="频率（kHz）")
    return style(fig, 255)


def ranking(rows, metric):
    ordered = sorted(rows, key=lambda r: r[metric] or 0)
    values = [r[metric] or 0 for r in ordered]
    fig = go.Figure(go.Bar(y=[r["scheme"] for r in ordered], x=values, orientation="h",
                           marker_color=[TEAL if v == max(values) else "#8196BC" for v in values],
                           text=["—" if r[metric] is None else f"{v:.1%}" for r, v in zip(ordered, values)],
                           textposition="outside", cliponaxis=False, hoverinfo="skip"))
    fig.update_xaxes(range=[0, 1.14], tickformat=".0%")
    fig.update_yaxes(type="category")
    return style(fig, 365)
