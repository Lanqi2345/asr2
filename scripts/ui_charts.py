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
    stride = max(1, int(np.ceil(len(y) / 1600)))
    start = np.arange(0, len(y), stride)
    if stride == 1:
        return (offset + start) / rate, y
    low, high = np.minimum.reduceat(y, start), np.maximum.reduceat(y, start)
    return np.repeat((start + offset) / rate, 2), np.column_stack((low, high)).ravel()


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=8, r=18, b=10, t=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#F6F9F9",
                      font=dict(color="#647C87", size=12), showlegend=False,
                      dragmode="zoom", hovermode="closest")
    fig.update_xaxes(gridcolor="#E4EBEC", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#E4EBEC", zeroline=False, automargin=True)
    return fig


def waveform(y, rate, hits, truth, candidates=None, threshold=None, offset=0, curve=None):
    scored = candidates is not None
    fig = make_subplots(rows=2 if scored else 1, cols=1, shared_xaxes=True,
                        row_heights=[.68, .32] if scored else [1], vertical_spacing=.05)
    x, z = envelope(y, rate, offset)
    fig.add_trace(go.Scatter(x=x, y=z, mode="lines", line=dict(color=TEAL, width=1),
                             hovertemplate="%{x:.5f} s · %{y:.4f}<extra></extra>"), row=1, col=1)
    fig.update_yaxes(title_text="振幅", row=1, col=1)
    if scored:
        if curve:
            fig.add_trace(go.Scatter(x=curve["time_s"],
                                     y=[v if ok else None for v, ok in zip(curve["score"], curve["valid"])],
                                     mode="lines", line=dict(color=TEAL, width=1.2),
                                     hovertemplate="%{x:.3f} s · 分数 %{y:.3f}<extra></extra>"), row=2, col=1)
        times = [p["time_s"] for p in candidates]
        scores = [p["score"] for p in candidates]
        fig.add_trace(go.Scatter(x=times, y=scores, mode="markers",
                                 marker=dict(size=6, color=[RED if s >= threshold else "#91A4BB" for s in scores]),
                                 hovertemplate="%{x:.6f} s · 分数 %{y:.4f}<extra></extra>"), row=2, col=1)
        fig.add_hline(y=threshold, line_color="#67778E", line_dash="dash", row=2, col=1,
                      exclude_empty_subplots=False)
        ceiling = max([1., threshold, *scores])
        floor = min([0., threshold, *scores])
        span = ceiling - floor
        fig.update_yaxes(title_text="分数", range=[floor - .04*span, ceiling + .06*span], row=2, col=1)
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
    height = 31 * len(tracks)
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


def spectrum(y, rate, offset, point=None, hits=(), truth=()):
    n = min(len(y), 2 ** int(np.ceil(np.log2(rate * .025))))
    # Bound frame count on long recordings without resampling the audio.
    limit = 800 if point is None else 480
    if len(y) > limit * (n // 4):
        starts = np.linspace(0, len(y)-n, limit, dtype=int)
        times = (starts + n/2) / rate
        freqs = np.fft.rfftfreq(n, 1/rate)
        window = np.hanning(n)
        frames = np.lib.stride_tricks.sliding_window_view(y, n)
        skip = max(1, int(np.ceil(len(freqs)/260)))
        spec = np.concatenate([abs(np.fft.rfft(frames[idx] * window))[:, ::skip]
                               for idx in np.array_split(starts, 20)]).T / window.sum()
    else:
        freqs, times, spec = stft(y, fs=rate, nperseg=n, noverlap=3*n//4)
        skip = max(1, int(np.ceil(len(freqs)/260)))
        spec = abs(spec[::skip])
    # Only the display raster is rounded. Keep the analysis signal untouched.
    db = np.rint(20 * np.log10(np.maximum(spec, 1e-6))).clip(-120, 127).astype(np.int8)
    fig = go.Figure(go.Heatmap(x=times + offset / rate, y=freqs[::skip] / 1000,
                               z=db, colorscale="Magma", zmin=-100, zmax=-15,
                               colorbar=dict(title="dB"), hovertemplate="%{x:.4f} s · %{y:.2f} kHz<extra></extra>"))
    if point is not None:
        fig.add_vline(x=point, line_color="cyan", line_dash="dot")
    for stamps, color, dash in ((truth, "#95BDFF", "dash"), (hits, "#36FAE5", "solid")):
        if stamps:
            fig.add_trace(go.Scatter(x=[v for t in stamps for v in (t, t, None)],
                                     y=[0, rate/2000, None]*len(stamps), mode="lines",
                                     line=dict(color=color, dash=dash, width=1.5),
                                     hovertemplate="%{x:.5f} s<extra></extra>"))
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
