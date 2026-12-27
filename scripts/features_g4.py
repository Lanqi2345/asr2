"""Blind, sample-level rescoring of G3's unsuppressed step candidates."""
import numpy as np

from features_g2 import analyze, ramp
from features_g3 import suppress


WINDOWS_MS = (0.5, 1, 2, 5, 10)


def transient_shape(y, i, rate):
    """Measure nearby competing jumps, excluding the proposed join itself."""
    widths = [max(2, round(rate * ms / 1000)) for ms in WINDOWS_MS]
    w = widths[-1]
    # 2*w+2 samples yield w differences on each side of y[i] - y[i-1].
    # G2 supplies >=25 ms per side. The slice stop is exclusive.
    delta = np.abs(np.diff(y[i - w - 1:i + w + 1]))
    peak = delta[w]
    neighbors = np.maximum(delta[:w][::-1], delta[w + 1:])
    maxima = np.maximum.accumulate(neighbors)
    ratios = peak / np.maximum(maxima[np.array(widths) - 1], 1e-6)
    # Bound each scale first so one very quiet neighborhood cannot dominate.
    isolation = float(np.average(ramp(ratios, 1., 2.8), weights=[1, 2, 3, 2, 1]))

    # Count occupied 0.5 ms bins, rather than samples, for comparable burst
    # estimates at different sample rates. Include the center bin separately.
    strong = delta >= max(.5 * peak, 1e-6)
    strong[w] = False
    offsets = np.flatnonzero(strong) - w
    bins = np.unique(np.rint(offsets * 2000 / rate).astype(int))
    occupied = len(bins)
    span_ms = float(np.ptp(np.r_[offsets, 0]) * 1000 / rate)
    burst = float(ramp(occupied, 1, 9) * ramp(span_ms, .5, 5))
    evidence = {f"isolation_{ms:g}ms": float(r) for ms, r in zip(WINDOWS_MS, ratios)}
    evidence.update(multiscale_isolation=isolation, active_neighbor_bins=occupied,
                    transient_span_ms=span_ms, burst=burst)
    return evidence


def rescore(p, y, rate):
    shape = transient_shape(y, p["sample"], rate)
    hp = ramp(np.log1p(p["highpass_ratio"]), np.log(5), np.log(31))
    lpc = ramp(p["lpc_ratio"], 3, 14)
    jump = ramp(p["jump_ratio"], 3, 10)
    base = (.25 * hp + .20 * lpc + .35 * shape["multiscale_isolation"] + .20 * jump)
    # Attenuate bursts, but do not veto a splice during speech.
    absolute = float(base * p["reliability"] * (1 - .35 * shape["burst"]))
    old = max(0., p["step_score"] - .08 * p["background_change"] * p["reliability"])
    return dict(p, **shape, branch="step", g3_score_before_merge=old,
                absolute_score=absolute, score=absolute)


def adapt(steps):
    """Bound the effect of local background. No per-file detection quota."""
    if not steps:
        return
    steps.sort(key=lambda p: p["sample"])
    times = np.array([p["time_s"] for p in steps])
    scores = np.array([p["absolute_score"] for p in steps])
    # Compare with proposals within 2.5 s, excluding ±100 ms at the event.
    lo, left, right, hi = [np.searchsorted(times, times + shift)
                           for shift in (-2.5, -.1, .1, 2.5)]
    for j, p in enumerate(steps):
        factor = 1.
        background = np.r_[scores[lo[j]:left[j]], scores[right[j]:hi[j]]]
        if len(background) >= 12:
            median = np.median(background)
            spread = max(.05, 1.4826 * np.median(abs(background - median)))
            z = (scores[j] - median) / spread
            # At most 10% boost. Weak absolute evidence stays weak.
            factor = float(.80 + .30 * ramp(z, 1., 5.))
        p["local_factor"] = factor
        p["score"] = float(min(1., scores[j] * factor))


def scan_g4(y, rate, merge_s):
    if not 8000 <= rate <= 192000 or len(y) < rate // 2 or not np.isfinite(y).all():
        raise ValueError("Expected finite audio, 8–192 kHz, at least 0.5 seconds")
    steps, hints = [], []
    for start in range(0, len(y), 15 * rate):
        end = min(len(y), start + 15 * rate)
        offset = max(0, start - 2 * rate)
        for p in analyze(y[offset:end + 2 * rate], rate, offset, len(y)):
            if not start <= p["sample"] < end:
                continue
            if p["background_change"] >= .5:
                hints.append(dict(sample=p["sample"], time_s=p["time_s"],
                                  score=p["background_change"], window_ms=p["background_window_ms"]))
            if p["highpass_ratio"] > 0:
                steps.append(rescore(p, y, rate))
    # Adapt across analysis-block boundaries, then choose which peaks survive.
    adapt(steps)
    kept = suppress([p for p in steps if p["score"] > 0], max(1, round(merge_s * rate)))
    return kept, suppress(hints, max(1, round(.5 * rate)))
