"""Waveform candidates used internally by Unified V2."""
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import find_peaks, lfilter


def lpc_error(history, future, order):
    """Fit only on one side and predict forward, including the first test sample."""
    r = np.array([np.dot(history[k:], history[:len(history) - k]) for k in range(order + 1)])
    r[0] += max(1e-9, .001 * r[0])
    coeff = solve_toeplitz(r[:-1], r[1:])
    residual = lfilter(np.r_[1., -coeff], [1.], np.r_[history, future])
    baseline = residual[order:len(history)]
    scale = max(np.sqrt(np.mean(baseline ** 2)), 2 / 32768)
    return abs(residual[len(history):]) / scale


def ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0., 1.)


def step_candidates(y, rate):
    # A step at sample i produces [1,-2,1] in the third difference.
    # Scan every sample, independently of the phase of the 5 ms grid.
    hp = np.diff(y, n=3)
    guard = max(4, round(rate * .00025))
    width = round(rate * .003)
    margin = width + guard
    sums = np.r_[0., np.cumsum(hp ** 2)]
    parts = []
    for first in range(margin, len(hp) - margin - 2, rate):
        j = np.arange(first, min(first + rate, len(hp) - margin - 2))
        a, b, c = hp[j], hp[j + 1], hp[j + 2]
        projection = abs(a - 2*b + c) / np.sqrt(6.)
        fit = projection / np.sqrt(a*a + b*b + c*c + 1e-12)
        l = j - guard
        r = j + 3 + guard
        floor = np.maximum(sums[l] - sums[l-width], sums[r+width] - sums[r])
        ratio = projection / np.sqrt(np.maximum(floor, 0) / width + 1e-10)
        parts.append(ratio * fit ** 2)
    response = np.concatenate(parts)
    # hp[j] spans y[j:j+4], so the first changed sample is j+3.
    peaks = find_peaks(response, height=3., distance=max(1, round(.002 * rate)))[0]
    return peaks + margin + 3, response[peaks]


def boundary_cues(y, i, rate):
    width = round(.025 * rate)
    left, right = y[i-width:i], y[i:i+width]
    order = min(32, max(8, round(rate * .00075)))
    # Fit at the exact proposed sample, not at the enclosing frame boundary.
    f = float(lpc_error(left, right[:1], order)[0])
    b = float(lpc_error(right[::-1], left[-1:], order)[0])
    bilateral = np.sqrt(min(f, 40.) * min(b, 40.))
    radius = round(.002 * rate)
    dl, dr = np.diff(left[-radius:]), np.diff(right[:radius])
    scale = np.sqrt(max(np.mean(dl ** 2), np.mean(dr ** 2)) + 1e-10)
    jump = abs(y[i] - y[i-1]) / scale
    # Neighboring large derivatives are common in clicks, plosives and
    # periodic audio. A lone break earns stronger evidence than a burst.
    contrast = abs(y[i] - y[i-1]) / (max(abs(dl).max(), abs(dr).max()) + 1e-6)
    quiet, loud = sorted((np.mean(left ** 2), np.mean(right ** 2)))
    gain_db = 10 * np.log10((loud + 1e-12) / (quiet + 1e-12))
    return bilateral, jump, contrast, gain_db


def analyze(y, rate, offset, full_length):
    positions, response = step_candidates(y, rate)
    proposals = {int(i): float(v) for i, v in zip(positions, response)}
    width = round(.025 * rate)
    for i, highpass in proposals.items():
        if i < width or i + width > len(y):
            continue
        residual, jump, contrast, gain_db = boundary_cues(y, i, rate)
        available = min(offset + i, full_length - offset - i) / rate
        isolated = ramp(contrast, .85, 2.8)
        uncertainty = ramp(gain_db, 14, 42) * (1 - .65 * isolated)
        reliability = 1 - uncertainty * (.25 + .35 * (1 - ramp(available, 0, .6)))
        yield dict(sample=int(offset + i), time_s=float((offset + i) / rate),
                   highpass_ratio=highpass, lpc_ratio=float(residual), jump_ratio=float(jump),
                   gain_change_db=float(gain_db), reliability=float(reliability))


def suppress(points, spacing):
    kept = {}
    for p in sorted(points, key=lambda row: (-row["score"], row["sample"])):
        bucket = p["sample"] // spacing
        if all(abs(p["sample"] - kept[j]["sample"]) >= spacing
               for j in (bucket - 1, bucket, bucket + 1) if j in kept):
            kept[bucket] = p
    return sorted(kept.values(), key=lambda row: row["sample"])


WINDOWS_MS = (0.5, 1, 2, 5, 10)


def transient_shape(y, i, rate):
    """Measure nearby competing jumps, excluding the proposed join itself."""
    widths = [max(2, round(rate * ms / 1000)) for ms in WINDOWS_MS]
    w = widths[-1]
    # 2*w+2 samples yield w differences on each side of y[i] - y[i-1].
    # The scan supplies >=25 ms per side. The slice stop is exclusive.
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
    return dict(p, **shape, absolute_score=absolute, score=absolute)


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


def scan_candidates(y, rate, merge_s):
    if not 8000 <= rate <= 192000 or len(y) < rate // 2 or not np.isfinite(y).all():
        raise ValueError("Expected finite audio, 8–192 kHz, at least 0.5 seconds")
    steps = []
    for start in range(0, len(y), 15 * rate):
        end = min(len(y), start + 15 * rate)
        offset = max(0, start - 2 * rate)
        for p in analyze(y[offset:end + 2 * rate], rate, offset, len(y)):
            if not start <= p["sample"] < end:
                continue
            steps.append(rescore(p, y, rate))
    # Adapt across analysis-block boundaries, then choose which peaks survive.
    adapt(steps)
    kept = suppress([p for p in steps if p["score"] > 0], max(1, round(merge_s * rate)))
    return kept
