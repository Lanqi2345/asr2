"""Blind splice search. No speaker, transcript, known boundary or training data.

Design references (independent heuristics, not reproductions):
AES 15484, Detecting Butt-Spliced Edits in Forensic Digital Audio Recordings
and arXiv:1411.7084, environmental signatures for splice localization.
"""
import numpy as np
from scipy.signal import find_peaks

from features_g import frame_features, lpc_error


def ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0., 1.)


def signatures(y, rate, hop):
    """Compare adjacent background estimates with drift within each side."""
    bands = frame_features(y, rate, hop)[:, :12]
    n = len(y) // hop
    scores = np.zeros(n)
    scales = np.zeros(n, dtype=int)
    # Each signature uses low quantiles from whole 20 ms frames only.
    for ms in (80, 250, 600):
        w = round(ms * rate / (1000 * hop))
        grid = np.arange(2 * w, n - 2 * w + 1)
        if not len(grid):
            continue
        q = np.column_stack([
            np.quantile(np.lib.stride_tricks.sliding_window_view(column, w - 3), .2, axis=1)
            for column in bands.T
        ])
        # Remove most of the broadband gain, preserve the spectral shape.
        q -= .85 * np.median(q, axis=1, keepdims=True)
        a, b, c, d = (q[grid + shift] for shift in (-2*w, -w, 0, w))
        def distance(u, v):
            return np.median(abs(u - v), axis=1)
        across = np.minimum(distance(b, c), distance(a, d))
        drift = .5 * (distance(a, b) + distance(c, d))
        # A short burst that returns to the earlier floor gets weak support.
        delta = np.maximum(across - drift, 0)
        center = np.median(delta)
        spread = max(1., 1.4826 * np.median(abs(delta - center)))
        strength = ramp((delta - center) / spread, 1., 6.) * ramp(across, 2., 8.)
        better = strength > scores[grid]
        scores[grid[better]] = strength[better]
        scales[grid[better]] = ms
    return scores, scales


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
    hop = round(rate * .005)
    background, scales = signatures(y, rate, hop)
    positions, response = step_candidates(y, rate)
    # Persistent spectral changes can propose a smooth edit without a step.
    env_peaks = find_peaks(background, height=.25, distance=10)[0]
    proposals = {int(i): float(v) for i, v in zip(positions, response)}
    for k in env_peaks:
        proposals.setdefault(int(k * hop), 0.)
    width = round(.025 * rate)
    for i, highpass in proposals.items():
        if i < width or i + width > len(y):
            continue
        k = min(round(i / hop), len(background) - 1)
        env = float(background[k])
        residual, jump, contrast, gain_db = boundary_cues(y, i, rate)
        # Bounded cues. High-frequency shape, prediction and isolation carry
        # the direct-cut decision. No positive weight for raw loudness changes.
        hp = ramp(np.log1p(highpass), np.log(5), np.log(31))
        lpc = ramp(residual, 3, 14)
        isolated = ramp(contrast, .85, 2.8)
        step = (.40 * hp + .30 * lpc + .20 * isolated + .10 * ramp(jump, 3, 10))
        # One-sided starts and fades are less reliable, especially when the
        # detector has little context. Never blacklist a fixed time range.
        available = min(offset + i, full_length - offset - i) / rate
        uncertainty = ramp(gain_db, 14, 42) * (1 - .65 * isolated)
        reliability = 1 - uncertainty * (.25 + .35 * (1 - ramp(available, 0, .6)))
        direct = (.92 * step + .08 * env) * reliability
        persistent = (.78 * env + .22 * step) * reliability
        yield dict(sample=int(offset + i), time_s=float((offset + i) / rate),
                   score=float(max(direct, persistent)),
                   branch="step" if direct >= persistent else "environment",
                   highpass_ratio=highpass, lpc_ratio=float(residual),
                   jump_ratio=float(jump), isolation=float(contrast),
                   gain_change_db=float(gain_db), reliability=float(reliability),
                   background_change=env, background_window_ms=int(scales[k]),
                   step_score=float(direct), environment_score=float(persistent))


def detect_g2(y, rate, merge_s):
    if not 8000 <= rate <= 192000 or len(y) < rate // 2 or not np.isfinite(y).all():
        raise ValueError("Expected finite audio, 8–192 kHz, at least 0.5 seconds")
    points = []
    for start in range(0, len(y), 15 * rate):
        end = min(len(y), start + 15 * rate)
        offset = max(0, start - 2 * rate)
        for p in analyze(y[offset:end + 2 * rate], rate, offset, len(y)):
            if start <= p["sample"] < end:
                points.append(p)
    # Suppress only after both branches have been scored.
    spacing = max(1, round(merge_s * rate))
    kept = {}
    for p in sorted(points, key=lambda v: (-v["score"], v["sample"])):
        bucket = p["sample"] // spacing
        if all(abs(p["sample"] - kept[j]["sample"]) >= spacing
               for j in (bucket - 1, bucket, bucket + 1) if j in kept):
            kept[bucket] = p
    return sorted(kept.values(), key=lambda p: p["sample"])
