"""G4 plus a separate search for short prediction failures. No training or labels."""
import numpy as np
from scipy.signal import find_peaks

from features_g import lpc_error
from features_g2 import ramp
from features_g3 import suppress
from features_g4 import scan_g4


DEFAULT_THRESHOLD = .62


def proposals(y, rate):
    """Short high-order difference bursts vs. both flanks, without a step template."""
    # Normalize the eighth difference by its white-noise gain. A join at i
    # affects differences i-8 through i-1, including a change of slope.
    d = np.diff(y, n=8) / np.sqrt(12870.)
    energy = np.r_[0., np.cumsum(d * d)]
    guard = max(8, round(.0005 * rate))
    width = round(.006 * rate)
    margin = round(.030 * rate)
    idx = np.arange(margin, len(y) - margin)
    center = energy[idx] - energy[idx - 8]
    left = idx - 8 - guard
    right = idx + guard
    noise = np.maximum(energy[left] - energy[left-width], energy[right+width] - energy[right])
    strength = np.sqrt(np.maximum(center, 0) / 8 / (np.maximum(noise, 0) / width + (1/32768)**2))
    peaks = find_peaks(strength, height=3., distance=round(.004 * rate))[0]
    for k in peaks:
        yield int(idx[k]), float(strength[k])


def verify(y, rate, i, strength):
    """Fit outside the search region. Compare both directions at the same join."""
    radius = 8
    a, b = i - radius, i + radius + 1
    w = round(.025 * rate)
    order = min(32, max(8, round(.00075 * rate)))
    f = lpc_error(y[a-w:a], y[a:b], order)
    # For boundary j, the reverse target is j-1 and its history starts at j.
    r = lpc_error(y[b-1:b-1+w][::-1], y[a-1:b-1][::-1], order)[::-1]
    both = np.sqrt(np.minimum(f, 40) * np.minimum(r, 40))
    k = int(np.argmax(both))
    pos = a + k
    # Check that excess energy is concentrated at the boundary. Continuous
    # high-frequency speech and repetitive transients should score lower.
    span = round(.004 * rate)
    d = np.diff(y[pos-span:pos+span], n=8)
    e = d * d
    fraction = float(e[span-8:span].sum() / (e.sum() + 1e-12))
    support = ramp(min(f[k], r[k]), 1.5, 5.)
    prediction = ramp(both[k], 3., 10.)
    anomaly = ramp(np.log(strength), np.log(3.), np.log(14.))
    compact = ramp(fraction, .12, .75)
    score = (.45 * anomaly + .35 * prediction + .20 * compact) * (.45 + .55 * support)
    return dict(sample=pos, time_s=pos / rate, branch="residual", score=float(score),
                residual_score=float(score), difference_ratio=strength,
                forward_error=float(f[k]), backward_error=float(r[k]),
                lpc_ratio=float(both[k]), energy_fraction=fraction)


def scan_g5(y, rate, merge_s):
    baseline, hints = scan_g4(y, rate, merge_s)
    points = {p["sample"]: dict(p, g4_score=p["score"]) for p in baseline}
    block = 10 * rate
    overlap = round(.05 * rate)
    for start in range(0, len(y), block):
        offset = max(0, start - overlap)
        chunk = y[offset:start+block+overlap]
        for local, strength in proposals(chunk, rate):
            i = offset + local
            if not start <= i < start + block:
                continue
            p = verify(y, rate, i, strength)
            old = points.get(p["sample"])
            if old is None or p["score"] > old["score"]:
                if old is not None and "g4_score" in old:
                    p["g4_score"] = old["g4_score"]
                points[p["sample"]] = p
    # Correlated measurements do not get added together. Merge once more
    # because neighboring proposals may originate from different branches.
    return suppress(points.values(), max(1, round(merge_s * rate))), hints
