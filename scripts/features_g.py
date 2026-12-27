"""Training-free, two-stage splice candidate search on native-rate mono PCM."""
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import find_peaks, lfilter


def excess(x, floor):
    """Robust positive deviations relative to this analysis block."""
    median = np.median(x)
    scale = max(1.4826 * np.median(abs(x - median)), floor)
    return np.clip((x - median) / scale, 0, 12)


def frame_features(y, rate, hop):
    length = 4 * hop
    frames = np.lib.stride_tricks.sliding_window_view(y, length)[::hop]
    # Overlapping 20 ms frames. Bound FFT memory even at high sample rates.
    freq = np.fft.rfftfreq(length, 1 / rate)
    edges = np.geomspace(100, rate / 2, 13)
    bins = np.searchsorted(freq, edges)
    bins[0], bins[-1] = 0, len(freq)
    window = np.hanning(length)
    chunks = []
    for i in range(0, len(frames), 256):
        start = max(0, i - 2)
        x = frames[start:i + 256]
        spec = np.fft.rfft(x * window, axis=1) / length
        power = abs(spec) ** 2
        bands = np.add.reduceat(power, bins[:-1], axis=1)
        # Phase acceleration weighted by common energy in three frames.
        unit = spec / np.maximum(abs(spec), 1e-12)
        weights = np.minimum(np.minimum(power[:-2], power[1:-1]), power[2:])
        rotation = unit[2:] * unit[:-2] * np.conj(unit[1:-1]) ** 2
        phase = np.zeros(len(x))
        phase[2:] = (weights * (1 - rotation.real)).sum(1) / (weights.sum(1) + 1e-12)
        ac = np.column_stack([
            np.sum(x[:, lag:] * x[:, :-lag], axis=1) /
            (np.sum(x * x, axis=1) + 1e-10)
            for lag in (1, 2, round(rate * .001), round(rate * .003))
        ])
        result = np.column_stack((10 * np.log10(bands + 1e-12), ac, phase))
        chunks.append(result[i - start:])
    return np.concatenate(chunks)


def coarse(y, rate):
    hop = round(rate * .005)
    n = len(y) // hop
    blocks = y[:n * hop].reshape(n, hop)
    diff = np.diff(y[:n * hop], prepend=y[0]).reshape(n, hop)
    rms = np.sqrt(np.mean(diff ** 2, axis=1) + 1e-10)
    # Compare a sample jump with other changes within the same 5 ms.
    jump = excess(np.max(abs(diff), axis=1) / rms, .45)
    features = frame_features(y, rate, hop)
    spectrum, ac, phase = features[:, :12], features[:, 12:16], features[:, 16]
    shape = spectrum - spectrum.mean(1, keepdims=True)
    phase_z = np.zeros(n)
    phase_z[2:2 + len(phase)] = excess(phase, .06)
    # 5 ms cell scores are indexed by their left boundary.
    energy = 10 * np.log10(np.mean(blocks * blocks, axis=1) + 1e-10)
    short = np.zeros(n)
    short[1:] = excess(abs(np.diff(energy)), 1.5)
    evidence = dict(jump=jump, phase=phase_z, energy=short)
    total, divisor = np.zeros(n), np.zeros(n)
    for ms in (40, 100, 500, 2000):
        radius = round(ms * rate / (1000 * hop))
        grid = np.arange(radius, n - radius + 1)
        if len(grid) < 20:
            continue
        # All frames on each side are complete and do not straddle the join.
        count = radius - 3
        def change(values):
            cs = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
            left = (cs[grid - radius + count] - cs[grid - radius]) / count
            right = (cs[grid + count] - cs[grid]) / count
            return abs(right - left).mean(1)

        spec = excess(change(shape), .65)
        corr = excess(change(ac), .025)
        score = .6 * spec + .4 * corr
        if ms >= 100:
            # Per-band low quantiles approximate the noise floor, even during
            # speech. They do not require a pause or a known transcript.
            floor = np.empty((len(grid), 12))
            for b in range(12):
                windows = np.lib.stride_tricks.sliding_window_view(spectrum[:, b], count)
                q = np.quantile(windows, .2, axis=1)
                floor[:, b] = abs(q[grid] - q[grid - radius])
            noise = excess(floor.mean(1), 1.)
            score = .65 * score + .35 * noise
            evidence[f"noise_{ms}ms"] = np.zeros(n)
            evidence[f"noise_{ms}ms"][grid] = noise
        evidence[f"context_{ms}ms"] = np.zeros(n)
        evidence[f"context_{ms}ms"][grid] = score
        weight = 1 if ms <= 100 else .6
        total[grid] += weight * score
        divisor[grid] += weight
    context = total / np.maximum(divisor, 1)
    instantaneous = .55 * jump + .25 * phase_z + .2 * short
    # Either a transient or a persistent acoustic change can propose a region.
    score = np.maximum(.8 * instantaneous + .2 * context,
                       .8 * context + .2 * instantaneous)
    return hop, score, evidence


def lpc_error(history, future, order):
    """Fit only on one side and predict forward, including the first test sample."""
    r = np.array([np.dot(history[k:], history[:len(history) - k]) for k in range(order + 1)])
    r[0] += max(1e-9, .001 * r[0])
    coeff = solve_toeplitz(r[:-1], r[1:])
    residual = lfilter(np.r_[1., -coeff], [1.], np.r_[history, future])
    baseline = residual[order:len(history)]
    scale = max(np.sqrt(np.mean(baseline ** 2)), 2 / 32768)
    return abs(residual[len(history):]) / scale


def fine_cell(y, k, hop, rate):
    start, stop = k * hop, (k + 1) * hop
    width = 6 * hop
    order = min(32, max(8, round(rate * .00075)))
    # Candidate i is the boundary y[i-1] | y[i]. Reverse prediction evaluates
    # the last sample before the boundary, forward prediction the first after.
    left = y[start - width:start]
    right = y[stop:stop + width]
    forward = lpc_error(left, y[start:stop], order)
    backward = lpc_error(right[::-1], y[start - 1:stop][::-1], order)[::-1][:-1]
    residual = np.sqrt(np.minimum(forward, 40) * np.minimum(backward, 40))
    delta = np.diff(y[start - 2:stop + 1])
    baseline = np.r_[np.diff(left), np.diff(right)]
    scale = max(np.sqrt(np.mean(baseline ** 2)), 2 / 32768)
    jump = abs(delta[1:-1]) / scale
    curvature = np.minimum(abs(np.diff(delta)[:-1]), abs(np.diff(delta)[1:])) / scale
    # Soft compression limits the influence of a single impulse.
    strength = (.55 * np.log1p(residual) + .25 * np.log1p(jump)
                + .20 * np.log1p(curvature))
    i = int(strength.argmax())
    return start + i, float(strength[i]), float(residual[i]), float(jump[i])


def analyze_block(y, rate):
    hop, coarse_score, evidence = coarse(y, rate)
    margin = 7
    # Keep multiple coarse regions, including lower-scoring peaks. The final
    # threshold is applied only after independent fine localization.
    peaks = find_peaks(coarse_score, height=.6, distance=12)[0]
    cells = {}
    proposals = {}
    for peak in peaks:
        for k in range(max(margin, peak - 12), min(len(coarse_score) - margin, peak + 13)):
            if k not in cells:
                cells[k] = fine_cell(y, k, hop, rate)
            sample, strength, residual, jump = cells[k]
            proximity = np.exp(-abs(k - peak) / 8)
            local = min(strength, 4.)
            support = float(.6 * coarse_score[k] + .4 * coarse_score[peak] * proximity)
            value = float(.6 * support + .4 * local)
            if sample not in proposals or value > proposals[sample]["score"]:
                proposals[sample] = dict(sample=sample, score=value, lpc_ratio=residual,
                                         jump_ratio=jump, coarse_sample=int(peak * hop),
                                         cues={key: float(v[k]) for key, v in evidence.items()})
    return list(proposals.values())


def detect_g(y, rate, merge_s):
    if not 8000 <= rate <= 192000 or len(y) < rate // 2 or not np.isfinite(y).all():
        raise ValueError("Expected finite audio, 8–192 kHz, at least 0.5 seconds")
    points = []
    # Overlap supplies context at internal boundaries. Each core owns each
    # sample once. Statistics adapt to the local block on long recordings.
    for start in range(0, len(y), 30 * rate):
        end = min(len(y), start + 30 * rate)
        offset = max(0, start - 3 * rate)
        block = y[offset:end + 3 * rate]
        for point in analyze_block(block, rate):
            point["sample"] += offset
            if start <= point["sample"] < end:
                point["coarse_sample"] += offset
                point["time_s"] = point["sample"] / rate
                points.append(point)
    # Greedy peak suppression with neighboring time buckets for long files.
    buckets = {}
    for p in sorted(points, key=lambda p: (-p["score"], p["sample"])):
        b = int(p["time_s"] / merge_s)
        if all(abs(p["time_s"] - buckets[j]["time_s"]) >= merge_s
               for j in (b - 1, b, b + 1) if j in buckets):
            buckets[b] = p
    return sorted(buckets.values(), key=lambda p: p["sample"])
