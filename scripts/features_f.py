"""Scheme F: audio-only discontinuity features on a 5 ms grid."""
import hashlib
import wave

import numpy as np
from scipy.ndimage import median_filter
from numpy.lib.stride_tricks import sliding_window_view

RATE = 16000
STEP = 80
FRAME = 320
SCALES = (100, 500, 2000)  # milliseconds on each side


def read_pcm(path, expected_hash=None):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (RATE, 1, 2, "NONE"):
            raise ValueError(f"Expected 16 kHz mono PCM16 WAV: {path}")
        n = wav.getnframes()
        raw = wav.readframes(n)
    if len(raw) != 2 * n or n < RATE // 2:
        raise ValueError(f"Truncated WAV or duration under 0.5 s: {path}")
    if expected_hash and hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"PCM differs from checked dataset: {path}")
    return np.frombuffer(raw, dtype="<i2").astype(float) / 32768


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-10))


def local_excess(values):
    # Compare with about one second of surrounding changes. Cap extremes.
    baseline = median_filter(values, size=201, mode="nearest")
    spread = median_filter(abs(values - baseline), size=201, mode="nearest")
    return np.clip((values - baseline) / (1.4826 * spread + 0.1), 0, 20)


def jump_features(y, centers):
    # Score each possible boundary between y[i-1] and y[i]. Compare against
    # first differences on BOTH sides, excluding the jump itself.
    delta = np.diff(y, prepend=y[0])
    sums = np.r_[0., np.cumsum(delta ** 2)]
    indices = np.arange(centers[0] - STEP // 2, centers[-1] + STEP // 2)
    left = sums[indices] - sums[indices - STEP]
    right = sums[indices + STEP + 1] - sums[indices + 1]
    scale = np.sqrt(np.maximum(left + right, 0) / (2 * STEP) + (2 / 32768) ** 2)
    jumps = (abs(delta[indices]) / scale).reshape(-1, STEP)
    peak = jumps.argmax(axis=1)
    return jumps.max(axis=1), indices.reshape(-1, STEP)[np.arange(len(centers)), peak]


def context(bands, energy, start, count):
    # Averages over complete frames. Estimate the background spectrum with
    # the lowest-energy fifth of frames, keeping all bands from the same frames.
    windows = sliding_window_view(energy, count)[start]
    k = max(1, count // 5)
    low = np.argpartition(windows, k - 1, axis=1)[:, :k] + start[:, None]
    cumulative = np.vstack((np.zeros(bands.shape[1]), np.cumsum(bands, axis=0)))
    mean = (cumulative[start + count] - cumulative[start]) / count
    return mean, bands[low].mean(axis=1), energy[low].mean(axis=1)


def extract_f(y):
    # All times have at least 100 ms on both sides. Longer windows have an
    # explicit validity flag and zero contribution when incomplete.
    centers = np.arange(RATE // 10, len(y) - RATE // 10 + 1, STEP)
    grid = centers // STEP
    jump, jump_index = jump_features(y, centers)
    blocks = sliding_window_view(y, STEP)[::STEP]
    energy5 = db(np.mean(blocks ** 2, axis=1))
    frames = sliding_window_view(y, FRAME)[::STEP]
    energy = db(np.mean(frames ** 2, axis=1))
    power = abs(np.fft.rfft(frames * np.hanning(FRAME), axis=1)) ** 2 / FRAME ** 2
    edges = (0, 5, 10, 20, 40, 60, 80, 120, 161)
    bands = db(np.column_stack([power[:, a:b].sum(axis=1) for a, b in zip(edges, edges[1:])]))
    before, after = grid - FRAME // STEP, grid
    pause = np.clip((np.percentile(energy, 80) - np.maximum(energy[before], energy[after])) / 25, 0, 1)
    flux = abs(bands[before] - bands[after]).mean(axis=1)
    cols = {
        "jump_ratio": jump, "jump_local": local_excess(jump),
        "pause_strength": pause, "quiet_jump": pause * jump,
        "energy_5ms_db": abs(energy5[grid] - energy5[grid - 1]),
        "energy_20ms_db": abs(energy[after] - energy[before]),
        "flux_20ms_db": flux, "flux_local": local_excess(flux),
    }
    evidence = []
    for ms in SCALES:
        radius = ms // 5
        count = radius - FRAME // STEP + 1
        valid = (grid >= radius) & (centers + radius * STEP <= len(y))
        idx = grid[valid]
        cols[f"valid_{ms}ms"] = valid.astype(float)
        left, low_l, floor_l = context(bands, energy, idx - radius, count) if len(idx) else (None,) * 3
        right, low_r, floor_r = context(bands, energy, idx, count) if len(idx) else (None,) * 3
        values = {}
        if len(idx):
            bg = low_l - low_r
            values = {
                "floor_db": abs(floor_l - floor_r),
                "background_shape_db": abs(bg - bg.mean(axis=1, keepdims=True)).mean(axis=1),
                "spectrum_db": abs(left - right).mean(axis=1),
            }
            for j in range(bg.shape[1]):
                values[f"band{j}_db"] = abs(bg[:, j])
        for name in ["floor_db", "background_shape_db", "spectrum_db"] + [f"band{j}_db" for j in range(8)]:
            column = np.zeros(len(grid))
            if len(idx):
                column[valid] = values[name]
            cols[f"{name}_{ms}ms"] = column
            if name == "background_shape_db":
                excess = np.zeros(len(grid))
                if len(idx):
                    excess[valid] = local_excess(column[valid])
                cols[f"background_local_{ms}ms"] = excess
                evidence.append(excess)
    active = np.sum([cols[f"valid_{ms}ms"] for ms in SCALES], axis=0)
    cols["background_local_mean"] = np.sum(evidence, axis=0) / active
    cols["quiet_background"] = cols["background_local_mean"] * pause
    x = np.column_stack(list(cols.values()))
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    return dict(times=centers / RATE, duration_s=len(y) / RATE, x=x, names=list(cols),
                jump_index=jump_index, signals=cols)
