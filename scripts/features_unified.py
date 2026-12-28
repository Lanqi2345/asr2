"""Blind features and portable linear candidate scorer. No manifest or labels."""
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from features_g4 import scan_g4
from features_hi import RATE, backend, environment, novelty, wavlm_frames


WAVE = ("highpass_ratio", "lpc_ratio", "jump_ratio", "multiscale_isolation",
        "burst", "gain_change_db", "energy_fraction")
FULL = WAVE + ("c50_change_db", "wavlm_novelty")
LOG_FIELDS = {"highpass_ratio", "lpc_ratio", "jump_ratio", "gain_change_db", "c50_change_db"}


def prepare(y, rate):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or rate < 8000 or len(y) < 2*rate or not np.isfinite(y).all():
        raise ValueError("需要至少 2 秒、采样率不低于 8 kHz 的有效单声道数据")
    if rate != RATE:
        divisor = gcd(rate, RATE)
        y = resample_poly(y, RATE // divisor, rate // divisor)
    if np.std(y) < 1e-7:
        raise ValueError("录音缺少有效声音，无法判断")
    return y


def context(y):
    import torch

    wave = torch.tensor(y, dtype=torch.float32)
    with torch.inference_mode():
        out = backend("I")({"waveform": wave[None], "sample_rate": RATE})
        frames = np.asarray(out.data)
        if frames.ndim != 2 or frames.shape[1] != 3 or len(frames) < 2:
            raise ValueError("Brouhaha 输出缺少 VAD、SNR 或 C50")
        times = np.array([out.sliding_window[i].middle for i in range(len(frames))])
        changes, valid = environment(times, frames)
        centers, emb = wavlm_frames(wave, backend("H"))
        centers -= .01  # novelty compares adjacent frame blocks at their boundary
        values = novelty(emb)
    if not np.isfinite(values).all():
        raise ValueError("WavLM 输出异常")
    return (times, changes[:, 1], valid), (centers, values)


def at_time(t, c50, wavlm):
    # Use only the frame at the proposed cut. Do not slide to a stronger peak.
    times, values, valid = c50
    j = int(np.searchsorted(times, t))
    db = None
    if 0 < j < len(times) and valid[j]:
        db = float(values[j])
    centers, values = wavlm
    k = int(np.searchsorted(centers, t))
    if k and (k == len(centers) or t - centers[k-1] <= centers[k] - t):
        k -= 1
    change = float(values[k]) if 10 <= k <= len(values)-10 else None
    return db, change


def extract(y, rate):
    y = prepare(y, rate)
    candidates, _ = scan_g4(y, RATE, .1)
    if not candidates:
        return []
    c50, wavlm = context(y)
    span = round(.004 * RATE)
    result = []
    for p in candidates:
        i, t = p["sample"], p["time_s"]
        # Evaluate G5's concentration at every G4 boundary, even when G5's
        # independent proposal search suppressed it or selected another peak.
        energy = np.diff(y[i-span:i+span], n=8)**2
        fraction = float(energy[span-8:span].sum() / (energy.sum() + 1e-12))
        db, change = at_time(t, c50, wavlm)
        row = {key: float(p[key]) for key in WAVE if key != "energy_fraction"}
        result.append(dict(time_s=float(t), **row, energy_fraction=fraction,
                           c50_change_db=db, wavlm_novelty=change))
    return result


def matrix(points, fields):
    x = np.array([[p[k] for k in fields] for p in points], dtype=float).reshape(-1, len(fields))
    for j, key in enumerate(fields):
        if key in LOG_FIELDS:
            x[:, j] = np.log1p(x[:, j])
    return x


def standardize(x, model):
    # Missing speech context gives no contribution. Scaling is training-only.
    z = (x - model["mean"]) / model["scale"]
    return np.clip(np.where(np.isnan(z), 0., z), -6., 6.)


def score(points, model):
    fields = model["fields"]
    z = standardize(matrix(points, fields), model)
    terms = z * model["weights"]
    return [dict(p, score=float(model["bias"] + row.sum()),
                 contributions=dict(zip(fields, row.tolist()))) for p, row in zip(points, terms)]


def detect(y, rate, model):
    points = score(extract(y, rate), model)
    alarms = [p for p in points if p["score"] >= model["threshold"]]
    return dict(threshold=model["threshold"], score_unit="linear_margin",
                alarm=bool(alarms), alarms=alarms, candidates=points,
                c50_available_count=sum(p["c50_change_db"] is not None for p in points))
