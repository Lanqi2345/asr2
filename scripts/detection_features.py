"""Audio-only features shared by A-E. No labels enter feature extraction."""
from dataclasses import asdict, dataclass

import numpy as np
import soundfile as sf
from scipy.fft import dct


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    frame_samples: int = 512  # 32 ms; no padding at either boundary
    hop_samples: int = 160    # 10 ms acoustic frames
    scan_samples: int = 320   # examine candidate locations every 20 ms
    scales_s: tuple = (0.1, 0.5, 2.0)  # EACH side, not combined length
    noise_quantile: float = 0.2
    mfcc_count: int = 13
    mel_count: int = 40

    def to_dict(self):
        return asdict(self)


def mel_filterbank(config):
    hz_to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    mel_to_hz = lambda mel: 700 * (10 ** (mel / 2595) - 1)
    edges = mel_to_hz(np.linspace(0, hz_to_mel(config.sample_rate / 2), config.mel_count + 2))
    frequencies = np.fft.rfftfreq(config.frame_samples, 1 / config.sample_rate)
    filters = []
    for left, center, right in zip(edges[:-2], edges[1:-1], edges[2:]):
        filters.append(np.maximum(0, np.minimum((frequencies - left) / (center - left),
                                               (right - frequencies) / (right - center))))
    filters = np.asarray(filters)
    return filters / np.maximum(filters.sum(axis=1, keepdims=True), 1e-12)


def extract(path, config):
    y, rate = sf.read(path, dtype="float64", always_2d=True)
    if rate != config.sample_rate or y.shape[1] != 1 or not np.isfinite(y).all():
        raise ValueError(f"Expected finite 16k mono audio: {path}")
    y = y[:, 0]
    if len(y) < config.frame_samples + 2 * config.scan_samples:
        raise ValueError(f"Audio too short: {path}")
    starts = np.arange(0, len(y) - config.frame_samples + 1, config.hop_samples)
    frames = np.lib.stride_tricks.sliding_window_view(y, config.frame_samples)[::config.hop_samples]
    energy = 10 * np.log10(np.maximum(np.mean(frames ** 2, axis=1), 1e-12))
    power = np.abs(np.fft.rfft(frames * np.hanning(config.frame_samples), axis=1)) ** 2
    mfcc = dct(np.log(np.maximum(power @ mel_filterbank(config).T, 1e-12)),
               type=2, axis=1, norm="ortho")[:, :config.mfcc_count]
    frequency = np.linspace(0, 1, power.shape[1])
    distribution = (power + 1e-20) / (power.sum(axis=1, keepdims=True) + power.shape[1] * 1e-20)
    centroid = distribution @ frequency
    bandwidth = np.sqrt(np.sum(distribution * (frequency[None, :] - centroid[:, None]) ** 2, axis=1))
    rolloff = frequency[np.argmax(np.cumsum(distribution, axis=1) >= 0.85, axis=1)]
    flatness_db = 10 / np.log(10) * (np.mean(np.log(power + 1e-20), axis=1)
                                    - np.log(np.mean(power, axis=1) + 1e-20))
    spectral = np.column_stack((centroid, bandwidth, rolloff, flatness_db))
    # Noise floor is a LOW-ENERGY PROXY, not clean background-noise separation.
    features = np.column_stack((energy, mfcc, spectral))
    names, family, scale_indices = [], [], []
    for scale_index, width in enumerate(config.scales_s):
        prefix = f"{width:g}s/"
        names.extend([prefix + "noise_q20_delta"])
        family.append("noise")
        for name, columns in (("energy", 1), ("mfcc", config.mfcc_count), ("spectral", 4)):
            for statistic in ("mean", "std"):
                names.extend([f"{prefix}{name}_{statistic}_{j}_delta" for j in range(columns)])
                family.extend([name] * columns)
        scale_indices.extend([scale_index] * (1 + 2 * features.shape[1]))
    points, vectors = [], []
    # Use a common candidate grid. Near edges windows shrink; require >=2
    # complete frames per side. No frame crosses the candidate boundary.
    for sample in range(config.scan_samples, len(y), config.scan_samples):
        values = []
        for width in config.scales_s:
            radius = round(width * rate)
            left_start = np.searchsorted(starts, max(0, sample - radius))
            left_end = np.searchsorted(starts, sample - config.frame_samples, side="right")
            right_start = np.searchsorted(starts, sample)
            right_end = np.searchsorted(starts, min(len(y), sample + radius) - config.frame_samples, side="right")
            if left_end - left_start < 2 or right_end - right_start < 2:
                break
            left, right = features[left_start:left_end], features[right_start:right_end]
            values.append(abs(np.quantile(left[:, 0], config.noise_quantile)
                              - np.quantile(right[:, 0], config.noise_quantile)))
            for begin, end in ((0, 1), (1, 1 + config.mfcc_count), (1 + config.mfcc_count, features.shape[1])):
                for statistic in (np.mean, np.std):
                    values.extend(np.abs(statistic(left[:, begin:end], axis=0)
                                         - statistic(right[:, begin:end], axis=0)))
        else:
            points.append(sample / rate)
            vectors.append(values)
    x = np.asarray(vectors, dtype=np.float64)
    if not len(x) or x.shape[1] != len(names) or not np.isfinite(x).all():
        raise ValueError(f"Invalid extracted features: {path}")
    return {"times": np.asarray(points), "x": x, "names": names,
            "families": np.asarray(family), "scales": np.asarray(scale_indices),
            "duration_s": len(y) / rate, "num_samples": len(y)}


def fit_normalizer(features):
    x = np.concatenate(features)
    center = np.median(x, axis=0)
    spread = np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0)
    spread = np.where(spread > 1e-8, spread, 1.0)
    return {"center": center, "spread": spread}


def rule_scores(feature, normalizer, scheme):
    x = np.maximum(0, (feature["x"] - normalizer["center"]) / normalizer["spread"])
    if scheme == "A":
        return x[:, (feature["families"] == "noise") & (feature["scales"] == 1)].ravel()
    scale_scores = []
    for scale in ([1] if scheme == "B" else [0, 1, 2]):
        # Equal family weighting: 26 MFCC dimensions cannot outvote noise alone.
        family_scores = [x[:, (feature["families"] == family) & (feature["scales"] == scale)].mean(axis=1)
                         for family in ("noise", "energy", "mfcc", "spectral")]
        scale_scores.append(np.mean(family_scores, axis=0))
    return np.mean(scale_scores, axis=0)
