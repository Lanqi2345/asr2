"""Independent region detectors. No annotations, filenames or transcripts."""
from functools import lru_cache
from math import gcd
import os

import numpy as np
from scipy.signal import find_peaks, resample_poly

RATE = 16000
MODELS = {"H": "microsoft/wavlm-base-plus", "I": "pyannote/brouhaha"}
DEFAULTS = {"H": (.55, .5), "I": (.55, .8)}


@lru_cache(maxsize=2)
def backend(scheme):
    import torch
    if scheme == "H":
        from transformers import WavLMModel
        return WavLMModel.from_pretrained(MODELS[scheme]).eval()
    from pyannote.audio import Inference, Model
    from pyannote.audio.core.model import Introspection
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    from torch.torch_version import TorchVersion
    from huggingface_hub import get_token
    token = os.getenv("HF_TOKEN") or get_token()
    if not token:
        raise ValueError("请在 Hugging Face 接受 pyannote/brouhaha 条款并登录。")
    # Legacy Brouhaha stores these metadata types alongside its tensors.
    # Cover both pyannote's metadata read and Lightning's checkpoint load.
    with torch.serialization.safe_globals(
        [TorchVersion, Introspection, Specifications, Problem, Resolution]
    ):
        model = Model.from_pretrained(
            MODELS[scheme], use_auth_token=token, map_location=torch.device("cpu")
        )
    if model is None:
        raise ValueError("Brouhaha 加载失败，请确认模型访问权限。")
    return Inference(model.eval(), device=torch.device("cpu"))


def wavlm_frames(wave, model):
    import torch
    # 320 samples per frame, 400-sample receptive field. Overlap supplies
    # context on both sides of block boundaries. Normalize once per recording.
    wave = (wave - wave.mean()) / torch.sqrt(wave.var(unbiased=False) + 1e-7)
    blocks, times = [], []
    for start in range(0, len(wave), 20 * RATE):
        left = max(0, start - 3 * RATE)
        right = min(len(wave), start + 23 * RATE)
        states = model(wave[None, left:right], output_hidden_states=True).hidden_states
        centers = left + 200 + 320 * np.arange(states[0].shape[1])
        keep = (centers >= start) & (centers < start + 20 * RATE)
        # Combine early and intermediate representations with equal norm.
        features = torch.cat([torch.nn.functional.normalize(states[i][0], dim=-1)
                              for i in (2, 6)], dim=-1)
        times.append(centers[keep] / RATE)
        blocks.append(features.numpy()[keep] / np.sqrt(2.))
    return np.concatenate(times), np.concatenate(blocks)


def novelty(emb):
    # Checkerboard contrast of the local cosine self-similarity matrix,
    # computed from window means without materializing an NxN matrix.
    prefix = np.vstack([np.zeros(emb.shape[1]), np.cumsum(emb, axis=0, dtype=float)])
    scores = np.zeros(len(emb))
    counts = np.zeros(len(emb))
    for width in (10, 25, 50):
        for start in range(width, len(emb) - width + 1, 512):
            j = np.arange(start, min(start + 512, len(emb) - width + 1))
            delta = (2*prefix[j] - prefix[j-width] - prefix[j+width]) / width
            scores[j] += .5 * np.sum(delta**2, axis=1)
            counts[j] += 1
    return scores / np.maximum(counts, 1)


def environment(times, frames):
    # Require voiced evidence on both sides. Compare the cross-boundary
    # change with drift inside each side, in dB.
    valid = np.isfinite(frames).all(axis=1) & (frames[:, 0] >= .5)
    changes = np.zeros((len(times), 2))
    support = np.zeros(len(times))
    for sec in (.4, .8):
        w = max(3, round(sec / np.median(np.diff(times))))
        for i in range(2*w, len(times)-2*w+1):
            mask = valid[i-2*w:i+2*w].reshape(4, w)
            if mask.sum(axis=1).min() < max(3, w//5):
                continue
            windows = frames[i-2*w:i+2*w, 1:3].reshape(4, w, 2)
            a, b, c, d = (np.median(x[m], axis=0) for x, m in zip(windows, mask))
            across = np.minimum(abs(c-b), abs(d-a))
            drift = (abs(b-a) + abs(d-c)) / 2
            changes[i] += np.maximum(across - drift, 0)
            support[i] += 1
    changes /= np.maximum(support[:, None], 1)
    return changes, support > 0


def analyze(y, rate, scheme, merge_s):
    import torch
    if len(y) < rate * 2 or not np.isfinite(y).all() or np.std(y) < 1e-7:
        raise ValueError("请使用至少 2 秒且包含有效声音的录音。")
    div = gcd(rate, RATE)
    x = y if rate == RATE else resample_poly(y, RATE//div, rate//div)
    wave = torch.tensor(x, dtype=torch.float32)
    model = backend(scheme)
    with torch.inference_mode():
        if scheme == "H":
            times, emb = wavlm_frames(wave, model)
            times -= .01
            raw = novelty(emb)
            valid = np.arange(len(raw)) >= 10
            valid[len(raw)-9:] = False
            evidence = {"novelty": raw}
            floor, radius = .015, .25
        else:
            out = model({"waveform": wave[None], "sample_rate": RATE})
            frames = np.asarray(out.data)
            if frames.ndim != 2 or frames.shape[1] != 3 or len(frames) < 2:
                raise ValueError("Brouhaha 未返回 VAD、SNR、C50 三列数据。")
            times = np.array([out.sliding_window[i].middle for i in range(len(frames))])
            change, valid = environment(times, frames)
            raw = np.hypot(change[:, 0], change[:, 1])
            evidence = {"snr_change_db": change[:, 0], "c50_change_db": change[:, 1]}
            floor, radius = 1., .5
    if not valid.any() or not np.isfinite(raw).all():
        raise ValueError("有效声学上下文不足，无法判断。请换用包含更多连续语音的录音。")
    mid = np.median(raw[valid])
    spread = max(floor, 1.4826 * np.median(abs(raw[valid] - mid)))
    z = np.maximum((raw-mid)/spread, 0)
    score = np.where(valid, z/(z+3), 0.)
    peaks = find_peaks(score, height=1e-8, distance=max(1, int(np.ceil(merge_s/np.median(np.diff(times))))))[0]
    candidates = []
    for i in peaks:
        t = float(times[i])
        candidates.append(dict(time_s=t, sample=round(t*RATE), score=float(score[i]),
                               review_region_s=[max(0., t-radius), min(len(y)/rate, t+radius)],
                               **{k: float(v[i]) for k, v in evidence.items()}))
    return candidates, dict(time_s=times.tolist(), score=score.tolist(), valid=valid.tolist())
