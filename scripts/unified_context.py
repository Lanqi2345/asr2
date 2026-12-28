"""Frozen speech and environment encoders for Unified V2."""
from functools import lru_cache
import os

import numpy as np

RATE = 16000


@lru_cache(maxsize=2)
def backend(scheme):
    import torch
    if scheme == "microsoft/wavlm-base-plus":
        from transformers import WavLMModel
        return WavLMModel.from_pretrained(scheme).eval()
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
            scheme, use_auth_token=token, map_location=torch.device("cpu")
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
