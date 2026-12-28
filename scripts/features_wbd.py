"""Inference adapter for caizexin/speechbrain_PartialFake (ADD_2023).

Reference: https://github.com/caizexin/speechbrain_PartialFake/tree/main/ADD_2023
Uses native torch layers in place of the authors' SpeechBrain fork.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        for i in (1, 2):
            setattr(self, f"conv{i}", nn.Conv1d(512, 512, 1, bias=False))
            setattr(self, f"batch_norm{i}", nn.BatchNorm1d(512))

    def forward(self, x):
        z = F.relu(self.batch_norm1(self.conv1(x)))
        return x + self.batch_norm2(self.conv2(z))


class Front(nn.Module):
    def __init__(self):
        super().__init__()
        self.melnet = nn.Module()
        self.melnet.conv_in = nn.Conv1d(768, 512, 5, padding=2, bias=False)
        self.melnet.batch_norm = nn.BatchNorm1d(512)
        self.melnet.layers = nn.Sequential(*(Residual() for _ in range(12)))
        self.melnet.conv_out = nn.Conv1d(512, 128, 1)
        self.linear = nn.Linear(128, 128)
        self.norm = nn.Module()
        self.norm.norm = nn.BatchNorm1d(128)

    def forward(self, x):
        m = self.melnet
        z = F.relu(m.batch_norm(m.conv_in(x.transpose(1, 2))))
        z = self.linear(m.conv_out(m.layers(z)).transpose(1, 2))
        return self.norm.norm(z.transpose(1, 2)).transpose(1, 2)


class Back(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(128, 4, 1024, batch_first=True,
                                           layer_norm_eps=1e-6, dropout=0.5)
        self.encoder = nn.TransformerEncoder(layer, 2, nn.LayerNorm(128, eps=1e-6))
        self.classifier = nn.Linear(128, 1)  # present but unused in EEND
        self.lstm = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
        self.back = nn.Sequential(nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x):
        return self.back(self.lstm(self.encoder(x))[0]).squeeze(-1)


def checkpoint_dirs(root):
    paths = sorted(p.parent for p in root.rglob("front.ckpt")
                   if all((p.parent / f"{k}.ckpt").is_file() for k in ("back", "wav2vec")))
    if not paths:
        found = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()][:12]
        raise ValueError(f"请解压作者权重到 {root}，同一目录应含 front.ckpt、back.ckpt、"
                         f"wav2vec.ckpt。当前文件 {found}")
    if len(paths) == 1:
        return paths
    ranked = []
    for path in paths:
        meta = path / "CKPT.yaml"
        if meta.is_file():
            # The unrelated f1score uses Python-specific NumPy YAML tags.
            # Read only the top-level numeric EER without constructing objects.
            value = next((line[4:].split("#", 1)[0].strip()
                          for line in meta.read_text(encoding="utf-8-sig").splitlines()
                          if line.startswith("EER:")), None)
            if value is not None and math.isfinite(float(value)):
                ranked.append((float(value), path))
    if not ranked or len({p.parent for p in paths}) > 1:
        raise ValueError("发现多组模型或缺少 EER，请用 --weights 指定单个检查点目录。")
    return [p for _, p in sorted(ranked)[:5]]


def rename(part, key):
    key = key.removeprefix("module.")
    if part == "wav2vec":
        return key.removeprefix("model.")
    if part == "back":
        for old, new in ((".self_att.att.", ".self_attn."), (".pos_ffn.ffn.0.", ".linear1."),
                         (".pos_ffn.ffn.3.", ".linear2."), (".norm1.norm.", ".norm1."),
                         (".norm2.norm.", ".norm2."), ("encoder.norm.norm.", "encoder.norm.")):
            key = key.replace(old, new)
    return key


def load_model(root: Path, device):
    paths = checkpoint_dirs(root)
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    # The full fine-tuned encoder comes from wav2vec.ckpt. No HF download.
    config = Wav2Vec2Config(apply_spec_augment=False)
    model = nn.ModuleDict(dict(front=Front(), back=Back(), wav2vec=Wav2Vec2Model(config)))
    digest = hashlib.sha256(Path(__file__).read_bytes())
    print(f"加载 {len(paths)} 组 WBD 检查点", flush=True)
    for part, module in model.items():
        avg = {}
        for n, folder in enumerate(paths, 1):
            file = folder / f"{part}.ckpt"
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            state = torch.load(file, map_location="cpu", weights_only=True)
            state = {rename(part, k): v for k, v in state.items()}
            if n == 1:
                avg = state
            else:
                if state.keys() != avg.keys():
                    raise ValueError(f"检查点结构不一致 {file}")
                for k, value in state.items():
                    if value.is_floating_point():
                        avg[k].lerp_(value, 1 / n)
            del state
        module.load_state_dict(avg, strict=True)
        del avg
    return model.eval().to(device), digest.hexdigest()


@torch.inference_mode()
def analyze(model, audio, rate):
    if rate != 16000:
        gcd = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // gcd, rate // gcd)
    if len(audio) < 1280 or not np.isfinite(audio).all():
        raise ValueError("需要至少 80 ms 有效音频")
    frames = len(audio) // 320
    x = torch.as_tensor(audio, dtype=torch.float32)
    # 1.28 s plus one extra frame for Wav2Vec2 convolution, 0.64 s hop.
    width, step = 20800, 10240
    x = F.pad(x, (0, max(0, width - len(x))))
    offsets = list(range(0, len(x) - width + 1, step))
    if offsets[-1] + width < len(x):
        offsets.append(len(x) - width)
    total = np.zeros(frames + 66)
    count = np.zeros_like(total)
    device = next(model.parameters()).device
    # Match the original normalization over all windows of a short utterance.
    batch = math.ceil(len(offsets) / 2) if 50 < len(offsets) <= 100 else 50
    for i in range(0, len(offsets), batch):
        starts = offsets[i:i+batch]
        wav = torch.stack([x[s:s+width] for s in starts]).to(device)
        feats = model.wav2vec(F.layer_norm(wav, wav.shape)).last_hidden_state
        logits = model.back(model.front(F.layer_norm(feats, feats.shape)))
        # The authors invert training targets: low sigmoid means a boundary.
        scores = torch.sigmoid(-logits).cpu().numpy()
        if scores.shape != (len(starts), 64) or not np.isfinite(scores).all():
            raise ValueError("WBD 输出维度或数值异常")
        for s, values in zip(starts, scores):
            t = round(s / 320)
            total[t:t+65] += np.append(values, values[-1])
            count[t:t+65] += 1
    if not count[:frames].all():
        raise ValueError("存在未覆盖的音频帧")
    curve = total[:frames] / count[:frames]
    return float(np.partition(curve, -4)[-4:].mean()), curve
