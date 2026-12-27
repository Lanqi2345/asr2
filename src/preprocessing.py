from dataclasses import dataclass
from io import BytesIO
from math import gcd
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

@dataclass
class Audio:
    samples: np.ndarray
    sr: int = 16000
    original_sr: int = 16000

    @property
    def duration(self):
        return len(self.samples) / self.sr

def load_audio(source, target_sr=16000):
    """不归一化、不降噪、不裁静音；SoundFile 的 MP3 支持取决于 libsndfile。"""
    original_sr=None
    name=str(source) if isinstance(source,(str,Path)) else getattr(source,'name','')
    if name.lower().endswith('.m4a'):
        from .audio_decode import decode_for_playback
        source,original_sr=decode_for_playback(source)
    try:
        if hasattr(source, 'seek'):
            source.seek(0)
        y, sr = sf.read(source, dtype='float32', always_2d=True)
    except Exception as exc:
        raise ValueError('音频无法读取。请使用有效 WAV/FLAC，MP3 解码失败时请先转为 WAV。') from exc
    if not len(y) or sr <= 0:
        raise ValueError('音频为空或采样率无效')
    if not np.isfinite(y).all():
        raise ValueError('音频含 NaN 或无穷值')
    y = y.mean(axis=1)
    if sr != target_sr:
        d = gcd(sr, target_sr)
        y = resample_poly(y, target_sr//d, sr//d).astype(np.float32)
    return Audio(y, target_sr, original_sr or sr)

def wav_bytes(audio, start=0., end=None):
    end = audio.duration if end is None else end
    y = audio.samples[max(0, int(start*audio.sr)):min(len(audio.samples), int(end*audio.sr))]
    buff = BytesIO()
    sf.write(buff, y, audio.sr, format='WAV', subtype='FLOAT')
    return buff.getvalue()
