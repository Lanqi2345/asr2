from dataclasses import dataclass
import os
from config import ROOT
import numpy as np
# 允许只读 Conda 安装；缓存仅写入项目目录，不修改环境里的库文件。
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT/'.cache'/'numba'))
import librosa
from scipy.fft import dct
from .noise_estimation import estimate_noise

@dataclass
class Features:
    times: np.ndarray
    values: np.ndarray
    names: list
    mel_db: np.ndarray
    noise_db: np.ndarray

def extract_features(audio):
    y, sr = audio.samples, audio.sr
    frame, hop, fft = int(.025*sr), int(.01*sr), 512
    # 只有极短输入补零；正常录音不补帧、不偏移中心时间。
    padded = np.pad(y, (0, max(0, frame-len(y))))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop]
    times = (np.arange(len(frames))*hop + frame/2) / sr
    times = np.minimum(times, audio.duration)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    magnitude = np.abs(np.fft.rfft(frames*np.hanning(frame), n=fft, axis=1)).T
    power = magnitude**2
    freq = np.fft.rfftfreq(fft, 1/sr)[:, None]
    total = magnitude.sum(axis=0)
    norm = magnitude / np.maximum(total, 1e-16)
    centroid = (norm*freq).sum(axis=0)
    bandwidth = np.sqrt((norm*(freq-centroid)**2).sum(axis=0))
    flatness = np.exp(np.mean(np.log(np.maximum(power, 1e-16)), axis=0))/np.maximum(power.mean(axis=0),1e-16)
    roll_idx = np.argmax(np.cumsum(norm, axis=0) >= .85, axis=0)
    rolloff = freq[:,0][roll_idx]
    silent = total < 1e-12
    flatness[silent] = 0
    mel = librosa.filters.mel(sr=sr, n_fft=fft, n_mels=40) @ power
    mel_db = 10*np.log10(np.maximum(mel, 1e-16))
    mfcc = dct(mel_db, type=2, axis=0, norm='ortho')[:13].T
    delta = np.gradient(mfcc, axis=0) if len(mfcc)>1 else np.zeros_like(mfcc)
    noise, bands = estimate_noise(rms, power, times)
    values = np.column_stack([mfcc, delta, 20*np.log10(np.maximum(rms,1e-8)), zcr,
                              centroid, bandwidth, flatness, rolloff, noise, bands])
    names = [f'mfcc_{i+1}' for i in range(13)]+[f'delta_{i+1}' for i in range(13)]+[
        'rms_db','zcr','centroid','bandwidth','flatness','rolloff','noise_db']+[
        f'noise_band_{i+1}' for i in range(8)]
    if not np.isfinite(values).all():
        raise ValueError('特征中出现非有限值')
    return Features(times, values, names, mel_db, noise)
