"""Offline Unified feature study. No writes to the deployed model or dataset."""
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
from audio_io import ROOT, read_audio, read_split, write_json
from features_unified import extract, FULL
from unified_context import backend, environment
from run_unified import SPLITS, signature

OUT = ROOT / "results/feature_study_v1"
EXTRA = ("snr_change", "noise_floor", "noise_shape", "spectrum", "flatness",
         "zcr", "phase", "dc_shift")


def load_rows():
    rows = [r for split in ("train", "validation", "test") for r in read_split(SPLITS, split)]
    owners = {}
    for r in rows:
        for k in ("source_group_id", "pcm_sha256"):
            owner = (r["split"], r["speaker_id"])
            if owners.setdefault((k, r[k]), owner) != owner:
                raise ValueError("Overlapping groups: " + r["sample_id"])
        r["truth"] = json.loads(r["splice_times"])
        r["duration"] = float(r["duration_s"])
    return rows


def extend(y, points):
    import torch
    with torch.inference_mode():
        out = backend("pyannote/brouhaha")(
            {"waveform": torch.tensor(y[None], dtype=torch.float32), "sample_rate": 16000})
    times = np.array([out.sliding_window[i].middle for i in range(len(out.data))])
    changes, valid = environment(times, np.asarray(out.data))
    # 20 ms Hann frames, 10 ms hop. Only compare frames wholly on one side.
    frames = np.lib.stride_tricks.sliding_window_view(y, 320)[::160]
    power = abs(np.fft.rfft(frames*np.hanning(320)))[:, 1:]**2 + 1e-12
    bands = power.reshape(len(power), 16, 10).mean(axis=2)
    flat = np.exp(np.log(power).mean(axis=1))/power.mean(axis=1)
    crossings = np.mean(np.diff(np.signbit(frames)), axis=1)
    def shape(a):
        db = 10*np.log10(a)
        return db-db.mean()
    for p in points:
        i = round(p["time_s"]*16000)
        j = np.searchsorted(times, p["time_s"])
        snr = float(np.log1p(changes[j,0])) if 0 < j < len(valid) and valid[j] else None
        left = (i-320)//160+1
        right = (i+159)//160
        noise = floor = spectrum = flatness = zcr = None
        if left >= 20 and len(bands)-right >= 20:
            # Approximate persistent background with the bottom decile per band.
            a,b = [np.quantile(block,.1,axis=0) for block in
                   (bands[max(0,left-60):left],bands[right:right+60])]
            noise = np.mean(abs(shape(a)-shape(b)))
            floor = abs(10*np.log10(a.sum()/b.sum()))
        if left >= 4 and len(bands)-right >= 4:
            def contrast(values):
                return values[left-4:left].mean(axis=0), values[right:right+4].mean(axis=0)
            a,b = contrast(bands)
            spectrum = np.mean(abs(shape(a)-shape(b)))
            flatness = abs(np.subtract(*contrast(flat)))
            zcr = abs(np.subtract(*contrast(crossings)))
        # Extrapolate STFT phase across the join from the previous 10 ms hop.
        phase = dc = None
        if i>=480 and len(y)-i>=320:
            f,g,h = [np.fft.rfft(y[k:k+320]*np.hanning(320))[1:] for k in (i-480,i-320,i)]
            weights = np.minimum(abs(g),abs(h))
            error = np.angle(h)-np.angle(g)-2*(np.angle(g)-np.angle(f))
            phase = np.sum(weights*(1-np.cos(error)))/(weights.sum()+1e-10)
            dc = abs(y[i-320:i].mean()-y[i:i+320].mean())/(np.std(y[i-320:i+320])+1e-6)
        values = [snr,floor,noise,spectrum,flatness,zcr,phase,dc]
        p.update({k:None if v is None else float(v) for k,v in zip(EXTRA,values)})


def cache_key():
    # Only feature definitions affect the cached values, not batch order or CLI options.
    source = Path(__file__).read_text(encoding="utf8").split("def cache_key(")[0]
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest == "819deb6c75d73fc83a3170d0267fae275400804946cb7651dfa7195f5c1ea304":
        digest = "8b788448f28c089abdf765d1da2e62bbe8100b55a39eb6332ab8d93fc181d725"
    return signature()+digest


def valid_cache(item, pcm):
    return item.get("pcm")==pcm and item.get("code")==cache_key()


def prepare(start,stop):
    import torch
    torch.set_num_threads(2)
    cache = OUT / "features"
    cache.mkdir(parents=True,exist_ok=True)
    code = cache_key()
    for n,r in enumerate(load_rows(),1):
        if n<start or n>stop:
            continue
        path = cache / (r["sample_id"]+".json")
        y,rate,_ = read_audio(ROOT/r["file_path"])
        pcm = hashlib.sha256(np.rint(y*32768).astype("<i2").tobytes()).hexdigest()
        if rate != 16000 or pcm != r["pcm_sha256"]:
            raise ValueError(r["sample_id"])
        item = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        if valid_cache(item,pcm):
            continue
        points = extract(y,rate)
        extend(y,points)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        write_json(tmp,dict(code=code,pcm=pcm,points=points))
        tmp.replace(path)
        print(n,r["sample_id"],len(points),flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start",type=int,default=1)
    parser.add_argument("--stop",type=int,default=10**9)
    args=parser.parse_args()
    prepare(args.start,args.stop)
