"""Shared audio input, dataset splits and JSON output."""
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class AudioLimit(ValueError):
    pass


def _read(path, max_seconds):
    if max_seconds is None:
        return sf.read(path, dtype="float64", always_2d=True)
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        limit = min(max_seconds * rate, 32_000_000 // source.channels)
        if source.frames > limit:
            raise AudioLimit(f"录音过长，请截取至 {max_seconds // 60} 分钟内，且总采样数不超过 3200 万。")
        samples = source.read(limit + 1, dtype="float64", always_2d=True)
        if len(samples) > limit:
            raise AudioLimit("录音超过解码限制，请截取较短片段。")
        return samples, rate


def read_audio(path, *, max_seconds=None):
    path = path.resolve(strict=True)
    try:
        audio, rate = _read(path, max_seconds)
    except RuntimeError:
        # Decode locally, avoiding a second lossy encode or a fixed sample rate.
        with tempfile.TemporaryDirectory() as tmp:
            decoded = Path(tmp) / "decoded.wav"
            bounds = ["-t", str(max_seconds + 1), "-fs", "130000000"] if max_seconds else []
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                            "-map", "0:a:0", *bounds, "-c:a", "pcm_f32le", str(decoded)],
                           check=True, timeout=90 if max_seconds else None)
            audio, rate = _read(decoded, max_seconds)
    if not len(audio):
        raise ValueError(f"Empty audio: {path}")
    # Keep one physical channel to avoid cancellation when channels differ.
    channel = int(np.argmax(np.einsum("ij,ij->j", audio, audio)))
    return audio[:, channel], rate, channel


def read_split(directory, stage):
    manifest = directory / f"{stage}.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate split records")
    for r in rows:
        if r["split"] != stage or Path(r["sample_id"]).name != r["sample_id"] or not r["pcm_sha256"]:
            raise ValueError("Invalid split record")
    return rows
