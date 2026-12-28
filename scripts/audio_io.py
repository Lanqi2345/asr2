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


def read_audio(path):
    path = path.resolve(strict=True)
    try:
        audio, rate = sf.read(path, dtype="float64", always_2d=True)
    except RuntimeError:
        # Decode locally, avoiding a second lossy encode or a fixed sample rate.
        with tempfile.TemporaryDirectory() as tmp:
            decoded = Path(tmp) / "decoded.wav"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                            "-map", "0:a:0", "-c:a", "pcm_f32le", str(decoded)], check=True)
            audio, rate = sf.read(decoded, dtype="float64", always_2d=True)
    if not len(audio):
        raise ValueError(f"Empty audio: {path}")
    # Keep one physical channel to avoid cancellation when channels differ.
    channel = int(np.argmax(np.mean(audio ** 2, axis=0)))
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
