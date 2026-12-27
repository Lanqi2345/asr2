"""Prepare this project's audio and align its verified Chinese transcripts.

Run from any directory. Only generated files under data/processed and
results/alignment are written; original audio and labels are never changed.
"""
import argparse
import csv
import importlib.metadata
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("prefix", "target", "suffix")


def read_rows():
    raw = (ROOT / "data/labels/ground_truth.csv").read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV must use UTF-8 or GB18030")
    rows = list(csv.DictReader(io.StringIO(text)))
    seen = set()
    pairs = {}
    for row in rows:
        source = (ROOT / row["file_path"]).resolve()
        if not source.is_relative_to((ROOT / "data/raw").resolve()):
            raise ValueError(f"Audio path outside data/raw: {source}")
        if not source.is_file() or source.name != row["file_name"]:
            raise ValueError(f"Missing audio or filename mismatch: {source}")
        if source in seen:
            raise ValueError(f"Duplicate audio: {source}")
        seen.add(source)
        if row["sample_type"] == "normal":
            if any(not row[p].strip() for p in PARTS):
                raise ValueError(f"Empty transcript: {source.name}")
            pair = pairs.setdefault((row["speaker_id"], row["topic_id"]), [])
            pair.append(row["environment"])
            if source.stem.rsplit("-", 1)[-1] != row["environment"]:
                raise ValueError(f"A/B mismatch: {source.name}")
    if any(sorted(values) != ["A", "B"] for values in pairs.values()):
        raise ValueError("Each speaker/topic must have exactly one A and one B")
    actual = {p.resolve() for p in (ROOT / "data/raw").rglob("*")
              if p.suffix.lower() == ".m4a"}
    if actual != seen:
        raise ValueError(f"Unlabeled or unexpected audio: {actual.symmetric_difference(seen)}")
    print(f"CSV encoding={encoding}; files={len(rows)}; normal pairs={len(pairs)}")
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def wav_path(row):
    return ROOT / "data/processed/alignment_16k" / row["sample_type"] / (Path(row["file_name"]).stem + ".wav")


def prepare(rows):
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} is not on PATH")
    report = []
    for row in rows:
        source = ROOT / row["file_path"]
        dest = wav_path(row)
        # Refuse accidental overwrites. Use a new output directory or remove only
        # the explicitly reviewed generated files before preparing again.
        if dest.exists():
            raise FileExistsError(f"Generated WAV already exists: {dest}")
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                "-show_streams", "-show_format", "-of", "json", str(source)],
                               check=True, capture_output=True, text=True)
        metadata = json.loads(probe.stdout)
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(source),
                        "-map", "0:a:0", "-ar", "16000", "-ac", "1",
                        "-c:a", "pcm_s16le", str(dest)], check=True)
        with wave.open(str(dest), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
        if duration <= 0:
            raise ValueError(f"Empty audio: {source}")
        report.append({"file_name": source.name, "source_metadata": metadata,
                       "alignment_wav": str(dest.relative_to(ROOT)), "duration_s": duration})
        print(f"Prepared {source.name}: {duration:.3f}s")
        # Save progress even if a later file fails.
        write_json(ROOT / "results/alignment/preparation.json", report)


def normalize(text):
    # Strict character mapping: do not silently guess pronunciations of digits
    # or Latin words. Those require an explicit transcript normalization policy.
    text = re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)
    if not text or any(not ('\u4e00' <= c <= '\u9fff') for c in text):
        raise ValueError("Transcript must contain Chinese characters only after punctuation removal; normalize numbers/English explicitly")
    return text


def summarize(parts, timestamps, duration):
    chars = "".join(parts)
    if len(timestamps) != len(chars):
        raise ValueError(f"Character/timestamp count mismatch: {len(chars)} vs {len(timestamps)}")
    last_end = 0.0
    for interval in timestamps:
        if len(interval) != 2:
            raise ValueError("Invalid timestamp shape")
        start, end = map(float, interval)
        if not all(map(math.isfinite, (start, end))) or not (0 <= start < end <= duration * 1000):
            raise ValueError(f"Invalid timestamp range: {interval}")
        if start < last_end:
            raise ValueError(f"Overlapping/nonmonotonic timestamps: {interval}")
        last_end = end
    segments = {}
    offset = 0
    for name, text in zip(PARTS, parts):
        segments[name] = {"text": text, "start_s": timestamps[offset][0] / 1000,
                          "end_s": timestamps[offset + len(text) - 1][1] / 1000}
        offset += len(text)
    cuts = [(segments["prefix"]["end_s"] + segments["target"]["start_s"]) / 2,
            (segments["target"]["end_s"] + segments["suffix"]["start_s"]) / 2]
    return segments, [round(t * 16000) for t in cuts]


def align(rows, args):
    # Validate text and WAV inputs before loading/downloading a model.
    jobs = []
    for row in rows:
        if row["sample_type"] != "normal":
            continue
        parts = [normalize(row[p]) for p in PARTS]
        wav = wav_path(row)
        with wave.open(str(wav), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"Expected 16k mono PCM16 WAV: {wav}")
            duration = audio.getnframes() / 16000
        jobs.append((row, parts, wav, duration))
    if args.limit:
        jobs = jobs[:args.limit]
    from funasr import AutoModel
    model = AutoModel(model="fa-zh", model_revision=args.revision,
                      device=args.device, disable_update=True)
    out = ROOT / "results/alignment" / args.run_name
    if out.exists():
        raise FileExistsError(f"Run already exists; choose another --run-name: {out}")
    out.mkdir(parents=True)
    write_json(out / "run.json", {"model": "fa-zh", "revision": args.revision,
                                 "device": args.device, "python": sys.version,
                                 "packages": {p: importlib.metadata.version(p)
                                              for p in ("funasr", "torch", "torchaudio")}})
    failures = []
    for row, parts, wav, duration in jobs:
        stem = wav.stem
        try:
            transcript = out / f"{stem}.txt"
            transcript.write_text("".join(parts), encoding="utf-8")
            result = model.generate(input=(str(wav), str(transcript)),
                                    data_type=("sound", "text"))
            write_json(out / f"{stem}.raw.json", result)
            timestamps = result[0]["timestamp"]
            segments, cuts = summarize(parts, timestamps, duration)
            write_json(out / f"{stem}.json", {
                "file_name": row["file_name"], "source_path": row["file_path"],
                "alignment_wav": str(wav.relative_to(ROOT)), "duration_s": duration,
                "sample_rate": 16000, "segments": segments,
                "characters": [{"text": c, "start_ms": t[0], "end_ms": t[1]}
                               for c, t in zip("".join(parts), timestamps)],
                "candidate_cut_samples": cuts,
                "candidate_cut_seconds": [n / 16000 for n in cuts],
                "cut_policy": "midpoint of inter-segment gap; manual review required",
                "review_status": "pending", "approved_cut_samples": None})
            print(f"Aligned {stem}; candidate cuts={[n / 16000 for n in cuts]}")
        except Exception as error:
            failures.append({"file_name": row["file_name"], "error": str(error)})
            print(f"FAILED {stem}: {error}", file=sys.stderr)
        write_json(out / "failures.json", failures)
    print(f"Finished: {len(jobs) - len(failures)} succeeded, {len(failures)} failed; {out}")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "prepare", "align"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--revision", default="v2.0.4")
    parser.add_argument("--run-name", default="fa_zh_v1")
    parser.add_argument("--limit", type=int, default=0, help="0 means all normal recordings")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        parser.error("run-name must contain only letters, digits, underscores or hyphens")
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    rows = read_rows()
    if args.command == "prepare":
        prepare(rows)
    elif args.command == "align":
        return align(rows, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
