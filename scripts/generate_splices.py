"""Generate the README's directional A/B M1-M5 dataset from approved cuts."""
import argparse
import csv
import io
import json
from pathlib import Path
import wave

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
# Each tuple identifies an original recording and one contiguous range. Keeping
# T1+S1 or T2+S2 together avoids inventing a splice at their original boundary.
RECIPES = {
    "M1": (("A", "P"), ("B", "T"), ("A", "S")),
    "M2": (("A", "P"), ("B", "T"), ("A", "TS")),
    "M3": (("A", "P"), ("A", "S")),
    "M4": (("A", "P"), ("B", "TS")),
    "M5": (("A", "PT"), ("B", "S")),
}


def load_source(row, alignment):
    record = json.loads((alignment / (Path(row["file_name"]).stem + ".json")).read_text(encoding="utf-8"))
    if record["file_name"] != row["file_name"] or record["review_status"] != "approved":
        raise ValueError(f"Unapproved or mismatched alignment: {row['file_name']}")
    with wave.open(str(ROOT / record["alignment_wav"]), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (RATE, 1, 2, "NONE"):
            raise ValueError("Expected 16k mono PCM16 WAV")
        frames = wav.getnframes()
        audio = wav.readframes(frames)
    cuts = record["approved_cut_samples"]
    if len(cuts) != 2 or any(type(n) is not int for n in cuts) or not (0 < cuts[0] < cuts[1] < frames):
        raise ValueError(f"Invalid approved cuts: {row['file_name']}")
    c1, c2 = cuts
    return {"audio": audio, "frames": frames, "path": record["alignment_wav"],
            "ranges": {"P": (0, c1), "T": (c1, c2), "S": (c2, frames),
                       "PT": (0, c2), "TS": (c1, frames)}}


def assemble(sources, recipe):
    chunks, provenance, cuts = [], [], []
    cursor = 0
    for version, part in recipe:
        source = sources[version]
        start, end = source["ranges"][part]
        if chunks:
            cuts.append(cursor)
        chunk = source["audio"][start * 2:end * 2]
        if len(chunk) != (end - start) * 2:
            raise ValueError("Truncated source PCM")
        chunks.append(chunk)
        provenance.append({"version": version, "part": part, "source_wav": source["path"],
                           "source_start_sample": start, "source_end_sample": end,
                           "output_start_sample": cursor, "output_end_sample": cursor + end - start})
        cursor += end - start
    return b"".join(chunks), cuts, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir", type=Path, default=ROOT / "results/alignment/fa_zh_v1")
    args = parser.parse_args()
    raw = (ROOT / "data/labels/ground_truth.csv").read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Unsupported CSV encoding")
    groups = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row["sample_type"] != "normal":
            continue
        key = (row["speaker_id"], row["topic_id"])
        version = row["environment"]
        pair = groups.setdefault(key, {})
        if version not in ("A", "B") or version in pair:
            raise ValueError(f"Duplicate/invalid A/B version: {key}")
        pair[version] = row
    if len(groups) != 10 or any(set(pair) != {"A", "B"} for pair in groups.values()):
        raise ValueError("Expected exactly 10 complete A/B pairs")
    dest = ROOT / "data/processed/spliced"
    manifest = ROOT / "data/labels/spliced.csv"
    if dest.exists() or manifest.exists():
        raise FileExistsError("Spliced output already exists; refusing overwrite")
    # Preflight every source before writing any output.
    loaded = {key: {version: load_source(row, args.alignment_dir) for version, row in pair.items()}
              for key, pair in groups.items()}
    dest.mkdir(parents=True)
    labels = []
    for (speaker, topic), sources in sorted(loaded.items()):
        for method, recipe in RECIPES.items():
            audio, cuts, provenance = assemble(sources, recipe)
            path = dest / f"{speaker}-{topic}-{method}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(RATE)
                wav.writeframes(audio)
            record = {"file_name": path.name, "speaker_id": speaker, "topic_id": topic,
                      "group_id": f"{speaker}-{topic}", "sample_type": "spliced",
                      "method": method, "is_spliced": 1, "sample_rate": RATE,
                      "duration_s": len(audio) / 2 / RATE, "splice_samples": cuts,
                      "splice_times": [n / RATE for n in cuts],
                      "file_path": path.relative_to(ROOT).as_posix(),
                      "alignment_dir": str(args.alignment_dir.resolve().relative_to(ROOT)),
                      "source_files": [groups[(speaker, topic)][v]["file_path"]
                                       for v in sorted({v for v, _ in recipe})],
                      "segments": provenance, "review_status": "pending"}
            path.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            labels.append(record)
    fields = [k for k in labels[0] if k != "segments"]
    with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in labels:
            writer.writerow({k: json.dumps(record[k], ensure_ascii=False) if isinstance(record[k], list)
                             else record[k] for k in fields})
    print(f"Generated {len(labels)} WAV files and metadata; {sum(len(r['splice_samples']) for r in labels)} splice points")
    print(f"Labels: {manifest}")
    print("Use group_id for grouped splits; keep source recordings and all derivatives in the same split.")


if __name__ == "__main__":
    main()
