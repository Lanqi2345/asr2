"""Check the 90-recording dataset and publish a manifest only if checks pass.

Standard library only. Does not generate audio, approve reviews, or split data.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
RECIPES = {
    "M1": (("A", "P"), ("B", "T"), ("A", "S")),
    "M2": (("A", "P"), ("B", "T"), ("A", "TS")),
    "M3": (("A", "P"), ("A", "S")),
    "M4": (("A", "P"), ("B", "TS")),
    "M5": (("A", "PT"), ("B", "S")),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Unsupported CSV encoding: {path}")
    return list(csv.DictReader(io.StringIO(text)))


def local_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT), f"Path outside project: {value}")
    return path


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_audio(path):
    with wave.open(str(path), "rb") as wav:
        require((wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype())
                == (16000, 1, 2, "NONE"), f"Expected 16k mono PCM16: {path}")
        count = wav.getnframes()
        pcm = wav.readframes(count)
    require(count > 0 and len(pcm) == count * 2, f"Empty/truncated WAV: {path}")
    return pcm, count


def validate_cuts(cuts, frames, count):
    require(isinstance(cuts, list) and len(cuts) == count, "Wrong number of splice points")
    require(all(type(n) is int and 0 < n < frames for n in cuts), "Invalid splice sample")
    require(cuts == sorted(set(cuts)), "Splice points must be unique and increasing")


def same_times(times, cuts):
    require(isinstance(times, list) and len(times) == len(cuts), "Wrong time count")
    require(all(isinstance(t, (float, int)) and math.isfinite(t)
                and abs(t - n / 16000) < 1e-8 for t, n in zip(times, cuts)),
            "Seconds do not match sample indices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/dataset_check_v1"),
                        help="New project-relative directory; existing directory is refused")
    args = parser.parse_args()
    output = local_path(args.output_dir)
    if output.exists():
        parser.error("Output directory exists; choose another --output-dir")
    errors, warnings, manifest = [], [], []

    def attempt(label, fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, IndexError, wave.Error) as error:
            errors.append({"item": label, "error": str(error)})
            return None

    originals = attempt("ground_truth.csv", lambda: csv_rows(ROOT / "data/labels/ground_truth.csv"))
    edits = attempt("spliced.csv", lambda: csv_rows(ROOT / "data/labels/spliced.csv"))
    originals, edits = originals or [], edits or []
    original_map, normal_groups = {}, defaultdict(dict)
    cache = {}
    seen_paths, seen_ids, hashes = set(), set(), defaultdict(list)

    def audio(path):
        if path not in cache:
            cache[path] = read_audio(path)
        return cache[path]

    def add(row, path, kind, cuts, source_files, source_group):
        pcm, frames = audio(path)
        sample_id = path.stem
        require(path not in seen_paths and sample_id not in seen_ids, "Duplicate audio path or ID")
        seen_paths.add(path)
        seen_ids.add(sample_id)
        digest = hashlib.sha256(pcm).hexdigest()
        hashes[digest].append(sample_id)
        if not any(pcm):
            warnings.append({"item": sample_id, "warning": "All-zero PCM audio"})
        manifest.append({
            "sample_id": sample_id, "file_path": relative(path), "file_name": path.name,
            "sample_type": kind, "speaker_id": row["speaker_id"],
            "topic_id": row.get("topic_id", ""), "environment": row.get("environment", ""),
            "natural_event": row.get("natural_event", ""), "take_id": row.get("take_id", ""),
            "method": row.get("method", ""), "is_spliced": int(kind == "spliced"),
            "sample_rate": 16000, "channels": 1, "sample_width_bytes": 2,
            "num_samples": frames, "duration_s": frames / 16000,
            "splice_samples": cuts, "splice_times": [n / 16000 for n in cuts],
            "source_files": source_files, "source_group_id": source_group,
            "speaker_group_id": "speaker:" + row["speaker_id"],
            "review_status": row.get("review_status", ""), "pcm_sha256": digest,
        })

    for row in originals:
        def check_original(row=row):
            kind = row["sample_type"]
            require(kind in ("normal", "natural_events"), "Unknown original sample type")
            source = local_path(row["file_path"])
            require(source.is_file() and source.name == row["file_name"], "Missing/mismatched original")
            require(relative(source) not in original_map, "Duplicate source label")
            require(row["is_spliced"] == "0" and json.loads(row["splice_times"]) == [],
                    "Original audio must have no splice labels")
            speaker = row["speaker_id"]
            require(speaker in ("1", "2"), "Unexpected speaker ID")
            if kind == "normal":
                topic, version = row["topic_id"], row["environment"]
                require(topic in ("1", "2", "3", "4", "5") and version in ("A", "B"),
                        "Invalid normal topic/version")
                require(source.stem == f"{speaker}-{topic}-{version}", "Normal filename mismatch")
                require(version not in normal_groups[(speaker, topic)], "Duplicate A/B member")
                group = f"normal:{speaker}:{topic}"
            else:
                parts = source.stem.split("-")
                require(len(parts) == 3 and parts[0] == speaker and parts[1] in
                        ("N1", "N2", "N3", "N4", "N5") and parts[2] == row["take_id"]
                        and row["take_id"] in ("1", "2") and bool(row["natural_event"]),
                        "Invalid natural event filename/labels")
                group = f"natural:{speaker}:{parts[1]}"
            wav = ROOT / "data/processed/alignment_16k" / kind / (source.stem + ".wav")
            audio(wav)
            add(row, wav, kind, [], [relative(source)], group)
            original_map[relative(source)] = row
            if kind == "normal":
                normal_groups[(speaker, topic)][version] = row
        attempt(row.get("file_name", "original"), check_original)

    if len(normal_groups) != 10 or any(set(g) != {"A", "B"} for g in normal_groups.values()):
        errors.append({"item": "pairs", "error": "Expected 10 complete normal A/B pairs"})
    for row in edits:
        def check_edit(row=row):
            method = row["method"]
            require(method in RECIPES and row["sample_type"] == "spliced" and row["is_spliced"] == "1",
                    "Invalid splice type/label")
            speaker, topic = row["speaker_id"], row["topic_id"]
            pair = normal_groups[(speaker, topic)]
            require(row["group_id"] == f"{speaker}-{topic}", "Incorrect source group")
            path = local_path(row["file_path"])
            require(path.name == row["file_name"] == f"{speaker}-{topic}-{method}.wav", "Splice filename mismatch")
            metadata = read_json(path.with_suffix(".json"))
            for field, value in row.items():
                expected = json.loads(value) if field in ("source_files", "splice_samples", "splice_times") else value
                actual = metadata[field]
                require(actual == expected if isinstance(expected, list) else str(actual) == str(expected),
                        f"CSV/JSON mismatch: {field}")
            pcm, frames = audio(path)
            cuts = json.loads(row["splice_samples"])
            validate_cuts(cuts, frames, 2 if method in ("M1", "M2") else 1)
            same_times(json.loads(row["splice_times"]), cuts)
            require(int(row["sample_rate"]) == 16000 and
                    abs(float(row["duration_s"]) - frames / 16000) < 1e-8, "Duration/sample rate mismatch")
            sources = json.loads(row["source_files"])
            recipe = RECIPES[method]
            expected_sources = sorted(relative(local_path(pair[v]["file_path"])) for v in {v for v, _ in recipe})
            require(sorted(sources) == expected_sources, "Incorrect source recordings")
            segments = metadata["segments"]
            require(len(segments) == len(recipe), "Wrong provenance segment count")
            cursor, expected_cuts = 0, []
            for index, ((version, part), seg) in enumerate(zip(recipe, segments)):
                require((seg["version"], seg["part"]) == (version, part), "Wrong M1-M5 recipe")
                original = pair[version]
                aligned = read_json(local_path(row["alignment_dir"]) / (Path(original["file_name"]).stem + ".json"))
                require(aligned["review_status"] == "approved" and aligned["file_name"] == original["file_name"],
                        "Unapproved/mismatched alignment")
                source_path = local_path(aligned["alignment_wav"])
                expected_path = ROOT / "data/processed/alignment_16k/normal" / (Path(original["file_name"]).stem + ".wav")
                require(source_path == expected_path.resolve() == local_path(seg["source_wav"]), "Incorrect source WAV")
                source_pcm, total = audio(source_path)
                approved = aligned["approved_cut_samples"]
                validate_cuts(approved, total, 2)
                c1, c2 = approved
                start, end = {"P": (0, c1), "T": (c1, c2), "S": (c2, total),
                              "PT": (0, c2), "TS": (c1, total)}[part]
                require((seg["source_start_sample"], seg["source_end_sample"]) == (start, end), "Source interval differs from approved cuts")
                require((seg["output_start_sample"], seg["output_end_sample"]) ==
                        (cursor, cursor + end - start), "Noncontiguous output provenance")
                if index:
                    expected_cuts.append(cursor)
                require(pcm[cursor * 2:(cursor + end - start) * 2] == source_pcm[start * 2:end * 2],
                        "Output PCM differs from declared source interval")
                cursor += end - start
            require(cursor == frames and expected_cuts == cuts, "Output length/splice provenance mismatch")
            if row["review_status"] != "approved":
                warnings.append({"item": path.stem, "warning": "Generated sample listening review is not approved"})
            add(row, path, "spliced", cuts, sources, f"normal:{speaker}:{topic}")
        attempt(row.get("file_name", "splice"), check_edit)

    counts = Counter(r["sample_type"] for r in manifest)
    methods = Counter(r["method"] for r in manifest if r["sample_type"] == "spliced")
    if counts != Counter(normal=20, natural_events=20, spliced=50) or methods != Counter({m: 10 for m in RECIPES}):
        errors.append({"item": "counts", "error": f"Expected 20 normal + 20 natural + 50 spliced; got {dict(counts)}, methods={dict(methods)}"})
    for digest, ids in hashes.items():
        if len(ids) > 1:
            errors.append({"item": ids, "error": f"Duplicate decoded PCM: {digest}"})
    expected_wavs = {local_path(r["file_path"]) for r in manifest}
    actual_wavs = set((ROOT / "data/processed/alignment_16k").rglob("*.wav")) | set((ROOT / "data/processed/spliced").rglob("*.wav"))
    for path in sorted(actual_wavs - expected_wavs):
        errors.append({"item": relative(path), "error": "Unlisted WAV or WAV failed validation"})
    raw_actual = {relative(p) for p in (ROOT / "data/raw").rglob("*") if p.suffix.lower() == ".m4a"}
    if raw_actual != set(original_map):
        errors.append({"item": "raw coverage", "error": f"Unlisted/invalid raw audio: {sorted(raw_actual.symmetric_difference(original_map))}"})
    # A given N event code should describe one event, with two takes per speaker.
    natural = [r for r in manifest if r["sample_type"] == "natural_events"]
    events = defaultdict(set)
    takes = defaultdict(list)
    for r in natural:
        code = r["sample_id"].split("-")[1]
        events[code].add(r["natural_event"])
        takes[(r["speaker_id"], code)].append(r["take_id"])
    if len(events) != 5 or any(len(v) != 1 for v in events.values()) or len(takes) != 10 or any(sorted(v) != ["1", "2"] for v in takes.values()):
        errors.append({"item": "natural events", "error": "Expected 5 consistent event codes, 2 takes each per speaker"})
    if any(not r["environment"] for r in natural):
        warnings.append({"item": "environment", "warning": "Natural event environments are missing; A/B are version labels, not verified physical locations"})
    output.mkdir(parents=True)
    report = {"passed": not errors, "counts": dict(counts), "methods": dict(methods),
              "splice_point_count": sum(len(r["splice_samples"]) for r in manifest),
              "errors": errors, "warnings": warnings,
              "limitations": ["Structural/PCM checks do not establish perceptual quality or semantic coherence.",
                              "No train/validation/test split is assigned."]}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errors:
        with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
            writer.writeheader()
            for row in manifest:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in row.items()})
    print(f"{'PASS' if not errors else 'FAIL'}: {len(manifest)} records, {len(errors)} errors, {len(warnings)} warnings")
    print(f"Report: {output / 'report.json'}")
    print("Manifest written." if not errors else "Manifest withheld; fix errors and rerun with a new output directory.")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
