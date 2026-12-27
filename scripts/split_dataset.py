"""Deterministic, speaker-balanced source-group split of the current dataset.

Writes CSV/JSON metadata only. Does not run a detector or modify audio/labels.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT), f"Path must stay inside project: {value}")
    return path


def canonical_source(value):
    return project_path(value).relative_to(ROOT).as_posix().casefold()


def validate_groups(rows):
    require(len(rows) == 90, "Expected the checked 90-record dataset")
    groups = defaultdict(list)
    ids, paths = set(), set()
    for row in rows:
        require(row["sample_id"] not in ids, "Duplicate sample_id")
        ids.add(row["sample_id"])
        path = canonical_source(row["file_path"])
        require(path not in paths, "Duplicate audio path")
        paths.add(path)
        require(project_path(row["file_path"]).is_file(), f"Missing WAV: {row['file_path']}")
        require(row["speaker_id"] in ("1", "2"), "Unexpected speaker")
        require(row["speaker_group_id"] == "speaker:" + row["speaker_id"], "Speaker group mismatch")
        sources = json.loads(row["source_files"])
        require(isinstance(sources, list) and sources and all(isinstance(s, str) for s in sources),
                "source_files must be a nonempty JSON string list")
        for source in sources:
            require(project_path(source).is_file(), f"Missing original: {source}")
        require(bool(row["pcm_sha256"]), "Missing PCM digest")
        groups[row["source_group_id"]].append(row)
    strata = defaultdict(list)
    for group, members in groups.items():
        speakers = {r["speaker_id"] for r in members}
        require(len(speakers) == 1, f"Mixed speakers within group {group}")
        speaker = next(iter(speakers))
        if group.startswith("normal:"):
            kind = "normal"
            topics = {r["topic_id"] for r in members}
            require(len(topics) == 1 and group == f"normal:{speaker}:{next(iter(topics))}", "Topic/group mismatch")
            require(Counter(r["sample_type"] for r in members) == Counter(normal=2, spliced=5),
                    f"Incomplete normal/derivative group: {group}")
            normals = [r for r in members if r["sample_type"] == "normal"]
            require(sorted(r["environment"] for r in normals) == ["A", "B"], "Incomplete A/B pair")
            require(Counter(r["method"] for r in members if r["sample_type"] == "spliced") ==
                    Counter({f"M{i}": 1 for i in range(1, 6)}), "Incomplete M1-M5 group")
            source_set = {canonical_source(s) for r in normals for s in json.loads(r["source_files"])}
            require(len(source_set) == 2, "Normal pair must have two original sources")
            for row in members:
                require({canonical_source(s) for s in json.loads(row["source_files"])} <= source_set,
                        "Derivative references a different original group")
        elif group.startswith("natural:"):
            kind = "natural_events"
            require(len(members) == 2 and all(r["sample_type"] == kind for r in members),
                    f"Expected two natural takes in {group}")
            require(sorted(r["take_id"] for r in members) == ["1", "2"], "Natural take mismatch")
            require(len({r["natural_event"] for r in members}) == 1, "Mixed event names")
            for row in members:
                name = row["sample_id"].split("-")
                require(len(name) == 3 and group == f"natural:{speaker}:{name[1]}", "Natural group mismatch")
        else:
            raise ValueError(f"Unknown group: {group}")
        strata[(speaker, kind)].append(group)
    require(set(strata) == {(s, k) for s in ("1", "2") for k in ("normal", "natural_events")},
            "Expected both speakers and both group families")
    require(all(len(v) == 5 for v in strata.values()), "Expected five groups per speaker/family")
    return groups, strata


def assert_no_leakage(partitions):
    owners = {key: {} for key in ("source_group_id", "source_files", "pcm_sha256")}
    for split, rows in partitions.items():
        for row in rows:
            values = {"source_group_id": [row["source_group_id"]],
                      "source_files": [canonical_source(s) for s in json.loads(row["source_files"])],
                      "pcm_sha256": [row["pcm_sha256"]]}
            for key, items in values.items():
                for item in items:
                    previous = owners[key].setdefault(item, split)
                    require(previous == split, f"Leakage across {previous}/{split}: {key}={item}")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/dataset_check_v1/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/splits_v1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, output = project_path(args.manifest), project_path(args.output_dir)
    require(not output.exists(), "Output exists; choose a new --output-dir")
    report_path = source.parent / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    require(report.get("passed") is True, "Input dataset check report did not pass")
    raw = source.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    rows = list(reader)
    fields = list(reader.fieldnames or [])
    require("split" not in fields, "Input already contains split assignments")
    groups, strata = validate_groups(rows)
    rng = random.Random(args.seed)
    assignments = {}
    for key in sorted(strata):
        candidates = sorted(strata[key])
        rng.shuffle(candidates)
        # Five indivisible groups per speaker and family: 3/1/1.
        for split, chosen in zip(SPLITS, (candidates[:3], candidates[3:4], candidates[4:])):
            assignments.update({group: split for group in chosen})
    partitions = {split: [] for split in SPLITS}
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        split = assignments[row["source_group_id"]]
        partitions[split].append({**row, "split": split})
    assert_no_leakage(partitions)
    expected = {"train": {"normal": 12, "natural_events": 12, "spliced": 30},
                "validation": {"normal": 4, "natural_events": 4, "spliced": 10},
                "test": {"normal": 4, "natural_events": 4, "spliced": 10}}
    summary = {}
    for split, members in partitions.items():
        counts = dict(Counter(r["sample_type"] for r in members))
        require(counts == expected[split], f"Unexpected split counts: {split}: {counts}")
        summary[split] = {"records": len(members), "sample_types": counts,
                          "speakers": dict(Counter(r["speaker_id"] for r in members)),
                          "groups": sorted({r["source_group_id"] for r in members}),
                          "methods": dict(Counter(r["method"] for r in members if r["method"]))}
    output.mkdir(parents=True)
    for split, members in partitions.items():
        write_csv(output / f"{split}.csv", members, fields + ["split"])
    write_csv(output / "manifest_with_splits.csv",
              [r for split in SPLITS for r in partitions[split]], fields + ["split"])
    metadata = {"seed": args.seed, "input_manifest": str(source.relative_to(ROOT)),
                "input_manifest_sha256": hashlib.sha256(raw).hexdigest(), "python_version": sys.version,
                "policy": "source-group-disjoint, 3/1/1 groups per speaker and group family",
                "assignments": assignments, "summary": summary,
                "input_check_warnings": report.get("warnings", []),
                "limitations": ["Speakers occur in all splits; this is not unseen-speaker evaluation.",
                                "Natural event types may not all occur in each split.",
                                "Review status is preserved, not approved by splitting."]}
    (output / "split_report.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    for split, info in summary.items():
        print(f"{split}: {info['records']} records; {info['sample_types']}")
    print(f"No source group, original source file or identical PCM crosses splits. Output: {output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
