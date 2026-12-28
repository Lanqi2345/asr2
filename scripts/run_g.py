"""G: blind detection, optional validation calibration, frozen test evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from detection_metrics import match_points, summarize
from features_g import detect_g

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = .2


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


def scan(path, merge, expected=None, detector=detect_g):
    y, rate, channel = read_audio(path)
    if expected:
        pcm = np.rint(y * 32768).astype("<i2").tobytes()
        if rate != 16000 or hashlib.sha256(pcm).hexdigest() != expected:
            raise ValueError(f"Audio changed since dataset check: {path}")
    result = dict(duration_s=len(y) / rate, sample_rate=rate, channel_index=channel)
    detected = detector(y, rate, merge)
    if isinstance(detected, tuple):
        result["candidates"], result["environment_hints"] = detected
    else:
        result["candidates"] = detected
    return result


def predictions(scan_result, threshold):
    return [p for p in scan_result["candidates"] if p["score"] >= threshold]


def plot(path, result, threshold, destination, truth=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y, rate, _ = read_audio(path)
    fig, axes = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
    stride = max(1, len(y) // 40000)
    axes[0].plot(np.arange(0, len(y), stride) / rate, y[::stride], lw=.5)
    axes[0].set_ylabel("Amplitude")
    points = result["candidates"]
    axes[1].vlines([p["time_s"] for p in points], 0, [p["score"] for p in points], color="steelblue")
    axes[1].axhline(threshold, color="gray", ls="--", label="threshold")
    for ax in axes:
        for i, t in enumerate(truth):
            ax.axvline(t, color="green", ls="--", label="truth" if i == 0 else None)
        for i, p in enumerate(predictions(result, threshold)):
            ax.axvline(p["time_s"], color="crimson", ls=":", label="prediction" if i == 0 else None)
    axes[1].set(xlabel="Time (s)", ylabel="Candidate score", xlim=(0, len(y) / rate))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def evaluate(rows, scans, threshold, tolerance=TOLERANCE):
    records = []
    for row in rows:
        sid = row["sample_id"]
        truth = json.loads(row["splice_times"])
        predicted = [p["time_s"] for p in predictions(scans[sid], threshold)]
        matches = match_points(truth, predicted, tolerance)
        records.append(dict(sample_id=sid, sample_type=row["sample_type"], method=row["method"],
                            natural_event=row["natural_event"], duration_s=scans[sid]["duration_s"],
                            truth_times=truth, predicted_times=predicted, matches=matches))
    return records


def metrics(records):
    report = {"overall": summarize(records)}
    for key in ("sample_type", "method", "natural_event"):
        for value in sorted({r[key] for r in records if r[key]}):
            report[value] = summarize([r for r in records if r[key] == value])
    return report


def localization_report(records, output, filename="localization.csv"):
    # Same predictions throughout. Re-match one-to-one at each tolerance,
    # without adjusting the decision threshold to improve individual rows.
    rows = []
    for ms in (20, 50, 100, 200):
        checked = [dict(r, matches=match_points(r["truth_times"], r["predicted_times"], ms / 1000))
                   for r in records]
        hits = sum(bool(r["truth_times"]) and
                   len(r["matches"]) == len(r["predicted_times"]) == len(r["truth_times"])
                   for r in checked)
        rows.append(dict(tolerance_ms=ms, perfectly_localized_spliced_files=hits,
                         spliced_files=sum(bool(r["truth_times"]) for r in checked), **summarize(checked)))
    with (output / filename).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"±{row['tolerance_ms']} ms: TP={row['point_tp']} FP={row['point_fp']} "
              f"FN={row['point_fn']} F1={row['point_f1']} "
              f"complete={row['perfectly_localized_spliced_files']}/{row['spliced_files']}")


def calibrate(rows, scans, tolerance=TOLERANCE):
    values = {p["score"] for s in scans.values() for p in s["candidates"]}
    values.add(float(np.nextafter(max(values, default=0.), np.inf)))
    trials = []
    for value in sorted(values, reverse=True):
        records = evaluate(rows, scans, value, tolerance)
        trials.append(dict(threshold=value, **summarize(records)))
    best = max(trials, key=lambda r: (r["point_f1"] or 0, r["point_recall"] or 0,
                                     -(r["negative_file_fpr"] or 0), r["threshold"]))
    return best["threshold"], trials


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


def audit_candidates(rows, scans, threshold, output, tolerance, scheme=None):
    """Post-hoc diagnostics. Truth never enters candidate extraction."""
    fields = ["sample_id", "outcome", "truth_s", "time_s", "error_ms", "score",
              "branch", "highpass_ratio", "lpc_ratio", "jump_ratio", "isolation",
              "background_change", "gain_change_db", "reliability"]
    if scheme in ("G4", "G5"):
        fields.extend(["g3_score_before_merge", "absolute_score", "local_factor",
                       "multiscale_isolation", "active_neighbor_bins", "transient_span_ms",
                       "burst", "isolation_0.5ms", "isolation_1ms", "isolation_2ms",
                       "isolation_5ms", "isolation_10ms"])
    if scheme == "G5":
        fields.extend(["g4_score", "residual_score", "difference_ratio",
                       "forward_error", "backward_error", "energy_fraction"])
    with (output / "candidate_audit.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            sid = row["sample_id"]
            truth = json.loads(row["splice_times"])
            hits = predictions(scans[sid], threshold)
            matched = match_points(truth, [p["time_s"] for p in hits], tolerance)
            by_prediction = {m["prediction_s"]: m["truth_s"] for m in matched}
            for p in hits:
                t = by_prediction.get(p["time_s"])
                writer.writerow(dict(p, sample_id=sid, outcome="TP" if t is not None else "FP",
                                     truth_s=t, error_ms=None if t is None else 1000 * (p["time_s"] - t)))
            for t in truth:
                if t in by_prediction.values():
                    continue
                nearby = [p for p in scans[sid]["candidates"] if abs(p["time_s"] - t) <= tolerance]
                best = max(nearby, key=lambda p: p["score"], default={})
                outcome = "FN_no_retained_candidate"
                if best:
                    outcome = "FN_below_threshold" if best["score"] < threshold else "FN_competing_match"
                writer.writerow(dict(best, sample_id=sid, outcome=outcome, truth_s=t,
                                     error_ms=1000 * (best["time_s"] - t) if best else None))


def main(scheme="G"):
    upgraded = scheme in ("G2", "G3", "G4", "G5")
    detector = detect_g
    if scheme == "G5":
        from features_g5 import scan_g5, DEFAULT_THRESHOLD
        detector = scan_g5
    elif scheme == "G4":
        from features_g4 import scan_g4
        detector = scan_g4
    elif scheme == "G3":
        from features_g3 import scan_g3
        detector = scan_g3
    elif upgraded:
        from features_g2 import detect_g2
        detector = detect_g2
    default_threshold = DEFAULT_THRESHOLD if scheme == "G5" else {"G": 2.5, "G2": .60, "G3": .45, "G4": .45}[scheme]
    target = .05 if upgraded else TOLERANCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "validation", "test"))
    parser.add_argument("--audio", type=Path, help="Local file, required for predict")
    parser.add_argument("--splits", type=Path, default=ROOT / "results/splits_v1")
    parser.add_argument("--settings", type=Path, help="Reuse settings.json from validation")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--threshold", type=float, help=f"Heuristic default {default_threshold}, not a probability")
    parser.add_argument("--merge-s", type=float, help="Minimum peak spacing in seconds")
    parser.add_argument("--calibrate", action="store_true", help=f"Validation point F1 within {target:g} s")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if (args.stage == "predict") != bool(args.audio):
        parser.error("--audio is required only for predict")
    if args.calibrate and (args.stage != "validation" or args.threshold is not None or args.settings):
        parser.error("--calibrate requires validation without --threshold or --settings")
    if args.settings and (args.threshold is not None or args.merge_s is not None):
        parser.error("Use saved settings or manual parameters, not both")
    if args.stage == "test" and not args.settings:
        parser.error("Provide --settings from a validation run for frozen evaluation")
    output = args.output_dir or ROOT / "results" / f"{scheme.lower()}_{args.stage}_v1"
    if output.exists():
        parser.error("Output exists. Choose a new --output-dir")
    code_hash = hashlib.sha256(Path(__file__).with_name("features_g.py").read_bytes()).hexdigest()
    if upgraded:
        code_hash = hashlib.sha256((code_hash + hashlib.sha256(
            Path(__file__).with_name("features_g2.py").read_bytes()).hexdigest()).encode()).hexdigest()
    if scheme in ("G3", "G4", "G5"):
        code_hash = hashlib.sha256((code_hash + hashlib.sha256(
            Path(__file__).with_name("features_g3.py").read_bytes()).hexdigest()).encode()).hexdigest()
    if scheme in ("G4", "G5"):
        code_hash = hashlib.sha256((code_hash + hashlib.sha256(
            Path(__file__).with_name("features_g4.py").read_bytes()).hexdigest()).encode()).hexdigest()
    if scheme == "G5":
        code_hash = hashlib.sha256((code_hash + hashlib.sha256(
            Path(__file__).with_name("features_g5.py").read_bytes()).hexdigest()).encode()).hexdigest()
    threshold = default_threshold if args.threshold is None else args.threshold
    merge = (.10 if upgraded else .2) if args.merge_s is None else args.merge_s
    source = "manual" if args.threshold is not None else "heuristic"
    if args.settings:
        config = json.loads(args.settings.read_text(encoding="utf-8"))
        if config.get("scheme", "G") != scheme:
            parser.error(f"Expected settings for {scheme}")
        if config["feature_sha256"] != code_hash:
            parser.error("Detector changed since calibration. Recheck validation.")
        threshold, merge, source = config["threshold"], config["merge_s"], config["threshold_source"]
    if not np.isfinite([threshold, merge]).all() or threshold < 0 or merge <= 0:
        parser.error("Invalid threshold or merge interval")
    if args.stage == "predict":
        result = scan(args.audio, merge, detector=detector)
        hits = predictions(result, threshold)
        output.mkdir(parents=True)
        write_json(output / "predictions.json", dict(audio=str(args.audio), threshold=threshold,
                   merge_s=merge, threshold_source=source, predicted_times=[p["time_s"] for p in hits],
                   peaks=hits, **result))
        print(f"{scheme}: {len(hits)} suspected joins at {[round(p['time_s'], 5) for p in hits]} s")
        if args.plots:
            plot(args.audio, result, threshold, output / "prediction.png")
    else:
        rows = read_split(args.splits, args.stage)
        if args.stage == "test":
            for key in ("source_group_id", "pcm_sha256"):
                if set(config["validation_keys"][key]) & {row[key] for row in rows}:
                    parser.error(f"Validation/test overlap: {key}")
        scans = {}
        for row in rows:
            sid = row["sample_id"]
            scans[sid] = scan(ROOT / row["file_path"], merge, row["pcm_sha256"], detector)
            print(f"{scheme} scanned {sid}", flush=True)
        output.mkdir(parents=True)
        if args.calibrate:
            if upgraded:
                print(f"Default threshold {threshold:g} before calibration")
                localization_report(evaluate(rows, scans, threshold), output, "localization_default.csv")
            threshold, trials = calibrate(rows, scans, target)
            source = "validation_point_f1"
            write_json(output / "threshold_search.json", trials)
        if args.stage == "validation":
            validation_keys = {key: sorted({r[key] for r in rows}) for key in ("source_group_id", "pcm_sha256")}
            write_json(output / "settings.json", dict(scheme=scheme, threshold=threshold, merge_s=merge,
                       selection_tolerance_s=target,
                       threshold_source=source, feature_sha256=code_hash, validation_keys=validation_keys))
        records = evaluate(rows, scans, threshold, target)
        report = metrics(records)
        if upgraded:
            print(f"Selected threshold {threshold:.6g}. Primary tolerance ±50 ms")
            audit_candidates(rows, scans, threshold, output, target, scheme)
        localization_report(records, output)
        write_json(output / f"{scheme}_{args.stage}.json", dict(metrics=report, records=records,
                   threshold=threshold, threshold_source=source, tolerance_s=target, merge_s=merge))
        write_json(output / "candidates.json", scans)
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["scheme", "subset", *report["overall"]])
            writer.writeheader()
            for subset, values in report.items():
                writer.writerow(dict(scheme=scheme, subset=subset, **values))
        print(f"{scheme} threshold={threshold:.6g} {args.stage}: {report['overall']}")
        if args.plots:
            for row, record in zip(rows, records):
                sid = row["sample_id"]
                plot(ROOT / row["file_path"], scans[sid], threshold, output / f"{sid}.png", record["truth_times"])
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
