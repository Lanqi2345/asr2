"""Diagnose saved validation curves without training or opening test audio.

Reads settings.json, *_validation.json and *_scores/*.npz from one fit run.
Only publishes diagnostics in a NEW directory. Does not update detectors.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from detection_metrics import detect, match_points, summarize

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ("A", "B", "C", "D", "E")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT), f"Path outside project: {value}")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_curve(path, duration):
    with np.load(path, allow_pickle=False) as data:
        times = np.asarray(data["times"], dtype=float)
        scores = np.asarray(data["scores"], dtype=float)
    require(times.ndim == scores.ndim == 1 and len(times) == len(scores) and len(times) > 0,
            f"Invalid curve shape: {path}")
    require(np.isfinite(times).all() and np.isfinite(scores).all(), f"Nonfinite curve: {path}")
    require((np.diff(times) > 0).all() and times[0] >= 0 and times[-1] <= duration,
            f"Invalid curve times: {path}")
    return times, scores


def peak_indices(scores):
    return find_peaks(np.r_[-np.inf, scores, -np.inf], plateau_size=1)[0] - 1


def retained_peaks(times, scores, merge_s):
    # Greedy suppression is processed high-to-low. Lowering the threshold can
    # only append lower-scoring peaks; it never changes higher-scoring choices.
    selected = []
    for index in sorted(peak_indices(scores), key=lambda i: (-float(scores[i]), float(times[i]))):
        if all(abs(times[index] - times[j]) >= merge_s for j in selected):
            selected.append(int(index))
    return np.asarray(sorted(selected), dtype=int)


def records_at_threshold(saved_records, curves, kept, threshold, tolerance):
    records = []
    for saved in saved_records:
        sid = saved["sample_id"]
        times, scores = curves[sid]
        indices = kept[sid]
        predicted = [float(times[i]) for i in indices if scores[i] >= threshold]
        records.append({**saved, "predicted_times": predicted,
                        "matches": match_points(saved["truth_times"], predicted, tolerance)})
    return records


def threshold_metrics(records):
    metrics = summarize(records)
    natural = summarize([r for r in records if r["sample_type"] == "natural_events"])
    return {**metrics, "natural_file_fpr": natural["negative_file_fpr"]}


def select_key(metrics, threshold):
    fpr = metrics["natural_file_fpr"]
    return (metrics["point_f1"] or 0, -(fpr if fpr is not None else 1),
            metrics["file_accuracy"] or 0, float(threshold))


def join_keys(row, truth):
    """Identify repeated exact source joins in derivative WAVs, when available."""
    path = project_path(row["file_path"]).with_suffix(".json")
    if not path.is_file() or not truth:
        return [""] * len(truth)
    metadata = read_json(path)
    segments = metadata["segments"]
    require(len(segments) - 1 == len(truth), "Splice metadata join count mismatch")
    keys = []
    for i, (left, right) in enumerate(zip(segments[:-1], segments[1:])):
        require(abs(truth[i] - left["output_end_sample"] / 16000) < 1e-8,
                "Splice provenance differs from validation label")
        key = f"{left['source_wav']}:{left['source_end_sample']} -> {right['source_wav']}:{right['source_start_sample']}"
        keys.append(key.replace("\\", "/"))
    return keys


def event_diagnostics(scheme, records, curves, kept, rows, threshold, tolerance, context_s):
    events, false_positives = [], []
    width = 0.5 if scheme in ("A", "B") else 2.0
    for record in records:
        sid = record["sample_id"]
        times, scores = curves[sid]
        peaks, selected = peak_indices(scores), kept[sid]
        truth = record["truth_times"]
        joins = join_keys(rows[sid], truth)
        matched_truth = {m["truth_s"] for m in record["matches"]}
        matched_predictions = {m["prediction_s"] for m in record["matches"]}
        for event_index, target in enumerate(truth):
            local_mask = np.abs(times - target) <= tolerance
            near = np.flatnonzero(local_mask)
            peak = int(near[np.argmax(scores[near])]) if len(near) else None
            raw_near = peaks[np.abs(times[peaks] - target) <= tolerance]
            kept_near = selected[np.abs(times[selected] - target) <= tolerance]
            raw_above = raw_near[scores[raw_near] >= threshold]
            kept_above = kept_near[scores[kept_near] >= threshold]
            wide = selected[np.abs(times[selected] - target) <= context_s]
            strongest = int(wide[np.argmax(scores[wide])]) if len(wide) else None
            if target in matched_truth:
                status = "matched"
            elif len(raw_above) and not len(kept_above):
                status = "above_threshold_peak_suppressed_by_merge"
            elif len(kept_above):
                status = "candidate_present_but_one_to_one_assignment_missed"
            elif len(kept_near):
                status = "retained_local_peak_below_threshold"
            elif len(raw_near):
                status = "local_peak_suppressed_even_before_thresholding"
            else:
                status = "no_local_peak_within_tolerance"
            events.append({
                "scheme": scheme, "sample_id": sid, "method": record["method"],
                "source_group_id": rows[sid]["source_group_id"], "source_join_key": joins[event_index],
                "truth_s": target, "status": status, "threshold": threshold,
                "max_score_within_tolerance": float(scores[peak]) if peak is not None else None,
                "max_score_time_s": float(times[peak]) if peak is not None else None,
                "max_score_offset_s": float(times[peak] - target) if peak is not None else None,
                "raw_local_peak_count": len(raw_near), "retained_local_peak_count": len(kept_near),
                "strongest_context_peak_time_s": float(times[strongest]) if strongest is not None else None,
                "strongest_context_peak_score": float(scores[strongest]) if strongest is not None else None,
                "strong_context_peak_outside_tolerance": bool(strongest is not None and
                    abs(times[strongest] - target) > tolerance and scores[strongest] >= threshold),
                "shrunk_window_at_truth": target < width or record["duration_s"] - target < width,
            })
        for prediction in record["predicted_times"]:
            if prediction in matched_predictions:
                continue
            index = int(np.argmin(abs(times - prediction)))
            false_positives.append({
                "scheme": scheme, "sample_id": sid, "sample_type": record["sample_type"],
                "method": record["method"], "natural_event": record["natural_event"],
                "prediction_s": prediction, "score": float(scores[index]), "threshold": threshold,
                "distance_to_nearest_truth_s": min(abs(prediction - t) for t in truth) if truth else None,
                "shrunk_window": prediction < width or record["duration_s"] - prediction < width,
            })
    return events, sorted(false_positives, key=lambda r: -r["score"])


def plot_search(path, scheme, trials, original):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for metric in ("point_precision", "point_recall", "point_f1"):
        axes[0].plot([r["threshold"] for r in trials],
                     [np.nan if r[metric] is None else r[metric] for r in trials], label=metric)
    axes[0].axvline(original, color="gray", linestyle="--", label="original threshold")
    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Metric")
    axes[0].legend()
    axes[1].plot([r["point_recall"] for r in trials],
                 [np.nan if r["point_precision"] is None else r["point_precision"] for r in trials], ".-")
    axes[1].set_xlabel("Point recall")
    axes[1].set_ylabel("Point precision")
    fig.suptitle(f"{scheme}: validation-only threshold diagnostics")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", default="results/detection_fit_v1")
    parser.add_argument("--output-dir", default="results/validation_diagnosis_v1")
    parser.add_argument("--context-s", type=float, default=1.0)
    parser.add_argument("--plots", action="store_true", help="Save threshold and precision-recall plots")
    args = parser.parse_args()
    require(np.isfinite(args.context_s) and args.context_s > 0, "Invalid context radius")
    fitted, output = project_path(args.fit_dir), project_path(args.output_dir)
    require(not output.exists(), "Output exists; choose a new --output-dir")
    settings = read_json(fitted / "settings.json")
    merge_s, tolerance = settings["merge_s"], settings["tolerance_s"]
    require(args.context_s >= tolerance, "Context radius must cover matching tolerance")
    # Reuse the exact evaluator that produced the saved run; never change the
    # matching tolerance or rewrite old results in this diagnostic operation.
    metric_file = Path(__file__).resolve().parent / "detection_metrics.py"
    expected_hash = settings.get("code_hashes", {}).get("detection_metrics.py")
    if expected_hash:
        require(hashlib.sha256(metric_file.read_bytes()).hexdigest() == expected_hash,
                "Evaluator changed since fitting; diagnose with the original evaluator")
    manifest = project_path(settings["split_directory"]) / "validation.csv"
    require(hashlib.sha256(manifest.read_bytes()).hexdigest() == settings["split_hashes"]["validation"],
            "Validation split changed since fitting")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows_list = list(csv.DictReader(handle))
    rows = {row["sample_id"]: row for row in rows_list}
    require(len(rows) == len(rows_list), "Duplicate validation sample ID")
    data = {}
    for scheme in SCHEMES:
        saved = read_json(fitted / f"{scheme}_validation.json")
        require({r["sample_id"] for r in saved["records"]} == set(rows)
                and len(saved["records"]) == len(rows), "Saved predictions differ from validation manifest")
        curves, kept = {}, {}
        threshold = settings["thresholds"][scheme]
        for record in saved["records"]:
            sid = record["sample_id"]
            require(record["truth_times"] == json.loads(rows[sid]["splice_times"]), "Saved ground truth mismatch")
            times, scores = read_curve(fitted / f"{scheme}_scores" / f"{sid}.npz", record["duration_s"])
            actual = detect(times, scores, threshold, merge_s)
            require(actual == record["predicted_times"], "Saved score curve no longer reproduces predictions")
            curves[sid] = times, scores
            kept[sid] = retained_peaks(times, scores, merge_s)
        baseline = records_at_threshold(saved["records"], curves, kept, threshold, tolerance)
        require(all(a["predicted_times"] == b["predicted_times"] for a, b in zip(baseline, saved["records"])),
                "Precomputed suppression differs from original detector")
        data[scheme] = (saved, curves, kept)
    output.mkdir(parents=True)
    comparison, all_events, all_fp = [], [], []
    summaries = {}
    for scheme, (saved, curves, kept) in data.items():
        original_threshold = settings["thresholds"][scheme]
        # Exact behavioral breakpoints: the prediction set changes only when
        # passing a retained peak score, not at every acoustic frame score.
        peak_scores = np.concatenate([curves[sid][1][indices] for sid, indices in kept.items()])
        require(len(peak_scores) > 0, "No retained peaks")
        candidates = np.unique(np.r_[peak_scores, original_threshold, np.nextafter(peak_scores.max(), np.inf)])
        trials, best = [], None
        for threshold in candidates:
            records = records_at_threshold(saved["records"], curves, kept, float(threshold), tolerance)
            metrics = threshold_metrics(records)
            trials.append({"threshold": float(threshold), **metrics})
            key = select_key(metrics, threshold)
            if best is None or key > best[0]:
                best = key, float(threshold), metrics
        original_metrics = threshold_metrics(saved["records"])
        events, false_positives = event_diagnostics(scheme, saved["records"], curves, kept, rows,
                                                  original_threshold, tolerance, args.context_s)
        all_events.extend(events)
        all_fp.extend(false_positives)
        matched_keys = {r["source_join_key"] for r in events if r["status"] == "matched" and r["source_join_key"]}
        summaries[scheme] = {
            "original_threshold": original_threshold, "original_metrics": original_metrics,
            "exact_search_threshold": best[1], "exact_search_metrics": best[2],
            "point_diagnostic_counts": dict(Counter(r["status"] for r in events)),
            "matched_distinct_source_joins": len(matched_keys),
            "false_positives_in_shrunk_windows": sum(r["shrunk_window"] for r in false_positives),
            "false_positive_count": len(false_positives), "threshold_candidates": len(trials)}
        for label, threshold, metrics in (("original", original_threshold, original_metrics),
                                          ("exact_validation_search", best[1], best[2])):
            comparison.append({"scheme": scheme, "setting": label, "threshold": threshold, **metrics})
        write_csv(output / f"{scheme}_threshold_sweep.csv", trials, list(trials[0]))
        if args.plots:
            plot_search(output / f"{scheme}_threshold_diagnostic.png", scheme, trials, original_threshold)
        print(f"{scheme}: original F1={original_metrics['point_f1']}; exact validation search F1={best[2]['point_f1']}; "
              f"point diagnostics={summaries[scheme]['point_diagnostic_counts']}", flush=True)
    if all_events:
        write_csv(output / "point_diagnostics.csv", all_events, list(all_events[0]))
    fp_fields = ["scheme", "sample_id", "sample_type", "method", "natural_event", "prediction_s", "score",
                 "threshold", "distance_to_nearest_truth_s", "shrunk_window"]
    write_csv(output / "false_positives.csv", all_fp, fp_fields)
    write_csv(output / "threshold_comparison.csv", comparison, list(comparison[0]))
    write_json(output / "diagnosis.json", {
        "fit_directory": str(fitted.relative_to(ROOT)), "tolerance_s": tolerance,
        "merge_s": merge_s, "context_s": args.context_s, "schemes": summaries,
        "limitations": ["Diagnostic categories describe score behavior, not proven acoustic causes.",
                         "Exact search is a validation-only diagnostic, not a new independent evaluation.",
                         "No model, threshold, training data or test data was modified.",
                         "A shrunk-window flag is an association, not proof of an edge artifact.",
                         "Distinct source joins remove exact join duplication but do not make remaining cases statistically independent."]})
    print(f"Diagnostics saved: {output}. Frozen model and thresholds unchanged.")


if __name__ == "__main__":
    main()
