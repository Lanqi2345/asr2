"""Scheme F. Run with fit, test or predict from the project directory."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from detection_metrics import detect, evaluate, match_points, summarize
from features_f import RATE, extract_f, read_pcm
from run_detection import (digest, path_in_project, plot_result, read_splits,
                           require, save_json, write_scores, write_summary)


def features_for(rows):
    features = {}
    for row in rows:
        sid = row["sample_id"]
        require(Path(sid).name == sid and sid not in ("", ".", ".."), "Invalid sample ID")
        samples = read_pcm(path_in_project(row["file_path"]), row.get("pcm_sha256"))
        feature = extract_f(samples)
        # Refine only conspicuous discontinuities within the 5 ms cell.
        strong = feature["signals"]["jump_ratio"] >= 8
        feature["times"][strong] = feature["jump_index"][strong] / RATE
        features[sid] = feature
        print(f"F features: {sid}", flush=True)
    return features


def train(rows, features, seed):
    rng = np.random.default_rng(seed)
    examples, targets = [], []
    for row in rows:
        f = features[row["sample_id"]]
        truth = np.array(json.loads(row["splice_times"]))
        distance = np.full(len(f["times"]), np.inf)
        for t in truth:
            distance = np.minimum(distance, abs(f["times"] - t))
        positive = np.flatnonzero(distance <= 0.025)
        negative = np.flatnonzero(distance > 0.25)
        # Include natural pauses, strong waveform jumps and background changes
        # among negatives so a single conspicuous cue doesn't define a splice.
        if len(negative) > 400:
            hard = []
            for key in ("jump_ratio", "background_local_mean", "pause_strength", "flux_local"):
                rank = np.argsort(f["signals"][key][negative], kind="stable")
                hard.extend(negative[rank[-50:]])
            hard = np.unique(hard)
            rest = np.setdiff1d(negative, hard)
            negative = np.r_[hard, rng.choice(rest, 400 - len(hard), replace=False)]
        examples.append(f["x"][np.r_[positive, negative]])
        targets.append(np.r_[np.ones(len(positive), dtype=int), np.zeros(len(negative), dtype=int)])
    y = np.concatenate(targets)
    require(len(np.unique(y)) == 2, "Training requires positive and negative candidates")
    model = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5,
                                   class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    model.fit(np.concatenate(examples), y)
    return model, {"positive": int(y.sum()), "negative": int(len(y) - y.sum())}


def score(model, features, names):
    scores = {}
    for sid, feature in features.items():
        require(feature["names"] == names, "Feature schema changed. Refit scheme F.")
        scores[sid] = model.predict_proba(feature["x"])[:, 1]
    return scores


def tune(rows, features, scores, merge, tolerance):
    # Suppression is greedy in descending score order. Removing lower scores
    # cannot change any higher-ranked choice. Sweep retained peaks in groups.
    from itertools import groupby
    candidates, records = [], {}
    for row in rows:
        sid = row["sample_id"]
        f = features[sid]
        records[sid] = dict(truth_times=json.loads(row["splice_times"]), predicted_times=[],
                            duration_s=f["duration_s"], matches=[], sample_type=row["sample_type"])
        peaks = detect(f["times"], scores[sid], -np.inf, merge)
        for t in peaks:
            candidates.append((float(scores[sid][np.searchsorted(f["times"], t)]), sid, t))
    candidates.sort(reverse=True)
    trials = []

    def record_trial(threshold):
        overall = summarize(list(records.values()))
        natural = summarize([r for r in records.values() if r["sample_type"] == "natural_events"])
        trials.append(dict(threshold=threshold, natural_fpr=natural["negative_file_fpr"], **overall))

    record_trial(float(np.nextafter(candidates[0][0], np.inf)))
    for threshold, tied in groupby(candidates, key=lambda v: v[0]):
        touched = set()
        for _, sid, t in tied:
            records[sid]["predicted_times"].append(t)
            touched.add(sid)
        for sid in touched:
            r = records[sid]
            r["predicted_times"].sort()
            r["matches"] = match_points(r["truth_times"], r["predicted_times"], tolerance)
        record_trial(threshold)
    best = max(trials, key=lambda r: (r["point_f1"] or 0, -(r["natural_fpr"] or 0),
                                      r["file_accuracy"], r["threshold"]))
    return best["threshold"], trials


def describe(feature, predicted, scores):
    # Observed cues, not causal explanations or calibrated probabilities.
    details = []
    for t in predicted:
        i = int(np.searchsorted(feature["times"], t))
        values = {name: float(feature["signals"][name][i]) for name in
                  ("jump_ratio", "pause_strength", "flux_20ms_db", "background_local_mean")}
        details.append(dict(time_s=t, sample=round(t * RATE), score=float(scores[i]), **values))
    return details


def export(output, rows, features, scores, settings, stage, plots):
    threshold = settings["threshold"]
    if stage == "predict":
        sid = rows[0]["sample_id"]
        points = detect(features[sid]["times"], scores[sid], threshold, settings["merge_s"])
        records = [dict(sample_id=sid, predicted_times=points, truth_times=[])]
    else:
        report = evaluate(rows, features, scores, threshold, settings["merge_s"], settings["tolerance_s"])
        records = report["records"]
        write_summary(output, {"F": report})
        print(f"F {stage}: {report['metrics']['overall']}")
    write_scores(output, "F", rows, features, scores)
    for row, record in zip(rows, records):
        sid = row["sample_id"]
        record["peaks"] = describe(features[sid], record["predicted_times"], scores[sid])
        if plots:
            plot_result(output, "F", row, features[sid], scores[sid], threshold, record)
    if stage == "predict":
        prediction = dict(audio=rows[0]["file_path"], threshold=threshold,
                          predicted_times=points, peaks=records[0]["peaks"])
        save_json(output / "predictions.json", prediction)
        print(json.dumps(prediction, ensure_ascii=False, indent=2))
    else:
        save_json(output / f"F_{stage}.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test", "predict"))
    parser.add_argument("--fit-dir", default="results/f_fit_v1", help="Training output or existing F model directory")
    parser.add_argument("--output-dir", help="New directory for test or predict")
    parser.add_argument("--splits", help="Training split directory, default results/splits_v1")
    parser.add_argument("--audio", help="Single WAV for predict")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--merge-s", type=float, help="Fit only, default 0.2")
    args = parser.parse_args()
    fit_dir = path_in_project(args.fit_dir)
    if args.stage == "fit":
        require(not args.output_dir and not args.audio, "Use --fit-dir for training output")
        require(not fit_dir.exists(), "Choose a new --fit-dir")
        merge = 0.2 if args.merge_s is None else args.merge_s
        require(np.isfinite(merge) and merge > 0, "Invalid peak separation")
        splits = path_in_project(args.splits or "results/splits_v1")
        partitions, hashes = read_splits(splits)
        training = features_for(partitions["train"])
        model, counts = train(partitions["train"], training, 42)
        names = next(iter(training.values()))["names"]
        del training
        rows = partitions["validation"]
        features = features_for(rows)
        scores = score(model, features, names)
        threshold, trials = tune(rows, features, scores, merge, 0.2)
        settings = dict(threshold=threshold, merge_s=merge, tolerance_s=0.2, seed=42,
                        feature_names=names, training_counts=counts, split_hashes=hashes,
                        split_directory=str(splits.relative_to(path_in_project("."))),
                        positive_s=0.025, ignore_s=0.25, scan_ms=5,
                        scales_ms=[100, 500, 2000], refinement_jump_ratio=8,
                        feature_code_sha256=digest(Path(__file__).with_name("features_f.py")))
        fit_dir.mkdir(parents=True)
        save_json(fit_dir / "settings.json", settings)
        save_json(fit_dir / "threshold_search.json", trials)
        joblib.dump(model, fit_dir / "forest_f.joblib")
        print(f"F validation threshold={threshold:.6g}, training={counts}")
        export(fit_dir, rows, features, scores, settings, "validation", args.plots)
        return

    require(args.merge_s is None and not args.splits, "Use the settings saved during fit")
    output = path_in_project(args.output_dir or f"results/f_{args.stage}_v1")
    require(not output.exists(), "Choose a new --output-dir")
    settings = json.loads((fit_dir / "settings.json").read_text(encoding="utf-8"))
    require(digest(Path(__file__).with_name("features_f.py")) == settings["feature_code_sha256"],
            "Feature extraction changed since training. Refit in a new directory.")
    if args.stage == "test":
        require(not args.audio, "Use predict for a single WAV")
        partitions, hashes = read_splits(path_in_project(settings["split_directory"]))
        require(hashes == settings["split_hashes"], "Split files changed since training")
        rows = partitions["test"]
    else:
        require(args.audio, "predict requires --audio")
        path = path_in_project(args.audio)
        rows = [dict(sample_id=path.stem, file_path=str(path))]
    # Load only a trusted local artifact produced by the fit command.
    model = joblib.load(fit_dir / "forest_f.joblib")
    features = features_for(rows)
    scores = score(model, features, settings["feature_names"])
    output.mkdir(parents=True)
    export(output, rows, features, scores, settings, args.stage, args.plots)


if __name__ == "__main__":
    main()
