"""A-E experiments: fit on train/validation, then explicitly evaluate test.

No execution occurs on import. See --help for commands. All outputs use new
directories; original audio, labels and split assignments remain unchanged.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import wave

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from detection_features import FeatureConfig, extract, fit_normalizer, rule_scores
from detection_metrics import detect, evaluate

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ("A", "B", "C", "D", "E")
CODE_FILES = ("run_detection.py", "detection_features.py", "detection_metrics.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path_in_project(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT), f"Path outside project: {value}")
    return path


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes():
    return {name: digest(Path(__file__).resolve().parent / name) for name in CODE_FILES}


def read_splits(directory):
    partitions, hashes = {}, {}
    owners = {key: {} for key in ("sample_id", "source_group_id", "source_files", "pcm_sha256", "file_path")}
    for split in ("train", "validation", "test"):
        path = directory / f"{split}.csv"
        hashes[split] = digest(path)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        require(bool(rows), f"Empty split: {split}")
        seen_ids, seen_paths = set(), set()
        for row in rows:
            require(row["split"] == split, f"Split field mismatch: {row['sample_id']}")
            require(row["sample_type"] in ("normal", "natural_events", "spliced"), "Unknown sample type")
            require(int(row["is_spliced"]) == int(row["sample_type"] == "spliced"), "Class label mismatch")
            canonical = str(path_in_project(row["file_path"])).casefold()
            require(row["sample_id"] not in seen_ids and canonical not in seen_paths, "Duplicate split row")
            seen_ids.add(row["sample_id"])
            seen_paths.add(canonical)
            cuts = json.loads(row["splice_samples"])
            times = json.loads(row["splice_times"])
            frames = int(row["num_samples"])
            require(int(row["sample_rate"]) == 16000 and frames > 0, "Invalid audio metadata")
            if row["sample_type"] == "spliced":
                require(row["method"] in ("M1", "M2", "M3", "M4", "M5"), "Unknown splice method")
                expected_count = 2 if row["method"] in ("M1", "M2") else 1
                require(len(cuts) == len(times) == expected_count, "Invalid splice label count")
            else:
                require(not cuts and not times, "Negative audio must not have splice labels")
            require(all(type(c) is int and 0 < c < frames for c in cuts)
                    and cuts == sorted(set(cuts)), "Invalid splice indices")
            require(all(isinstance(t, (int, float)) and np.isfinite(t) and abs(t - c / 16000) < 1e-8
                        for c, t in zip(cuts, times)), "Time/sample mismatch")
            for key in owners:
                if key == "source_files":
                    values = [str(path_in_project(s)).casefold() for s in json.loads(row[key])]
                elif key == "file_path":
                    values = [canonical]
                else:
                    values = [row[key]]
                require(bool(values) and all(values), f"Missing {key}")
                for value in values:
                    previous = owners[key].setdefault(value, split)
                    require(previous == split, f"Cross-split leakage: {key} {value}")
        partitions[split] = rows
    return partitions, hashes


def load_features(rows, config):
    result = {}
    for row in rows:
        path = path_in_project(row["file_path"])
        # Check current PCM against the dataset snapshot before using features.
        with wave.open(str(path), "rb") as wav:
            require((wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype())
                    == (16000, 1, 2, "NONE"), f"Unexpected WAV format: {path}")
            frames = wav.getnframes()
            pcm = wav.readframes(frames)
        require(frames == int(row["num_samples"]) and len(pcm) == frames * 2, f"Changed/truncated audio: {path}")
        require(hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"], f"PCM changed; recheck dataset: {path}")
        result[row["sample_id"]] = extract(path, config)
        print(f"Features: {row['sample_id']}", flush=True)
    return result


def sampled_rows(row, feature, positive_s, ignore_s, cap, seed, normalizer):
    truth = np.asarray(json.loads(row["splice_times"]))
    times = feature["times"]
    distances = np.min(np.abs(times[:, None] - truth[None, :]), axis=1) if len(truth) else np.full(len(times), np.inf)
    positive = np.flatnonzero(distances <= positive_s)
    negative = np.flatnonzero(distances > ignore_s)
    # Per-file RNG keeps D/E's shared recordings sampled identically, even
    # when E inserts additional natural recordings into the training list.
    key = int(hashlib.sha256(row["sample_id"].encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([seed, key]))
    if len(negative) > cap:
        # Half difficult candidates chosen by an audio-only change score,
        # half random. No event timestamps or validation/test data are used.
        change = rule_scores(feature, normalizer, "C")
        hard = negative[np.argsort(change[negative], kind="stable")[-cap // 2:]]
        remaining = np.setdiff1d(negative, hard)
        random_part = rng.choice(remaining, size=cap - len(hard), replace=False)
        negative = np.r_[hard, random_part]
    indices = np.r_[positive, negative]
    labels = np.r_[np.ones(len(positive), dtype=int), np.zeros(len(negative), dtype=int)]
    return feature["x"][indices], labels


def score_rows(scheme, rows, features, artifact):
    if scheme in ("A", "B", "C"):
        return {r["sample_id"]: rule_scores(features[r["sample_id"]], artifact["normalizer"], scheme) for r in rows}
    model = artifact["models"][scheme]
    positive_column = list(model.classes_).index(1)
    return {r["sample_id"]: model.predict_proba(features[r["sample_id"]]["x"])[:, positive_column] for r in rows}


def choose_threshold(rows, features, scores, merge_s, tolerance):
    values = np.concatenate(list(scores.values()))
    # Include a threshold predicting none, and a bounded validation-only grid.
    candidates = np.unique(np.r_[np.quantile(values, np.linspace(0, 1, 101)),
                                 np.nextafter(values.max(), np.inf)])
    trials, best = [], None
    for threshold in candidates:
        result = evaluate(rows, features, scores, float(threshold), merge_s, tolerance)
        metrics = result["metrics"]["overall"]
        natural_fpr = result["metrics"]["natural_events"]["negative_file_fpr"]
        trials.append({"threshold": float(threshold), "metrics": metrics, "natural_fpr": natural_fpr})
        key = (metrics["point_f1"] or 0, -(natural_fpr if natural_fpr is not None else 1),
               metrics["file_accuracy"] or 0, float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), result)
    return best[1], best[2], trials


def write_scores(directory, scheme, rows, features, scores):
    target = directory / f"{scheme}_scores"
    target.mkdir()
    for row in rows:
        sid = row["sample_id"]
        # Only output curves, not all training feature vectors.
        np.savez_compressed(target / f"{sid}.npz", times=features[sid]["times"], scores=scores[sid])


def write_summary(directory, reports):
    fields = ["scheme", "subset", "recordings", "point_tp", "point_fp", "point_fn", "point_precision",
              "point_recall", "point_f1", "matched_point_mae_s", "file_accuracy", "negative_file_fpr",
              "false_alarms_per_negative_minute"]
    with (directory / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scheme, report in reports.items():
            for subset, metrics in report["metrics"].items():
                writer.writerow({"scheme": scheme, "subset": subset, **metrics})


def plot_result(directory, scheme, row, feature, scores, threshold, record):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    y, rate = sf.read(path_in_project(row["file_path"]))
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    skip = max(1, len(y) // 30000)
    axes[0].plot(np.arange(0, len(y), skip) / rate, y[::skip], linewidth=0.5)
    axes[0].set_ylabel("Amplitude")
    axes[1].plot(feature["times"], scores, linewidth=0.8)
    axes[1].axhline(threshold, color="gray", linestyle="--", label="threshold")
    for index, point in enumerate(record["truth_times"]):
        for axis in axes:
            axis.axvline(point, color="green", linestyle="--",
                         label="truth" if index == 0 and axis == axes[1] else None)
    for index, point in enumerate(record["predicted_times"]):
        for axis in axes:
            axis.axvline(point, color="red", linestyle=":",
                         label="prediction" if index == 0 and axis == axes[1] else None)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    fig.suptitle(f"{scheme}: {row['sample_id']}")
    fig.tight_layout()
    plots = directory / "plots" / scheme
    plots.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots / f"{row['sample_id']}.png", dpi=140)
    plt.close(fig)


def fit(args):
    require(args.seed >= 0, "Seed must be nonnegative")
    require(0 < args.positive_s < args.ignore_s and args.negative_cap >= 2, "Invalid training label/sampling settings")
    require(all(np.isfinite(v) and v > 0 for v in (args.merge_s, args.tolerance_s, args.positive_s, args.ignore_s)),
            "Time parameters must be finite and positive")
    require(args.jobs != 0, "jobs must not be zero")
    split_dir, output = path_in_project(args.splits), path_in_project(args.output_dir)
    require(not output.exists(), "Output exists; choose a new output directory")
    partitions, hashes = read_splits(split_dir)
    config = FeatureConfig()
    # The test WAVs are NOT opened here. Only their split metadata is audited.
    train, validation = partitions["train"], partitions["validation"]
    features = load_features(train + validation, config)
    base_train = [r for r in train if r["sample_type"] != "natural_events"]
    normalizer = fit_normalizer([features[r["sample_id"]]["x"][::5] for r in base_train])
    artifact = {"feature_config": config.to_dict(), "normalizer": normalizer, "models": {},
                "thresholds": {}, "split_hashes": hashes, "split_directory": str(split_dir.relative_to(ROOT)),
                "merge_s": args.merge_s, "tolerance_s": args.tolerance_s,
                "seed": args.seed, "positive_s": args.positive_s, "ignore_s": args.ignore_s,
                "negative_cap": args.negative_cap,
                "packages": {name: importlib.metadata.version(name) for name in
                             ("numpy", "scipy", "scikit-learn", "soundfile", "joblib", "matplotlib")},
                "python": sys.version, "code_hashes": code_hashes(),
                "feature_names": next(iter(features.values()))["names"]}
    sample_counts = {}
    for scheme in ("D", "E"):
        eligible = base_train if scheme == "D" else train
        samples = [sampled_rows(row, features[row["sample_id"]], args.positive_s, args.ignore_s,
                                args.negative_cap, args.seed, normalizer) for row in eligible]
        x, y = np.concatenate([s[0] for s in samples]), np.concatenate([s[1] for s in samples])
        require(set(np.unique(y)) == {0, 1}, f"{scheme}: need both positive and negative candidates")
        model = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5,
                                       max_features="sqrt", class_weight="balanced_subsample",
                                       random_state=args.seed, n_jobs=args.jobs)
        model.fit(x, y)
        artifact["models"][scheme] = model
        sample_counts[scheme] = {"positive": int((y == 1).sum()), "negative": int((y == 0).sum()),
                                 "training_recordings": len(eligible)}
        print(f"Trained {scheme}: {sample_counts[scheme]}", flush=True)
    output.mkdir(parents=True)
    for scheme, model in artifact["models"].items():
        with (output / f"{scheme}_feature_importances.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["feature", "impurity_importance"])
            writer.writerows(sorted(zip(artifact["feature_names"], model.feature_importances_),
                                   key=lambda pair: pair[1], reverse=True))
    reports = {}
    for scheme in SCHEMES:
        scores = score_rows(scheme, validation, features, artifact)
        threshold, report, trials = choose_threshold(validation, features, scores, args.merge_s, args.tolerance_s)
        artifact["thresholds"][scheme] = threshold
        reports[scheme] = report
        save_json(output / f"{scheme}_validation.json", report)
        save_json(output / f"{scheme}_threshold_search.json", trials)
        write_scores(output, scheme, validation, features, scores)
        if args.plots:
            records = {record["sample_id"]: record for record in report["records"]}
            for row in validation:
                sid = row["sample_id"]
                plot_result(output, scheme, row, features[sid], scores[sid], threshold, records[sid])
        print(f"{scheme}: threshold={threshold:.6g}; validation F1={report['metrics']['overall']['point_f1']}")
    joblib.dump(artifact, output / "detectors.joblib")
    settings = {key: value for key, value in artifact.items() if key not in ("models", "normalizer")}
    settings.update({"training_samples": sample_counts,
                     "threshold_selection": "validation point F1, then lower natural-file FPR, then file accuracy, then higher threshold",
                     "limitations": ["Noise is a low-energy quantile proxy, not isolated background noise.",
                                      "Edge windows shrink; candidates need 2 complete frames per side.",
                                      "Short inserted segments can contaminate long context windows.",
                                      "Pending listening/environment warnings are not resolved by training."]})
    save_json(output / "settings.json", settings)
    write_summary(output, reports)
    print(f"Fit complete. Test audio has not been evaluated. Artifact: {output / 'detectors.joblib'}")


def test(args):
    model_path, output = path_in_project(args.model), path_in_project(args.output_dir)
    require(not output.exists(), "Output exists; choose a new output directory")
    # Only load trusted artifacts created by this project: joblib is executable
    # Python serialization, not a safe interchange format for untrusted files.
    artifact = joblib.load(model_path)
    require(code_hashes() == artifact["code_hashes"], "Detection code changed since fitting; refit in a new run")
    split_dir = path_in_project(args.splits or artifact["split_directory"])
    partitions, hashes = read_splits(split_dir)
    require(hashes == artifact["split_hashes"], "Splits changed since fitting; use the original frozen splits")
    for name, version in artifact["packages"].items():
        require(importlib.metadata.version(name) == version,
                f"Package changed since fitting: {name}; use the original environment")
    config = FeatureConfig(**artifact["feature_config"])
    rows = partitions["test"]
    features = load_features(rows, config)
    require(next(iter(features.values()))["names"] == artifact["feature_names"], "Feature schema mismatch")
    output.mkdir(parents=True)
    reports = {}
    for scheme in SCHEMES:
        scores = score_rows(scheme, rows, features, artifact)
        threshold = artifact["thresholds"][scheme]
        report = evaluate(rows, features, scores, threshold, artifact["merge_s"], artifact["tolerance_s"])
        reports[scheme] = report
        save_json(output / f"{scheme}_test.json", report)
        write_scores(output, scheme, rows, features, scores)
        if args.plots:
            records = {record["sample_id"]: record for record in report["records"]}
            for row in rows:
                sid = row["sample_id"]
                plot_result(output, scheme, row, features[sid], scores[sid], threshold, records[sid])
        print(f"{scheme}: {report['metrics']['overall']}", flush=True)
    write_summary(output, reports)
    save_json(output / "evaluation.json", {"model": str(model_path.relative_to(ROOT)),
                                           "model_sha256": digest(model_path), "thresholds": artifact["thresholds"],
                                           "tolerance_s": artifact["tolerance_s"], "merge_s": artifact["merge_s"],
                                           "split_hashes": hashes})
    print(f"Test complete: {output}")


def predict(args):
    model_path, audio_path = path_in_project(args.model), path_in_project(args.audio)
    output = path_in_project(args.output_dir)
    require(not output.exists(), "Output exists; choose a new output directory")
    artifact = joblib.load(model_path)  # trusted locally produced artifact only
    require(code_hashes() == artifact["code_hashes"], "Detection code changed since fitting; refit in a new run")
    for name, version in artifact["packages"].items():
        require(importlib.metadata.version(name) == version, f"Package changed: {name}")
    feature = extract(audio_path, FeatureConfig(**artifact["feature_config"]))
    require(feature["names"] == artifact["feature_names"], "Feature schema mismatch")
    sid = audio_path.stem
    row = {"sample_id": sid}
    output.mkdir(parents=True)
    result = {}
    for scheme in SCHEMES:
        scores = score_rows(scheme, [row], {sid: feature}, artifact)[sid]
        result[scheme] = {"threshold": artifact["thresholds"][scheme],
                          "predicted_times": detect(feature["times"], scores, artifact["thresholds"][scheme], artifact["merge_s"])}
        np.savez_compressed(output / f"{scheme}_scores.npz", times=feature["times"], scores=scores)
    save_json(output / "predictions.json", {"audio": str(audio_path.relative_to(ROOT)), "schemes": result})
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit", help="Fit using training audio; select thresholds on validation only")
    training.add_argument("--splits", default="results/splits_v1")
    training.add_argument("--output-dir", default="results/detection_fit_v1")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--positive-s", type=float, default=0.06)
    training.add_argument("--ignore-s", type=float, default=0.25)
    training.add_argument("--negative-cap", type=int, default=400, help="Maximum negative candidates per training recording")
    training.add_argument("--merge-s", type=float, default=0.3)
    training.add_argument("--tolerance-s", type=float, default=0.2)
    training.add_argument("--jobs", type=int, default=-1)
    training.add_argument("--plots", action="store_true", help="Save validation waveform and score plots")
    training.set_defaults(handler=fit)
    testing = commands.add_parser("test", help="Evaluate frozen detectors once on test audio")
    testing.add_argument("--model", default="results/detection_fit_v1/detectors.joblib")
    testing.add_argument("--splits", default=None)
    testing.add_argument("--output-dir", default="results/detection_test_v1")
    testing.add_argument("--plots", action="store_true", help="Save waveform and score plots for every scheme/recording")
    testing.set_defaults(handler=test)
    prediction = commands.add_parser("predict", help="Predict on one prepared 16k mono WAV, without ground-truth labels")
    prediction.add_argument("--model", default="results/detection_fit_v1/detectors.joblib")
    prediction.add_argument("--audio", required=True)
    prediction.add_argument("--output-dir", default="results/detection_prediction_v1")
    prediction.set_defaults(handler=predict)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
