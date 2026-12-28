"""Grouped development evaluation and single-file inference for the unified detector."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from detection_metrics import match_points, summarize
from features_unified import FULL, WAVE, detect, extract, matrix, score, standardize
from run_g import ROOT, read_audio, read_split, write_json
from run_hi import file_scores


RESULTS = ROOT / "results"
OUT = RESULTS / "unified_v2"
# Only calibration changes. Reuse the PCM- and code-checked feature cache.
FEATURE_CACHE = RESULTS / "unified_v1/features"
FROZEN = RESULTS / "frozen_train54_v1"
SPLITS = RESULTS / "splits_v1"
TOL = .050
VARIANTS = {"wave": WAVE, "wave_c50": WAVE + ("c50_change_db",), "unified": FULL}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    write_json(temp, value)
    temp.replace(path)


def table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def signature():
    digest = hashlib.sha256()
    for suffix in ("g", "g2", "g3", "g4", "hi", "unified"):
        digest.update(Path(__file__).with_name(f"features_{suffix}.py").read_bytes())
    return digest.hexdigest()


def dataset():
    frozen = read(FROZEN / "frozen.json")
    manifest = hashlib.sha256((SPLITS / "train.csv").read_bytes()).hexdigest()
    rows = read_split(SPLITS, "train")
    if (frozen["split"] != "train" or frozen["train_sha256"] != manifest
            or len(rows) != 54 or read(FROZEN / "errors.json")):
        raise ValueError("需要与 train.csv 一致且完整的冻结评估结果")
    # Keep every source family (including its edits) on a single side.
    owners = {}
    for r in rows:
        for key in ("source_group_id", "pcm_sha256"):
            if owners.setdefault((key, r[key]), r["speaker_id"]) != r["speaker_id"]:
                raise ValueError(f"说话人分组存在重叠 {key}")
    code = signature()
    cache = FEATURE_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, 1):
        sid = row["sample_id"]
        path = cache / (sid + ".json")
        y, rate, _ = read_audio(ROOT / row["file_path"])
        pcm = hashlib.sha256(np.rint(y * 32768).astype("<i2").tobytes()).hexdigest()
        if rate != 16000 or pcm != row["pcm_sha256"]:
            raise ValueError(f"{sid} 音频与清单不一致")
        item = read(path) if path.exists() else {}
        reuse = item.get("signature") == code and item.get("pcm_sha256") == pcm
        print(f"[{index:02d}/{len(rows)}] {sid} {'复用缓存' if reuse else '提取波形、C50、WavLM'}", flush=True)
        if not reuse:
            item = dict(signature=code, pcm_sha256=pcm, candidates=extract(y, rate))
            save(path, item)
        row["points"] = item["candidates"]
        row["truth"] = json.loads(row["splice_times"])
        row["duration"] = len(y) / rate
        baseline = read(FROZEN / "candidates" / (sid + ".json"))["J"]
        if [p["time_s"] for p in baseline["candidates"]] != [p["time_s"] for p in row["points"]]:
            raise ValueError(f"{sid} 当前候选时间与冻结 J 不一致，停止比较")
        row["baseline"] = baseline["candidates"]
    return rows, frozen["settings"]["J"]["threshold"], manifest


def fit(rows, fields, *, positive_s=.002):
    points, labels = [], []
    for r in rows:
        for p in r["points"]:
            distance = min((abs(p["time_s"] - t) for t in r["truth"]), default=np.inf)
            # Do not teach a random peak tens of milliseconds away as a splice.
            if positive_s < distance <= TOL:
                continue
            points.append(p)
            labels.append(int(distance <= positive_s))
    if len(set(labels)) < 2:
        raise ValueError("训练分组缺少正例或负例，不能拟合")
    x = matrix(points, fields)
    mean, scale = [], []
    for col in x.T:
        valid = col[np.isfinite(col)]
        mean.append(float(valid.mean()) if valid.size else 0.)
        std = float(valid.std()) if valid.size else 0.
        scale.append(std if std > 1e-8 else 1.)
    model = dict(fields=list(fields), mean=mean, scale=scale,
                 positives=sum(labels), negatives=len(labels)-sum(labels))
    clf = LogisticRegression(C=.5, solver="lbfgs", max_iter=1000)
    clf.fit(standardize(x, model), labels)
    model.update(weights=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]))
    return model


def folds(rows, key):
    groups = sorted({r[key] for r in rows})
    if len(groups) < 2:
        raise ValueError(f"{key} 至少需要两组")
    for group in groups:
        train = [r for r in rows if r[key] != group]
        held = [r for r in rows if r[key] == group]
        if {r["pcm_sha256"] for r in train} & {r["pcm_sha256"] for r in held}:
            raise ValueError("分组间存在相同音频")
        yield group, train, held


def calibrated(rows, fields):
    # Pool evidence relative to each inner fit's mean-feature score. Raw
    # intercepts differ when the number of positive candidates changes.
    held_scores = []
    possible = set()
    for _, train, held in folds(rows, "source_group_id"):
        model = fit(train, fields)
        for r in held:
            points = score(r["points"], model)
            evidence = [(p["time_s"], p["score"] - model["bias"]) for p in points]
            held_scores.append((r["truth"], evidence))
            # Lowering a threshold past an unmatched peak cannot improve either
            # objective. Require evidence above the training mean at minimum.
            possible.update(v for time, v in evidence if v > 0 and
                            any(abs(time - t) <= TOL for t in r["truth"]))
    if not possible:
        raise ValueError("训练组校准未找到高于基准分且能命中的候选点，停止生成模型")
    positives = sum(bool(truth) for truth, _ in held_scores)
    cuts = sum(len(truth) for truth, _ in held_scores)
    trials = []
    for margin in sorted(possible, reverse=True):
        supported = flagged = tp = alarms = false_files = 0
        for truth, evidence in held_scores:
            times = [time for time, v in evidence if v >= margin]
            matches = match_points(truth, times, TOL)
            supported += bool(matches)
            flagged += bool(times)
            false_files += bool(times and not truth)
            tp += len(matches)
            alarms += len(times)
        # A correct recording needs at least one matched alarm. Point F1
        # additionally penalizes every unmatched alarm, even on positive files.
        file_support_f1 = 2 * supported / (positives + flagged)
        point_f1 = 2 * tp / (cuts + alarms)
        objective = 2 * file_support_f1 * point_f1 / (file_support_f1 + point_f1)
        trials.append(dict(margin=margin, objective=objective, file_support_f1=file_support_f1,
                           point_f1=point_f1, supported_files=supported, false_files=false_files,
                           point_tp=tp, point_fp=alarms-tp, point_fn=cuts-tp))
    best = max(trials, key=lambda x: (x["objective"], -x["false_files"], -x["point_fp"], x["margin"]))
    model = fit(rows, fields)
    model["threshold"] = model["bias"] + best["margin"]
    model["calibration"] = best
    return model


def record(r, points, threshold):
    times = [p["time_s"] for p in points if p["score"] >= threshold]
    return dict(sample_id=r["sample_id"], speaker_id=r["speaker_id"], source_group_id=r["source_group_id"],
                sample_type=r["sample_type"], method=r["method"], natural_event=r["natural_event"],
                duration_s=r["duration"], threshold=threshold, truth_times=r["truth"], predicted_times=times,
                matches=match_points(r["truth"], times, TOL))


def report(name, speaker, records):
    labels = np.array([bool(r["truth_times"]) for r in records])
    alarms = np.array([bool(r["predicted_times"]) for r in records])
    counts = file_scores(labels, alarms)
    counts["balanced_accuracy"] = (counts["recall"] + 1 - counts["fpr"]) / 2
    hits = sum(bool(r["matches"]) for r in records)
    counts.update(supported_files=hits, wrong_location_only=counts["tp"]-hits,
                  normal_fp=sum(r["sample_type"] == "normal" and bool(r["predicted_times"]) for r in records),
                  natural_fp=sum(r["sample_type"] == "natural_events" and bool(r["predicted_times"]) for r in records))
    point = summarize(records)
    counts.update({k: v for k, v in point.items() if k.startswith("point_")})
    return dict(variant=name, speaker=speaker, files=len(records), **counts)


def evaluate():
    rows, j_threshold, manifest = dataset()
    OUT.mkdir(parents=True, exist_ok=True)
    speakers = sorted({r["speaker_id"] for r in rows})
    results = {"J": [record(r, r["baseline"], j_threshold) for r in rows]}
    models, audit = {}, []
    for name, fields in VARIANTS.items():
        results[name] = []
        models[name] = {}
        for speaker, train, held in folds(rows, "speaker_id"):
            print(f"{name} 留出说话人 {speaker}，训练 {len(train)} 条，评估 {len(held)} 条", flush=True)
            model = calibrated(train, fields)
            models[name][speaker] = model
            for r in held:
                points = score(r["points"], model)
                results[name].append(record(r, points, model["threshold"]))
                if name == "unified":
                    for p in points:
                        audit.append(dict(sample_id=r["sample_id"], held_speaker=speaker,
                                          threshold=model["threshold"], alarm=int(p["score"] >= model["threshold"]),
                                          **{k: v for k, v in p.items() if k != "contributions"},
                                          **{"term_"+k: v for k, v in p["contributions"].items()}))
            if name == "unified":
                fold = report(name, speaker, [r for r in results[name] if r["speaker_id"] == speaker])
                print(f"  留出 {speaker}：阈值={model['threshold']:.3f} 基准={model['bias']:.3f} "
                      f"原始录音误报={fold['fp']} 位置命中录音={fold['supported_files']} "
                      f"误报点={fold['point_fp']}")
    summaries, details = [], []
    print("按说话人留出评估，位置命中范围 ±50 ms")
    for name, records in results.items():
        m = report(name, "all", records)
        summaries.append(m)
        print(f"{name:10} 录音 F1={m['f1']:.3f} 误报={m['fp']} 漏报={m['fn']} "
              f"位置命中录音={m['supported_files']} 仅异位报警={m['wrong_location_only']} "
              f"剪接点 TP={m['point_tp']} FP={m['point_fp']} FN={m['point_fn']}")
        for speaker in speakers:
            summaries.append(report(name, speaker, [r for r in records if r["speaker_id"] == speaker]))
        for r in records:
            details.append(dict(variant=name, **{k: json.dumps(v) if isinstance(v, list) else v
                                               for k, v in r.items()}))
    table("summary.csv", summaries)
    table("recordings.csv", details)
    table("candidates.csv", audit)
    save(OUT / "fold_models.json", models)
    # This refit is for future audio only. Its training scores are never reported.
    final = calibrated(rows, FULL)
    final.update(signature=signature(), manifest_sha256=manifest, sample_rate=16000,
                 training_recordings=len(rows), calibration_tolerance_s=TOL)
    save(OUT / "model.json", final)
    print(f"开发集分组评估已保存到 {OUT}。单文件检测模型已用全部 {len(rows)} 条重新拟合。")


def predict(audio, output):
    if output.exists() or output.suffix.lower() != ".json":
        raise ValueError("请用 --output 指定尚不存在的 .json 文件，避免覆盖已有结果")
    model = read(OUT / "model.json")
    if model["signature"] != signature() or model["fields"] != list(FULL):
        raise ValueError("特征版本与模型不一致，请先运行 evaluate")
    y, rate, channel = read_audio(audio)
    result = detect(y, rate, model)
    result.update(input_file=str(audio), original_rate=rate, channel_index=channel,
                  duration_s=len(y)/rate, analysis_rate=16000)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print("发现可疑编辑痕迹" if result["alarm"] else "未发现达到阈值的剪接痕迹")
    print(f"候选点 {len(result['candidates'])}，其中 C50 可用 {result['c50_available_count']}，"
          f"判定阈值 {model['threshold']:.3f}")
    for p in result["alarms"]:
        reasons = [k for k, v in sorted(p["contributions"].items(), key=lambda kv: -kv[1]) if v > 0]
        print(f"{p['time_s']:.4f} 秒，得分 {p['score']:.3f}，主要正向贡献 {', '.join(reasons[:3])}")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("evaluate", "predict"), nargs="?", default="evaluate")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "evaluate":
        if args.audio or args.output:
            parser.error("--audio 和 --output 仅用于 predict")
        evaluate()
    else:
        if not args.audio:
            parser.error("请用 --audio 指定录音")
        predict(args.audio, args.output or OUT / (args.audio.stem + "_prediction.json"))


if __name__ == "__main__":
    main()
