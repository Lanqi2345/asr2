"""Fit Unified V2 on ADD 2023 Track 2 and compare frozen models on common audio."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np

from detection_metrics import match_points, summarize
from features_unified import FULL, extract, score
from prepare_add import DATA
from run_g import ROOT, read_audio, read_split
from run_hi import file_scores
from run_unified import OUT, RESULTS, SPLITS, TOL, fit, read, save, signature


def parse(line):
    # WBD convention: T is genuine, F is edited. Only internal transitions are cuts.
    fields = line.split()
    if len(fields) not in (2, 3):
        raise ValueError("预期 ID 起点-终点-T/起点-终点-F [录音标签]")
    sid = Path(fields[0]).stem
    end, last, truth, edited = 0., None, [], False
    for segment in fields[1].split("/"):
        a, b, tag = segment.split("-")
        a, b = float(a), float(b)
        if not (math.isfinite(b) and 0 <= a < b and abs(a-end) <= .001 and tag in ("T", "F")):
            raise ValueError(f"区间不连续或标签无效 {segment}")
        if last and tag != last:
            truth.append(a)
        end, last = b, tag
        edited |= tag == "F"
    if len(fields) == 3 and fields[2] != str(int(not edited)):
        raise ValueError("录音标签与区间冲突，预期正常为 1、编辑为 0")
    return dict(sample_id=sid, truth=truth, edited=edited, end=end)


def manifest(split, labels=None):
    if split == "local":
        return [dict(sample_id=r["sample_id"], path=ROOT / r["file_path"],
                     truth=json.loads(r["splice_times"]), edited=bool(json.loads(r["splice_times"])),
                     end=float(r["duration_s"]), expected=r["pcm_sha256"])
                for r in read_split(SPLITS, "test")]
    base = DATA / split
    audio = {}
    for path in base.rglob("*"):
        if path.suffix.lower() in (".wav", ".flac") and not path.name.startswith("._"):
            if path.stem in audio:
                raise ValueError(f"音频 ID 重复 {path.stem}")
            audio[path.stem] = path
    if not audio:
        raise ValueError(f"{base} 未找到音频，请先解压")
    if labels is None:
        files = [p for p in base.rglob("*.txt") if "label" in p.stem.lower() and not p.name.startswith("._")]
        if len(files) != 1:
            raise ValueError(f"{split} 有 {len(audio)} 条音频，无法唯一确定区间标注。"
                             f"用 --{split}-labels 指定真值文件。无标注不能评估。")
        labels = files[0]
    rows = []
    with labels.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = parse(line)
            except ValueError as exc:
                raise ValueError(f"{labels} 第 {number} 行 {exc}") from exc
            path = audio.pop(row["sample_id"], None)
            if path is None:
                raise ValueError(f"标注重复或找不到录音 {row['sample_id']}")
            rows.append(dict(row, path=path))
    if audio:
        raise ValueError(f"{split} 有 {len(audio)} 条音频缺少标注，例如 {next(iter(audio))}")
    print(split, "录音", len(rows), "编辑", sum(r["edited"] for r in rows),
          "内部边界", sum(len(r["truth"]) for r in rows))
    return rows


def collect(rows, split, limit, seed, used, code):
    cache = RESULTS / "add_features" / code
    cache.mkdir(exist_ok=True, parents=True)
    rng = random.Random(seed)
    rows.sort(key=lambda r: r["sample_id"])
    rng.shuffle(rows)
    selected, excluded = [], []
    counts = [0, 0]
    for r in rows:
        cls = int(r["edited"])
        if limit and counts[cls] >= limit:
            continue
        sid = r["sample_id"]
        y, rate, _ = read_audio(r["path"])
        duration = len(y) / rate
        pcm = hashlib.sha256(np.rint(y*32768).astype("<i2").tobytes()).hexdigest()
        if "expected" in r and (rate != 16000 or pcm != r["expected"]):
            raise ValueError(f"本地音频已变化 {sid}")
        if abs(duration - r["end"]) > .05 or any(t >= duration for t in r["truth"]):
            raise ValueError(f"{sid} 音频时长与标注不符")
        if rate < 8000 or not np.isfinite(y).all():
            raise ValueError(f"{sid} 无效音频")
        reason = ("短于2秒" if duration < 2 else "静音" if np.std(y) < 1e-7 else
                  "重复音频" if pcm in used else None)
        if reason:
            excluded.append(dict(sample_id=sid, reason=reason, edited=r["edited"]))
            continue
        used.add(pcm)
        path = cache / f"{rate}-{pcm}.json"
        if not path.exists():
            save(path, extract(y, rate))
        selected.append(dict(sample_id=sid, duration=duration, pcm=pcm, truth=r["truth"],
                             edited=r["edited"], points=read(path)))
        counts[cls] += 1
        if len(selected) % 10 == 0 or len(selected) == 1:
            print(split, "已选正常/编辑", counts, "排除", len(excluded), flush=True)
        if limit and min(counts) >= limit:
            break
    if min(counts) == 0:
        raise ValueError(f"{split} 可用样本缺少一类 {counts}")
    print(split, "实际正常/编辑", counts, "排除", len(excluded))
    return selected, excluded


def calibrate(rows, model):
    # Sweep descending scores. Only the affected file needs one-to-one rematching.
    events = sorted(((p["score"], i, p["time_s"]) for i, r in enumerate(rows)
                     for p in score(r["points"], model) if p["score"] > model["bias"]), reverse=True)
    cuts = sum(len(r["truth"]) for r in rows)
    positives = sum(r["edited"] for r in rows)
    times, hits = [[] for _ in rows], [0] * len(rows)
    flagged = supported = tp = false_files = 0
    best = None
    for n, (value, i, time) in enumerate(events, 1):
        r = rows[i]
        if not times[i]:
            flagged += 1
            false_files += not r["edited"]
        times[i].append(time)
        count = len(match_points(r["truth"], times[i], TOL))
        supported += int(count > 0) - int(hits[i] > 0)
        tp += count - hits[i]
        hits[i] = count
        if not tp or (n < len(events) and events[n][0] == value):
            continue
        a, b = 2*supported/(positives+flagged), 2*tp/(cuts+n)
        key = (2*a*b/(a+b), -false_files, tp-n, value)
        if best is None or key > best:
            best = key
    if best is None:
        raise ValueError("开发集没有高于基准分的命中点，无法校准。请检查标注或扩大样本。")
    model.update(threshold=best[-1], dev_objective=best[0])


def evaluate(rows, model, name):
    records = []
    for r in rows:
        times = [p["time_s"] for p in score(r["points"], model) if p["score"] >= model["threshold"]]
        records.append(dict(sample_id=r["sample_id"], duration_s=r["duration"], edited=r["edited"],
                            truth_times=r["truth"], predicted_times=times,
                            matches=match_points(r["truth"], times, TOL)))
    files = file_scores(np.array([r["edited"] for r in rows]),
                        np.array([bool(r["predicted_times"]) for r in records]))
    points = {k: v for k, v in summarize(records).items() if k.startswith("point_")}
    print(f"{name} 录音 F1={files['f1']:.3f} 召回={files['recall']:.3f} 误报率={files['fpr']:.3f}",
          "边界 ±50 ms", points)
    return dict(files=files, points=points, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "fit", "local", "test"])
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "unified_add_v1")
    parser.add_argument("--seed", type=int, default=2023)
    for split, size in (("train", 200), ("dev", 50), ("test", 100)):
        parser.add_argument(f"--{split}-labels", type=Path)
        parser.add_argument(f"--{split}-per-class", type=int, default=size, help="每类抽样上限，0 表示全量")
    args = parser.parse_args()
    if min(args.train_per_class, args.dev_per_class, args.test_per_class) < 0:
        parser.error("抽样数量不能为负")
    stage, out = args.stage, args.output_dir
    if stage in ("check", "fit"):
        train = manifest("train", args.train_labels)
        dev = manifest("dev", args.dev_labels)
        if stage == "check":
            if (DATA / "test").exists():
                manifest("test", args.test_labels)
            return
    code = signature()
    path = out / "model.json"
    out.mkdir(parents=True, exist_ok=True)
    if stage == "fit":
        if path.exists():
            parser.error("模型已存在，请指定新的 --output-dir")
        used = set()
        train, skipped_train = collect(train, "train", args.train_per_class, args.seed, used, code)
        # ADD timestamps in the WBD example have centisecond precision.
        model = fit(train, FULL, positive_s=.010)
        model.update(signature=code, dataset="ADD2023-T2", training_recordings=len(train),
                     positive_s=.010, sample_rate=16000, seed=args.seed, calibration_tolerance_s=TOL,
                     train_ids=[r["sample_id"] for r in train])
        print("训练候选正/负例", model["positives"], model["negatives"])
        del train
        dev, skipped_dev = collect(dev, "dev", args.dev_per_class, args.seed, used, code)
        calibrate(dev, model)
        model.update(used_pcm=sorted(used), dev_ids=[r["sample_id"] for r in dev])
        save(out / "dev.json", dict(result=evaluate(dev, model, "ADD 开发集（已调阈值）"),
                                    excluded_train=skipped_train, excluded_dev=skipped_dev))
        save(path, model)
        print("已冻结模型", path)
        return
    model = read(path)
    if model.get("dataset") != "ADD2023-T2" or model["signature"] != code or model["fields"] != list(FULL):
        parser.error("模型与特征代码不一致")
    dest = out / f"{stage}.json"
    if dest.exists():
        parser.error(f"已有评估结果 {dest}")
    rows = manifest(stage, args.test_labels)
    rows, skipped = collect(rows, stage, 0 if stage == "local" else args.test_per_class,
                            model["seed"], set(model["used_pcm"]), code)
    result = dict(split=stage, excluded=skipped, add=evaluate(rows, model, "ADD 训练"))
    old = OUT / "model.json"
    if old.exists() and read(old).get("signature") == code and read(old)["fields"] == list(FULL):
        result["baseline"] = evaluate(rows, read(old), "原 Unified V2")
    else:
        print("未找到特征版本一致的原模型，跳过基线")
    save(dest, result)
    print(dest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"ADD 评估未完成：{exc}") from exc
