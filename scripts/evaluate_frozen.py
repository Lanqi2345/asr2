"""Evaluate frozen G–J detectors on the original 54-record train split."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from detection_metrics import summarize
from features_hi import analyze, backend
from features_j import combine, join, signature
from run_g import ROOT, evaluate, read_audio, read_split, write_json
from run_hi import file_scores, settings
from ui_detectors import G_SCANS, settings_path


SPLITS = ROOT / "results/splits_v1"
OUT = ROOT / "results/frozen_train54_v1"
# Pin the complete calibration files, including merge distances and J's two gates.
LOCK = {
    "G":  "D6F4BD301F108D88E8E0671C6138309C9559CD76E5168A9FBA55F6DC7632CF8E",
    "G2": "621AD9CA16131A2FBA1AFAF4821A1534464E1F428F55FA1A5ACD6B095CFF9F9B",
    "G3": "F1E610FC25E8BD2DE1A162A68493E6DBCD8150C3187DFFEAF8D5995EA0BD4C2B",
    "G4": "E40B96CA8B44FC7F97B76CEF29F268DC77251A1AE52ACCA9DC021072061984D5",
    "G5": "D9A0280635CAFBC7D089BE4748EBB408A4EC08AAED8694AEC2719B91D34FE63F",
    "H":  "8D4796126638633289A895B871451FD3F339E8BA703E544B2BB6C446D2635AC5",
    "I":  "EA19925CE30677CBF2EEE10994DC9273E7E3CE39CCB32F9A445A1F888639C668",
    "J":  "31A6DBD4B1AADF2E848D0D5192841244047DB6F4C821F3ADCFEB6EDE66315C21",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_settings():
    configs = {}
    chain = ""
    for name, expected in LOCK.items():
        path = settings_path(name)
        if digest(path).upper() != expected:
            raise ValueError(f"{name} 参数文件已变化，停止评估 {path}")
        if name in ("H", "I"):
            cfg = settings(name, path)
        else:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            if name == "J":
                if (signature() != cfg["signature"] or
                        cfg["merge_s"] != configs["G4"]["merge_s"] or
                        cfg["g5_merge_s"] != configs["G5"]["merge_s"] or
                        cfg["g4_threshold"] != configs["G4"]["threshold"]):
                    raise ValueError("J 与当前特征代码或 G4/G5 配置不匹配")
                cfg["threshold"] = 1.0  # Normalized decision margin from combine().
            else:
                part = digest(Path(__file__).with_name(f"features_{name.lower()}.py"))
                chain = hashlib.sha256((chain + part).encode()).hexdigest() if chain else part
                if chain != cfg["feature_sha256"]:
                    raise ValueError(f"{name} 特征代码与校准版本不一致")
        configs[name] = cfg
    return configs


def checked_rows(configs):
    rows = read_split(SPLITS, "train")
    if len(rows) != 54:
        raise ValueError("train.csv 应包含 54 条录音")
    others = read_split(SPLITS, "validation") + read_split(SPLITS, "test")
    for key in ("sample_id", "source_group_id", "pcm_sha256"):
        excluded = {r[key] for r in others}
        for cfg in configs.values():
            excluded.update(cfg["validation_keys"].get(key, []))
        if excluded.intersection(r[key] for r in rows):
            raise ValueError(f"与验证或测试数据重叠 {key}")
    for row in rows:
        if bool(json.loads(row["splice_times"])) != bool(int(row["is_spliced"])):
            raise ValueError(f"剪接标签与时间不一致 {row['sample_id']}")
    return rows


def infer(name, cfg, y, rate, scans):
    if name == "J":
        points = join(scans["G4"]["candidates"], scans["G5"]["candidates"])
        return list(combine(points, cfg))
    if name in ("H", "I"):
        return analyze(y, rate, name, cfg["merge_s"])[0]
    result = G_SCANS[name](y, rate, cfg["merge_s"])
    return result[0] if isinstance(result, tuple) else result


def save(path, value):
    temp = path.with_suffix(".tmp")
    write_json(temp, value)
    temp.replace(path)


def collect(rows, configs):
    # Checkpoint each successful detector independently. A failed model is
    # retried on the next invocation, never interpreted as a clean recording.
    unavailable = {}
    errors = []
    for index, row in enumerate(rows, 1):
        sid = row["sample_id"]
        y, rate, _ = read_audio(ROOT / row["file_path"])
        pcm = np.rint(y * 32768).astype("<i2").tobytes()
        if rate != 16000 or hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
            raise ValueError(f"音频与清单不符 {sid}")
        path = OUT / "candidates" / f"{sid}.json"
        scans = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        print(f"[{index:02d}/54] {sid} 已缓存 {len(scans)}/8", flush=True)
        for name, cfg in configs.items():
            if name in scans:
                continue
            try:
                if name in ("H", "I") and name not in unavailable:
                    try:
                        backend(name)
                    except Exception as exc:
                        unavailable[name] = str(exc) or repr(exc)
                if name in unavailable:
                    raise RuntimeError(unavailable[name])
                points = infer(name, cfg, y, rate, scans)
                if any(not np.isfinite([p["time_s"], p["score"]]).all() for p in points):
                    raise ValueError("候选时间或分数无效")
            except Exception as exc:
                errors.append(dict(sample_id=sid, scheme=name, error=str(exc) or repr(exc)))
                print(f"  {name} 失败 {exc}", flush=True)
                continue
            scans[name] = dict(duration_s=len(y) / rate, candidates=points)
            save(path, scans)
    save(OUT / "errors.json", errors)
    return {item["scheme"] for item in errors}


def table(filename, data):
    if not data:
        return
    with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def report(rows, configs, failed):
    summary, details, localization = [], [], []
    for name, cfg in configs.items():
        if name in failed:
            continue
        scans = {}
        for row in rows:
            sid = row["sample_id"]
            path = OUT / "candidates" / f"{sid}.json"
            scans[sid] = json.loads(path.read_text(encoding="utf-8"))[name]
        for ms in (20, 50, 100, 200, 500):
            records = evaluate(rows, scans, cfg["threshold"], ms / 1000)
            localization.append(dict(scheme=name, tolerance_ms=ms, **summarize(records)))
        # Presence of any alarm determines file decisions, independent of matching.
        truth = np.array([bool(r["truth_times"]) for r in records])
        alarms = np.array([bool(r["predicted_times"]) for r in records])
        scores = file_scores(truth, alarms)
        scores["specificity"] = 1 - scores["fpr"]
        scores["balanced_accuracy"] = (scores["recall"] + scores["specificity"]) / 2
        for kind in ("normal", "natural_events"):
            subset = [r for r in records if r["sample_type"] == kind]
            scores[kind + "_fp"] = sum(bool(r["predicted_times"]) for r in subset)
            scores[kind + "_count"] = len(subset)
        summary.append(dict(scheme=name, recordings=len(rows), threshold=cfg["threshold"], **scores))
        for row, r, label, alarm in zip(rows, records, truth, alarms):
            outcome = ("TP" if alarm else "FN") if label else ("FP" if alarm else "TN")
            details.append(dict(scheme=name, sample_id=r["sample_id"], outcome=outcome,
                                source_group_id=row["source_group_id"], sample_type=r["sample_type"],
                                method=r["method"], natural_event=r["natural_event"],
                                truth_times=json.dumps(r["truth_times"]),
                                predicted_times=json.dumps(r["predicted_times"])))
        print(f"{name:2} 录音级 F1={scores['f1']:.3f} 召回={scores['recall']:.3f} "
              f"误报率={scores['fpr']:.3f} FP={scores['fp']} FN={scores['fn']}")
    table("summary.csv", summary)
    table("recordings.csv", details)
    table("localization.csv", localization)


def main():
    configs = frozen_settings()
    rows = checked_rows(configs)
    snapshot = dict(split="train", train_sha256=digest(SPLITS / "train.csv"),
                    settings_sha256=LOCK, settings=configs)
    lock = OUT / "frozen.json"
    if lock.exists():
        if json.loads(lock.read_text(encoding="utf-8")) != snapshot:
            raise ValueError("清单或配置与缓存不一致，停止续跑")
    elif OUT.exists() and any(OUT.iterdir()):
        raise ValueError(f"目录中已有未知结果 {OUT}")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        save(lock, snapshot)
    (OUT / "candidates").mkdir(exist_ok=True)
    failed = collect(rows, configs)
    report(rows, configs, failed)
    if failed:
        raise SystemExit(f"{sorted(failed)} 未完成，未计入汇总。请检查 {OUT / 'errors.json'} 后重试。")
    print(f"完成 8 × 54 项评估，录音级汇总 {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
