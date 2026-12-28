"""Recompute file and boundary metrics from aligned per-recording predictions."""
import csv
import hashlib
import json

from sklearn.metrics import roc_auc_score

from detection_metrics import match_points, summarize
from run_g import ROOT, read_split


BASE = ROOT / "results"
SPLITS = BASE / "splits_v1"
TOL = .05


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def manifests():
    groups, owners = {}, {}
    for split, size in (("train", 54), ("test", 18), ("validation", 18)):
        rows = read_split(SPLITS, split)
        if len(rows) != size:
            raise ValueError(f"{split} 应为 {size} 条录音")
        for r in rows:
            for field in ("sample_id", "source_group_id", "pcm_sha256"):
                if owners.setdefault((field, r[field]), split) != split:
                    raise ValueError(f"数据集重叠 {field} {r['sample_id']}")
        groups[split] = rows
    return groups


def csv_records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aligned(rows, predictions, name):
    lookup = {p["sample_id"]: p for p in predictions}
    if len(lookup) != len(predictions) or set(lookup) != {r["sample_id"] for r in rows}:
        raise ValueError(f"{name} 预测 ID 缺失、重复或与清单不符")
    result = []
    for row in rows:
        sid = row["sample_id"]
        p = lookup[sid]
        truth = json.loads(row["splice_times"])
        original = p["truth_times"]
        if truth != (json.loads(original) if isinstance(original, str) else original):
            raise ValueError(f"{name} {sid} 标注不一致")
        times = p["review_times_s"] if name == "WBD" else p["predicted_times"]
        if isinstance(times, str):
            times = json.loads(times)
        alarm = p["alarm"] if name == "WBD" else bool(times)
        matches = match_points(truth, times, TOL)
        result.append(dict(scheme=name, split=row["split"], sample_id=sid,
                           speaker=row["speaker_id"], method=row["method"],
                           sample_type=row["sample_type"], natural_event=row["natural_event"],
                           duration_s=float(row["duration_s"]), score=p.get("score", ""),
                           outcome=("T" if alarm == bool(truth) else "F") + ("P" if alarm else "N"),
                           truth_times=truth, predicted_times=times, matches=matches,
                           missed=len(truth)-len(matches), extra=len(times)-len(matches)))
    return result


def stats(group, name, records):
    tp, fp, fn, tn = [sum(r["outcome"] == key for r in records) for key in ("TP", "FP", "FN", "TN")]
    labels = [bool(r["truth_times"]) for r in records]
    auc = roc_auc_score(labels, [r["score"] for r in records]) if name == "WBD" else None
    points = summarize(records)
    return dict(group=group, scheme=name, files=len(records), tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=(tp+tn)/len(records), precision=tp/max(1,tp+fp), recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn), fpr=fp/(fp+tn), auc=auc,
                supported=sum(bool(r["matches"]) for r in records),
                complete=sum(bool(r["truth_times"]) and not r["missed"] and not r["extra"]
                             for r in records),
                **{k: v for k, v in points.items() if k.startswith("point_") or k == "matched_point_mae_s"})


def compare(out):
    sets = manifests()
    settings = read(BASE / "wbd_validation_v1/settings.json")
    by_scheme = {"WBD": {}}
    for split, rows in sets.items():
        stage = "train54" if split == "train" else split
        source = out if split == "train" else BASE / f"wbd_{stage}_v1"
        report = read(source / f"WBD_{stage}.json")
        if (report["stage"] != stage or report["frame_step_s"] != .02 or report["merge_s"] != .2
                or any(report[k] != settings[k] for k in ("scheme", "signature", "threshold"))):
            raise ValueError(f"{stage} 的 WBD 模型或阈值不一致，不能合并")
        by_scheme["WBD"][split] = aligned(rows, report["records"], "WBD")

    frozen = BASE / "frozen_train54_v1"
    if (frozen / "recordings.csv").exists():
        if read(frozen / "frozen.json")["train_sha256"] != hashlib.sha256((SPLITS / "train.csv").read_bytes()).hexdigest():
            raise ValueError("冻结对比结果的训练清单已变化")
        old = csv_records(frozen / "recordings.csv")
        for name in ("G4", "J", "G", "G2", "G3", "G5", "H", "I"):
            preds = [p for p in old if p["scheme"] == name]
            if preds:
                by_scheme[name] = {"train": aligned(sets["train"], preds, name)}
    unified = BASE / "unified_v2/recordings.csv"
    if unified.exists():
        preds = [p for p in csv_records(unified) if p["variant"] == "unified"]
        by_scheme["Unified_V2_LOSO"] = {"train": aligned(sets["train"], preds, "Unified_V2_LOSO")}
    for name in ("G4", "J"):
        for split in ("validation", "test"):
            path = BASE / f"{name.lower()}_{split}_v1" / f"{name}_{split}.json"
            if path.exists():
                by_scheme.setdefault(name, {})[split] = aligned(sets[split], read(path)["records"], name)

    summary, detail, speakers = [], [], []
    groups = {"train54": ["train"], "test18": ["test"], "noncal72": ["train", "test"],
              "validation18": ["validation"], "all90": list(sets)}
    print("固定 WBD 阈值", settings["threshold"], "定位 ±50 ms。Unified_V2_LOSO 为按说话人留出预测。")
    for group, splits in groups.items():
        print("\n", group, "（含校准数据，仅描述）" if "validation" in splits else "")
        for name, parts in by_scheme.items():
            if not all(s in parts for s in splits):
                continue
            records = [r for s in splits for r in parts[s]]
            m = stats(group, name, records)
            summary.append(m)
            for speaker in sorted({r["speaker"] for r in records}):
                subset = [r for r in records if r["speaker"] == speaker]
                speakers.append(dict(speaker=speaker, **stats(group, name, subset)))
            print(f"{name:16} 录音 F1={m['f1']:.3f} 召回={m['recall']:.3f} 误报率={m['fpr']:.3f} "
                  f"FP={m['fp']} FN={m['fn']} 定位 F1={m['point_f1']:.3f} "
                  f"TP/FP/FN={m['point_tp']}/{m['point_fp']}/{m['point_fn']}")
    for parts in by_scheme.values():
        for records in parts.values():
            detail.extend({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()}
                          for r in records)
    export(out / "summary.csv", summary)
    export(out / "by_speaker.csv", speakers)
    export(out / "recordings.csv", detail)
    print("汇总目录", out)
