"""Local H/I inference and recording-level validation with frozen test settings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from features_hi import analyze, DEFAULTS, MODELS
from run_g import ROOT, read_split, read_audio, write_json, evaluate, metrics


def signature():
    return hashlib.sha256(Path(__file__).with_name("features_hi.py").read_bytes()).hexdigest()


def settings(scheme, path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    # Only the I loader changed between these two revisions.
    current = signature()
    compatible_h = (scheme == "H" and
                    cfg["feature_sha256"] == "98dcf425a433a14853a01a271ea4540ea9450042dcab7260dfd872e3b271713c" and
                    current == "8f519fec3359d9ebc0a0516443757cd5ee238eecd5f29f4354e093a1844ca12e")
    if (cfg["scheme"] != scheme or (cfg["feature_sha256"] != current and not compatible_h)
            or cfg["model"] != MODELS[scheme] or not 0 <= cfg["threshold"] <= 1
            or not 0 < cfg["merge_s"] < float("inf")):
        raise ValueError(f"{scheme} 校准参数与检测代码不匹配，请重新验证。")
    return cfg


def file_scores(labels, alarms):
    tp = int(np.sum(labels & alarms))
    fp = int(np.sum(~labels & alarms))
    fn = int(np.sum(labels & ~alarms))
    tn = int(np.sum(~labels & ~alarms))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(labels),
                recall=tp/max(1, tp+fn), precision=tp/max(1, tp+fp),
                f1=2*tp/max(1, 2*tp+fp+fn), fpr=fp/max(1, fp+tn))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheme", choices=MODELS)
    parser.add_argument("stage", choices=("predict", "validation", "test"))
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    scheme, stage = args.scheme, args.stage
    out = args.output_dir or ROOT / "results" / f"{scheme.lower()}_{stage}_v1"
    if out.exists():
        parser.error("输出已存在，请用 --output-dir 指定新目录。")
    threshold, merge = DEFAULTS[scheme]
    path = args.settings or ROOT / "results" / f"{scheme.lower()}_validation_v1/settings.json"
    if stage == "validation" and args.settings:
        parser.error("验证时自动选择阈值。")
    if stage != "validation" and (args.settings or stage == "test" or path.exists()):
        cfg = settings(scheme, path)
        threshold, merge = cfg["threshold"], cfg["merge_s"]
    if stage == "predict":
        if not args.audio:
            parser.error("请提供 --audio 文件路径")
        y, rate, channel = read_audio(args.audio)
        candidates, curve = analyze(y, rate, scheme, merge)
        peaks = [p for p in candidates if p["score"] >= threshold]
        out.mkdir(parents=True)
        write_json(out / "predictions.json", dict(model=MODELS[scheme], threshold=threshold,
                   channel_index=channel, peaks=peaks, curve=curve, candidates=candidates))
        print("可疑区域（秒）", [p["review_region_s"] for p in peaks], out)
        return
    if args.audio:
        parser.error("--audio 仅用于 predict")
    rows = read_split(ROOT / "results/splits_v1", stage)
    keys = {k: sorted({r[k] for r in rows}) for k in ("source_group_id", "pcm_sha256")}
    if stage == "test" and any(set(keys[k]).intersection(cfg["validation_keys"][k]) for k in keys):
        parser.error("验证集与测试集存在重叠。")
    scans = {}
    for row in rows:
        sid = row["sample_id"]
        y, rate, _ = read_audio(ROOT / row["file_path"])
        if rate != 16000 or hashlib.sha256(np.rint(y*32768).astype("<i2").tobytes()).hexdigest() != row["pcm_sha256"]:
            raise ValueError(f"音频与清单不一致 {sid}")
        try:
            points, curve = analyze(y, rate, scheme, merge)
        except ValueError as error:
            raise ValueError(f"{sid} 无法评估，未写入不完整结果。{error}") from error
        scans[sid] = dict(duration_s=len(y)/rate, candidates=points, curve=curve)
        print(scheme, sid, flush=True)
    labels = np.array([bool(json.loads(r["splice_times"])) for r in rows])
    scores = np.array([max((p["score"] for p in s["candidates"]), default=-1.) for s in scans.values()])
    if stage == "validation":
        # One vote per recording. Include the option to reject all peaks.
        trials = sorted({1., *(float(s) for s in scores if s >= 0)})
        def objective(t):
            m = file_scores(labels, scores >= t)
            return m["recall"] - m["fpr"], m["f1"], -m["fpr"], t
        threshold = max(trials, key=objective)
    result = file_scores(labels, scores >= threshold)
    records = evaluate(rows, scans, threshold, .5)
    out.mkdir(parents=True)
    if stage == "validation":
        write_json(out / "settings.json", dict(scheme=scheme, model=MODELS[scheme], threshold=threshold,
                   merge_s=merge, feature_sha256=signature(), threshold_source="file_balanced_accuracy",
                   validation_keys=keys))
    write_json(out / "candidates.json", scans)
    write_json(out / f"{scheme}_{stage}.json", dict(records=records, metrics=metrics(records),
               file_metrics=result, threshold=threshold, tolerance_s=.5))
    print(f"{scheme} {stage} threshold={threshold:.6g} 录音级指标", result)
    print("区域中心 ±500 ms", metrics(records)["overall"], out)


if __name__ == "__main__":
    main()
