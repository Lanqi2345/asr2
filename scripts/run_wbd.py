"""Standalone Waveform Boundary Detection trial. No training or UI changes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from detection_metrics import detect, match_points
from features_wbd import analyze, load_model
from audio_io import ROOT, read_audio, read_split, write_json


def metrics(labels, scores, threshold):
    alarm = scores >= threshold
    tp, fp = int(sum(alarm & labels)), int(sum(alarm & ~labels))
    fn, tn = int(sum(~alarm & labels)), int(sum(~alarm & ~labels))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(labels),
                recall=tp/(tp+fn), fpr=fp/(fp+tn), precision=tp/max(1, tp+fp),
                f1=2*tp/(2*tp+fp+fn))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validation", "test", "predict", "legacy-predict", "check", "train54", "summary"])
    parser.add_argument("--weights", type=Path, default=ROOT / "models/wbd")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--settings", type=Path)
    args = parser.parse_args()
    stage = args.stage
    if stage == "predict":
        from ui_detectors import WBD, run_system
        if not args.audio:
            parser.error("请用 --audio 指定录音")
        if args.settings or args.weights != ROOT / "models/wbd" or args.device:
            parser.error("predict 使用系统配置，自定义旧实验请用 legacy-predict")
        out = args.output_dir or ROOT / "results/wbd_predict_v1"
        if out.exists():
            parser.error(f"{out} 已存在，请用 --output-dir 指定新目录")
        y, rate, _ = read_audio(args.audio)
        result = run_system(WBD, y, rate)
        out.mkdir(parents=True)
        write_json(out / "WBD_predict.json", result)
        print("WBD", result["risk"], "辅助定位", [p["t"] for p in result["points"]])
        return
    if stage == "legacy-predict":
        stage = "predict"
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if (stage == "predict") != bool(args.audio):
        parser.error("仅 predict 需要 --audio 文件路径")
    if args.settings and stage not in ("test", "predict"):
        parser.error("--settings 仅适用于 test 和 predict")
    if stage in ("train54", "summary"):
        from summarize_wbd import compare, manifests
        out = args.output_dir or ROOT / "results/wbd_train54_v1"
        report_path = out / "WBD_train54.json"
        if stage == "summary" or report_path.exists():
            compare(out)
            return
        rows54 = manifests()["train"]
    else:
        out = args.output_dir or ROOT / "results" / f"wbd_{stage}_v1"
    settings = args.settings or ROOT / "results/wbd_validation_v1/settings.json"
    if stage not in ("check", "train54") and out.exists():
        parser.error(f"{out} 已存在，请用 --output-dir 指定新目录")
    if stage in ("test", "predict", "train54") and not settings.is_file():
        parser.error("请先运行 validation，再使用其 settings.json")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请使用 --device cpu")
    model, signature = load_model(args.weights, args.device)
    if stage == "check":
        analyze(model, np.zeros(20800), 16000)
        print("权重严格加载成功，模拟输入输出维度正常。设备", args.device)
        return

    rows = (rows54 if stage == "train54" else
            [dict(sample_id=args.audio.stem, file_path=str(args.audio.resolve()))]
            if args.audio else read_split(ROOT / "results/splits_v1", stage))
    if stage != "validation":
        cfg = json.loads(settings.read_text(encoding="utf-8"))
        if cfg["scheme"] != "WBD" or cfg["signature"] != signature:
            parser.error("权重或推理代码与验证时不一致，请重新校准")
        threshold = float(cfg["threshold"])
        if stage in ("test", "train54") and any(r[k] in cfg["validation_keys"][k]
                                   for r in rows for k in ("source_group_id", "pcm_sha256")):
            parser.error("测试集与验证集有重叠")
    if stage == "train54":
        cache = out / "cache" / signature / args.device
        cache.mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(rows, 1):
        sid = row["sample_id"]
        y, rate, channel = read_audio(ROOT / row["file_path"])
        if stage != "predict":
            pcm = np.rint(y * 32768).astype("<i2").tobytes()
            if rate != 16000 or hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
                raise ValueError(f"音频与清单不一致 {sid}")
        cached = cache / (row["pcm_sha256"] + ".json") if stage == "train54" else None
        if cached and cached.is_file():
            data = json.loads(cached.read_text(encoding="utf-8"))
            score, curve = data["score"], np.asarray(data["curve"])
        else:
            score, curve = analyze(model, y, rate)
            if cached:
                temp = cached.with_suffix(".tmp")
                write_json(temp, dict(score=score, curve=curve.tolist()))
                temp.replace(cached)
        records.append(dict(sample_id=sid, score=score, channel_index=channel,
                            duration_s=len(y)/rate, frame_scores=curve.tolist()))
        print(f"[{i}/{len(rows)}] {sid} 录音分数 {score:.6f}", flush=True)

    scores = np.array([r["score"] for r in records])
    if stage != "predict":
        labels = np.array([bool(json.loads(r["splice_times"])) for r in rows])
        if len(np.unique(labels)) != 2:
            parser.error("评估需要同时包含原始和编辑录音")
    if stage == "validation":
        def objective(t):
            m = metrics(labels, scores, t)
            return round(m["recall"] - m["fpr"], 12), -m["fpr"], t

        # Include 'no alarm' when no threshold beats chance.
        threshold = float(max([*scores, np.nextafter(scores.max(), np.inf)], key=objective))
        cfg = dict(scheme="WBD", signature=signature, threshold=threshold,
                   objective="balanced_accuracy_then_lower_fpr",
                   validation_keys={k: sorted({r[k] for r in rows})
                                    for k in ("source_group_id", "pcm_sha256")})
    report = dict(scheme="WBD", stage=stage, threshold=threshold, signature=signature,
                  frame_step_s=.02, merge_s=.2, records=records)
    tp = fp = fn = 0
    for row, rec in zip(rows, records):
        rec["alarm"] = rec["score"] >= threshold
        curve = np.asarray(rec["frame_scores"])
        times = detect(np.arange(len(curve))*.02, curve, threshold, .2) if rec["alarm"] else []
        rec["review_times_s"] = times
        if stage == "predict":
            print("发现可疑边界" if rec["alarm"] else "未达到报警阈值",
                  "复核时间（秒）", [round(t, 3) for t in times])
        else:
            truth = json.loads(row["splice_times"])
            hits = match_points(truth, times, .05)
            rec.update(truth_times=truth, matches=hits)
            tp += len(hits)
            fp += len(times) - len(hits)
            fn += len(truth) - len(hits)
    if stage != "predict":
        m = metrics(labels, scores, threshold)
        m["auc"] = float(roc_auc_score(labels, scores))
        report.update(file_metrics=m, review_metrics=dict(tolerance_s=.05, tp=tp, fp=fp, fn=fn))
        print(f"WBD {stage} threshold={threshold:.8g} 录音级指标", m)
        print(f"辅助定位 ±50 ms TP={tp} FP={fp} FN={fn}")
        if not any(scores >= threshold):
            print("当前阈值没有触发报警，请勿将此结果用于实际判断。")
    out.mkdir(parents=True, exist_ok=stage == "train54")
    if stage == "train54":
        temp = report_path.with_suffix(".tmp")
        write_json(temp, report)
        temp.replace(report_path)
        compare(out)
        return
    write_json(out / f"WBD_{stage}.json", report)
    if stage == "validation":
        write_json(out / "settings.json", cfg)
    print("结果目录", out)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"WBD 试用失败：{exc}") from exc
