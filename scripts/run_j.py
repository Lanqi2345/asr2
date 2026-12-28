"""Compare cached feature rankings and calibrate J. Test uses frozen settings."""
import argparse
import csv
import json
from pathlib import Path

from detection_metrics import match_points
from features_j import combine, join, nearest, signature
from features_g4 import scan_g4
from features_g5 import scan_g5
from run_g import ROOT, read_split, scan, evaluate, metrics, write_json, localization_report


RESULTS = ROOT / "results"
TOL = .05


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def assess(rows, points, cfg):
    scans = {sid: dict(s, candidates=list(combine(s["candidates"], cfg))) for sid, s in points.items()}
    records = evaluate(rows, scans, 1., TOL)
    report = metrics(records)
    return scans, records, report


def validation(rows, keys):
    cached = {}
    configs = {}
    for scheme in ("g4", "g5", "h", "i"):
        folder = RESULTS / f"{scheme}_validation_v1"
        cfg = read(folder / "settings.json")
        if cfg["scheme"].lower() != scheme or cfg["validation_keys"] != keys:
            raise ValueError(f"{scheme} 的验证集或配置与当前清单不一致")
        cached[scheme] = read(folder / "candidates.json")
        configs[scheme] = cfg
    # Same cumulative source digest used by run_g.py. Never calibrate from stale scans.
    import hashlib
    digest = ""
    for suffix in ("g", "g2", "g3", "g4", "g5"):
        part = hashlib.sha256(Path(__file__).with_name(f"features_{suffix}.py").read_bytes()).hexdigest()
        digest = hashlib.sha256((digest+part).encode()).hexdigest() if digest else part
        if suffix in configs and configs[suffix]["feature_sha256"] != digest:
            raise ValueError(f"{suffix} 候选缓存与当前算法不一致")
    cfg = dict(scheme="J", signature=signature(), validation_keys=keys,
               g4_threshold=configs["g4"]["threshold"], merge_s=configs["g4"]["merge_s"],
               g5_merge_s=configs["g5"]["merge_s"], joint_threshold=None)
    if cfg["g4_threshold"] <= 0:
        raise ValueError("G4 阈值必须大于零")
    scans, weak = {}, []
    for row in rows:
        sid = row["sample_id"]
        a, b, h, i = [cached[k][sid] for k in ("g4", "g5", "h", "i")]
        if any(abs(s["duration_s"]-float(row["duration_s"])) > .001 for s in (a,b,h,i)):
            raise ValueError(f"{sid} 缓存时长不一致")
        points = join(a["candidates"], b["candidates"])
        scans[sid] = dict(a, candidates=points)
        contexts = {"H": nearest(h["candidates"], .25), "I": nearest(i["candidates"], .5)}
        for p in points:
            if p["g4_score"] >= cfg["g4_threshold"]:
                continue
            item = dict(sample_id=sid, time_s=p["time_s"])
            for key in ("g4_score", "multiscale_isolation", "lpc_ratio", "energy_fraction", "joint_score"):
                item[key] = p[key]
            for k, lookup in contexts.items():
                q = lookup(p["time_s"])
                item[k] = q["score"] if q else 0.
            weak.append(item)
    base = evaluate(rows, scans, cfg["g4_threshold"], TOL)
    baseline = metrics(base)["overall"]
    # Diagnostics only. Compare equal review budgets; unmatched truth counts at most once.
    truth = {r["sample_id"]: [t for t in r["truth_times"] if t not in
             {m["truth_s"] for m in r["matches"]}] for r in base}
    ranking = {}
    for feature in ("g4_score", "multiscale_isolation", "lpc_ratio", "energy_fraction", "H", "I", "joint_score"):
        ordered = sorted(weak, key=lambda p: -p[feature])
        ranking[feature] = {}
        for n in (3, 10, 30):
            chosen = ordered[:n]
            count = sum(len(match_points(ts, [p["time_s"] for p in chosen if p["sample_id"] == sid], TOL))
                        for sid, ts in truth.items())
            ranking[feature][n] = count
    # Choose the highest threshold with maximal extra hits and no extra validation FP.
    best = baseline["point_tp"]
    for t in sorted({p["joint_score"] for p in weak if p["joint_score"] > 0}, reverse=True):
        trial = dict(cfg, joint_threshold=t)
        _, _, report = assess(rows, scans, trial)
        overall = report["overall"]
        if overall["point_fp"] > baseline["point_fp"]:
            break
        if overall["point_tp"] > best:
            best, cfg = overall["point_tp"], trial
    return scans, cfg, weak, dict(g4=baseline, extra_hits_at_review_budget=ranking)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"), default="validation", nargs="?")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--settings", type=Path, default=RESULTS / "j_validation_v1/settings.json")
    args = parser.parse_args()
    out = args.output_dir or RESULTS / f"j_{args.stage}_v1"
    if out.exists():
        parser.error("结果已存在，请指定新的 --output-dir")
    rows = read_split(RESULTS / "splits_v1", args.stage)
    keys = {k: sorted({r[k] for r in rows}) for k in ("source_group_id", "pcm_sha256")}
    if args.stage == "validation":
        points, cfg, weak, analysis = validation(rows, keys)
    else:
        cfg = read(args.settings)
        if cfg["scheme"] != "J" or any(set(keys[k]) & set(cfg["validation_keys"][k]) for k in keys):
            parser.error("检查 J 配置和数据划分")
        points = {}
        for row in rows:
            path = ROOT / row["file_path"]
            a = scan(path, cfg["merge_s"], row["pcm_sha256"], scan_g4)
            b = scan(path, cfg["g5_merge_s"], row["pcm_sha256"], scan_g5)
            points[row["sample_id"]] = dict(a, candidates=join(a["candidates"], b["candidates"]))
    scans, records, report = assess(rows, points, cfg)
    out.mkdir(parents=True)
    if args.stage == "validation":
        write_json(out / "settings.json", cfg)
        write_json(out / "feature_analysis.json", analysis)
        print("各特征优先复核前 3 / 10 / 30 个弱候选时补回的点数", analysis["extra_hits_at_review_budget"])
        if weak:
            with (out / "review.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(weak[0]))
                writer.writeheader()
                writer.writerows(sorted(weak, key=lambda p: -p["joint_score"]))
    write_json(out / "candidates.json", scans)
    write_json(out / f"J_{args.stage}.json", dict(metrics=report, records=records, settings=cfg))
    localization_report(records, out)
    print("J", report["overall"], out)


if __name__ == "__main__":
    main()
