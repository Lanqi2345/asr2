"""Paired ADD 2023 Track 2 evaluation. Never fit or tune on ADD."""
import argparse
import csv
import hashlib
import json
import random
import time

import study_features as study
import numpy as np
from audio_io import ROOT, read_audio, write_json
from detection_metrics import match_points
from features_unified import score
from ui_detectors import WBD, version, run

DATA = ROOT / "data/external/add2023"
WAV = DATA / "extracted/Track2/test/wav"
CACHE = ROOT / "results/add23_study_v1/cache"
OUT = ROOT / "results/add23_splice_v1"
GROUPS = ("real", "fake1", "fake2")
TOL = .0500000001


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def boundaries(line):
    segments = []
    for item in line.split("/"):
        a, b, k = item.split("-")
        a, b = float(a), float(b)
        if b < a or k not in ("T", "F") or (segments and segments[-1][1] != a):
            raise ValueError(line)
        if b > a:
            segments.append((a, b, k))
    return [b for (_, b, k), (_, _, h) in zip(segments, segments[1:]) if k != h]


def sample():
    rng = random.Random(2023)
    pools = {g: [] for g in GROUPS}
    with (DATA / "manifest.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if int(r["bytes"]) < 44 + 2 * 32000:
                continue
            if r["source_suffix"] == "wangtao":
                continue
            if r["official_real"] == "1":
                g = "real"
            elif r["source_suffix"] == "fake" and r["f_regions"] in ("1", "2"):
                g = "fake" + r["f_regions"]
            else:
                continue
            pools[g].append(dict(file=r["file_name"], group=g, segments=r["segments"],
                                 truth=boundaries(r["segments"])))
    for pool in pools.values():
        rng.shuffle(pool)
    return [pools[g].pop() for _ in range(400) for g in ("real", *GROUPS)]


def scan(rows, start, stride):
    import torch
    torch.set_num_threads(2)
    files = version(WBD)
    key = study.cache_key() + hashlib.sha256(str(files).encode()).hexdigest()
    folder = CACHE
    folder.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    for i in range(start, len(rows), stride):
        r = rows[i]
        path = WAV / r["file"]
        dest = folder / (path.stem + ".json")
        fingerprint = key + hashlib.sha256(path.read_bytes()).hexdigest()
        if dest.exists() and read(dest)["key"] == fingerprint:
            continue
        y, rate, _ = read_audio(path)
        if rate != 16000 or len(y) < 32000:
            raise ValueError(path)
        w = run(WBD, files, y, rate)
        points = study.extract(y, rate)
        if points:
            study.extend(y, points)
        tmp = dest.with_suffix(".tmp")
        write_json(tmp, dict(key=fingerprint, duration=len(y)/rate, points=points,
                             wbd=[p["t"] for p in w["points"]], curve=w["chart"]["scores"],
                             threshold=w["chart"]["threshold"]))
        tmp.replace(dest)
        print(i+1, r["file"], round(time.monotonic()-t, 1), "s", flush=True)


def models():
    import evaluate_features as ef
    from run_unified import fit
    base = read(ROOT / "results/unified_v2/model.json")
    if base["signature"] != study.signature() or base["fields"] != list(study.FULL):
        raise ValueError("Unified V2 特征版本不匹配")
    train = [r for r in ef.dataset(False) if r["split"] == "train"]
    with (study.OUT / "fits.csv").open(encoding="utf-8-sig") as f:
        saved = {r["variant"]: r for r in csv.DictReader(f) if r["fold"] == "transfer"}
    for name, fields in ef.variants():
        # Recover scaling from the original training data, verify saved coefficients.
        m = fit(train, fields)
        ref = saved[name]
        if (ref["fields"] != "|".join(fields) or not np.allclose(
                m["weights"]+[m["bias"]], json.loads(ref["weights"])+[float(ref["bias"])])):
            raise ValueError(name)
        m.update(weights=json.loads(ref["weights"]), bias=float(ref["bias"]),
                 threshold=float(ref["threshold"]))
        if name == "full":
            for k in ("weights", "bias", "threshold", "mean", "scale"):
                np.testing.assert_allclose(m[k], base[k], atol=1e-6)
            m = base
        yield name, m


def metrics(name, records, group="all"):
    from detection_metrics import file_scores, ratio
    from sklearn.metrics import roc_auc_score, average_precision_score
    subset = [r for r in records if group == "all" or r["group"] == group]
    labels = np.array([r["group"] != "real" for r in subset])
    alarms = np.array([r["alarm"] for r in subset])
    stats = file_scores(labels, alarms)
    if not labels.any():
        stats.update(recall=None, f1=None, precision=None)
    if labels.all():
        stats.update(fpr=None)
    values = [r["score"] if r["score"] is not None else -1e9 for r in subset]
    both = labels.any() and not labels.all()
    tp = sum(r["hits"] for r in subset)
    cuts = sum(len(r["truth"]) for r in subset)
    pred = sum(len(r["times"]) for r in subset)
    return dict(method=name, group=group, n=len(subset), **stats,
                auc=roc_auc_score(labels, values) if both else None,
                ap=average_precision_score(labels, values) if both else None,
                hit_files=sum(r["hits"] > 0 for r in subset),
                point_tp=tp, point_fp=pred-tp, point_fn=cuts-tp,
                point_precision=ratio(tp,pred), point_recall=ratio(tp,cuts),
                point_f1=ratio(2*tp,pred+cuts))


def report(rows):
    from evaluate_features import LABELS
    from sklearn.metrics import roc_auc_score
    out = OUT / str(len(rows))
    out.mkdir(exist_ok=True)
    key = study.cache_key() + hashlib.sha256(str(version(WBD)).encode()).hexdigest()
    candidates = []
    coverage = total = 0
    for r in rows:
        path = WAV / r["file"]
        item = read(CACHE / (path.stem + ".json"))
        if item["key"] != key + hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("缓存版本不符，请重新扫描 " + r["file"])
        r.update(item)
        times = [p["time_s"] for p in item["points"]]
        coverage += len(match_points(r["truth"], times, TOL))
        total += len(r["truth"])
        for p in item["points"]:
            candidates.append((any(abs(p["time_s"]-t) <= TOL for t in r["truth"]), p))
    print("候选覆盖", coverage, "/", total, "候选数", len(candidates), flush=True)
    features = []
    for field in study.FULL + study.EXTRA:
        valid = [(y,p[field]) for y,p in candidates if p[field] is not None]
        pos = [v for y,v in valid if y]
        neg = [v for y,v in valid if not y]
        auc = roc_auc_score(*zip(*valid)) if pos and neg else None
        features.append(dict(field=field, label=LABELS[field], positives=len(pos),
                             negatives=len(neg), missing=len(candidates)-len(valid),
                             pos_median=np.median(pos) if pos else None,
                             neg_median=np.median(neg) if neg else None, auc=auc))
    table(out / "features.csv", features)
    summary, details, variants = [], [], []
    for name, model in [(WBD,None), *models()]:
        records = []
        for r in rows:
            if model is None:
                value = float(np.mean(sorted(r["curve"])[-4:]))
                times = r["wbd"]
                threshold = r["threshold"]
            else:
                points = score(r["points"], model)
                value = max((p["score"] for p in points), default=None)
                threshold = model["threshold"]
                times = [p["time_s"] for p in points if p["score"] >= threshold]
            records.append(dict(method=name, file=r["file"], group=r["group"],
                                truth=r["truth"], score=value, threshold=threshold,
                                alarm=value is not None and value >= threshold, times=times,
                                hits=len(match_points(r["truth"], times, TOL))))
        if name in (WBD,"full"):
            details.extend(records)
            summary.extend(metrics(name, records, g) for g in ("all", *GROUPS))
            print(metrics(name, records), flush=True)
        if model:
            variants.append(metrics(name,records))
    table(out / "comparison.csv", summary)
    table(out / "predictions.csv", details)
    table(out / "ablation.csv", variants)
    write_json(out / "coverage.json", dict(covered=coverage, total=total, candidates=len(candidates)))
    checks = []
    for name in ("candidates", "full", WBD):
        for g in GROUPS[1:]:
            pairs = ([(r["truth"], [p["time_s"] for p in r["points"]])
                      for r in rows if r["group"] == g] if name == "candidates" else
                     [(r["truth"], r["times"]) for r in details
                      if r["method"] == name and r["group"] == g])
            checks.append(dict(method=name, group=g, cuts=sum(len(t) for t,_ in pairs),
                               **{f"hits_{ms}ms":sum(len(match_points(t,p,ms/1000+1e-10))
                                                     for t,p in pairs) for ms in (20,50,100,200)}))
    table(out / "tolerance.csv", checks)
    # Paired, stratified resampling of files (not individual correlated peaks).
    rng = np.random.default_rng(2023)
    groups = np.array([r["group"] for r in rows])
    idx = np.concatenate([rng.choice(ii, size=(3000,len(ii))) for g in GROUPS
                          for ii in [np.flatnonzero(groups == g)]], axis=1)
    distributions = []
    for name in ("full", WBD):
        rec = [r for r in details if r["method"] == name]
        flagged = np.array([r["alarm"] for r in rec])
        positives = groups != "real"
        def counts(x):
            return np.asarray(x)[idx].sum(axis=1)
        distributions.append([2*counts(flagged & positives)/counts(flagged.astype(int)+positives),
                              2*counts([r["hits"] for r in rec])/counts(
                                  [len(r["truth"])+len(r["times"]) for r in rec])])
    intervals = []
    for metric, diff in zip(("file_f1","point_f1"), np.subtract(*distributions)):
        lo, hi = np.quantile(diff,[.025,.975])
        intervals.append(dict(unified_minus_wbd=metric, low=lo, high=hi))
    table(out / "paired_intervals.csv", intervals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not (4 <= args.limit <= 1600 and args.limit % 4 == 0 and 0 <= args.worker < args.workers):
        parser.error("limit 必须是 4 到 1600 的 4 的倍数，worker 从 0 开始")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = sample()
    if args.worker == 0:
        table(OUT / "sample.csv", rows)
    rows = rows[:args.limit]
    if not args.report:
        scan(rows, args.worker, args.workers)
    if args.report or args.workers == 1:
        report(rows)


if __name__ == "__main__":
    main()
