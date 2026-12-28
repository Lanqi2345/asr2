"""Read frozen detections only. No audio, model loading, fitting or threshold search."""
import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from detection_metrics import match_points
from features_j import nearest


ROOT = Path(__file__).resolve().parents[1] / "results"
CACHE = ROOT / "frozen_train54_v1"
OUT = ROOT / "feature_analysis_v1"
SCHEMES = ("G", "G2", "G3", "G4", "G5", "H", "I", "J")
J_FIELDS = ("highpass_ratio", "lpc_ratio", "jump_ratio", "multiscale_isolation",
            "burst", "reliability", "local_factor", "gain_change_db", "background_change",
            "residual_match", "energy_fraction", "g4_score", "joint_score", "score")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load():
    frozen = read(CACHE / "frozen.json")
    manifest = ROOT / "splits_v1/train.csv"
    if frozen["split"] != "train" or hashlib.sha256(manifest.read_bytes()).hexdigest() != frozen["train_sha256"]:
        raise ValueError("train.csv 与冻结评估不一致")
    if read(CACHE / "errors.json"):
        raise ValueError("冻结评估尚有失败记录，请先补齐缓存")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 54 or len({r["sample_id"] for r in rows}) != 54:
        raise ValueError("需要 54 条不同的录音")
    thresholds = {s: frozen["settings"][s]["threshold"] for s in SCHEMES}
    thresholds["J_joint"] = frozen["settings"]["J"]["joint_threshold"]
    for r in rows:
        sid = r["sample_id"]
        scans = read(CACHE / "candidates" / f"{sid}.json")
        r["truth"] = json.loads(r["splice_times"])
        r["points"], r["alarms"] = {}, {}
        for s in SCHEMES:
            duration = scans[s]["duration_s"]
            points = scans[s]["candidates"]
            if (abs(duration - float(r["duration_s"])) > .001 or
                    any(not 0 <= p["time_s"] <= duration or not np.isfinite(p["score"]) for p in points)):
                raise ValueError(f"候选数据异常 {sid} {s}")
            r["points"][s] = points
            r["alarms"][s] = [p for p in points if p["score"] >= thresholds[s]]
    return rows, thresholds


def write(name, rows):
    path = OUT / (name + ".csv")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matches(truth, points, tol):
    return {m["truth_s"]: m["prediction_s"] for m in
            match_points(truth, [p["time_s"] for p in points], tol)}


def coverage(rows, thresholds):
    summary, detail = [], []
    for ms in (50, 500):
        tol = ms / 1000
        for scheme in SCHEMES:
            counts = Counter()
            for r in rows:
                truth = r["truth"]
                points, alarms = r["points"][scheme], r["alarms"][scheme]
                hit = matches(truth, alarms, tol)
                missed = [t for t in truth if t not in hit]
                weak = [p for p in points if p["score"] < thresholds[scheme]]
                below = matches(missed, weak, tol)
                counts["hit"] += len(hit)
                counts["below"] += len(below)
                counts["absent"] += len(missed) - len(below)
                counts["unmatched"] += len(alarms) - len(hit)
                counts["supported"] += bool(hit)
                counts["wrong_only"] += bool(truth and alarms and not hit)
                counts["silent"] += bool(truth and not alarms)
                counts["fp"] += bool(not truth and alarms)
                for t in truth:
                    closest = min(points, key=lambda p: abs(p["time_s"] - t), default=None)
                    detail.append(dict(scheme=scheme, tolerance_ms=ms, sample_id=r["sample_id"],
                                       source_group=r["source_group_id"], method=r["method"], truth_s=t,
                                       status="hit" if t in hit else "below_threshold" if t in below
                                       else "no_retained_candidate", matched_s=hit.get(t, below.get(t)),
                                       nearest_s=closest["time_s"] if closest else None,
                                       nearest_score=closest["score"] if closest else None,
                                       threshold=thresholds[scheme]))
            summary.append(dict(scheme=scheme, tolerance_ms=ms, hit_points=counts["hit"],
                                below_threshold=counts["below"], no_retained_candidate=counts["absent"],
                                unmatched_alarms=counts["unmatched"], supported_files=counts["supported"],
                                wrong_location_only_files=counts["wrong_only"],
                                missed_files=counts["silent"], false_alarm_files=counts["fp"]))
    return summary, detail


def complement(rows):
    # Compare actual alarm sets, not a proposed change to J's decision rule.
    result = []
    for base in ("G4", "J"):
        for extra in SCHEMES:
            if extra == base:
                continue
            for ms in (50, 500):
                new_hits = new_supported = new_fp = extra_unmatched = 0
                for r in rows:
                    truth = r["truth"]
                    a, b = r["alarms"][base], r["alarms"][extra]
                    ha, hb = matches(truth, a, ms / 1000), matches(truth, b, ms / 1000)
                    new_hits += len(hb.keys() - ha.keys())
                    new_supported += bool(hb and not ha)
                    new_fp += bool(not truth and b and not a)
                    extra_unmatched += len(b) - len(hb)
                result.append(dict(base=base, other=extra, tolerance_ms=ms,
                                   additional_truth_points=new_hits, additional_supported_files=new_supported,
                                   additional_false_alarm_files=new_fp, other_unmatched_alarms=extra_unmatched))
    return result


def candidate_rows(rows, thresholds):
    data = []
    for r in rows:
        points = r["points"]
        residual = nearest([p for p in points["G5"] if p["branch"] == "residual"], .002)
        wavlm = nearest(points["H"], .25)
        brouhaha = nearest(points["I"], .5)
        hit = matches(r["truth"], r["alarms"]["J"], .05)
        for p in points["J"]:
            t = p["time_s"]
            distance = min((abs(t - x) for x in r["truth"]), default=np.inf)
            alarm = p["score"] >= thresholds["J"]
            # A 500 ms exclusion zone keeps near misses out of feature controls.
            label = ("near_cut" if distance <= .05 else "ambiguous" if distance <= .5
                     else "other_spliced" if r["truth"] else r["sample_type"])
            q, h, i = residual(t), wavlm(t), brouhaha(t)
            if bool(q) != p["residual_match"]:
                raise ValueError(f"G5 与 J 缓存不一致 {r['sample_id']} {t}")
            item = dict(sample_id=r["sample_id"], source_group=r["source_group_id"],
                        method=r["method"], natural_event=r["natural_event"], time_s=t,
                        label=label, nearest_cut_ms=distance*1000 if np.isfinite(distance) else None,
                        alarm=int(alarm), hit_50ms=int(t in hit.values()), branch=p["branch"],
                        g4_pass=int(p["g4_score"] >= thresholds["G4"]),
                        joint_pass=int(p["joint_score"] >= thresholds["J_joint"]))
            item.update({k: float(p[k]) for k in J_FIELDS})
            # Missing nearby peaks are not measured zeros. J itself assigns
            # zero energy_fraction if the residual branch has no nearby peak.
            for prefix, peak, keys in (
                    ("G5", q, ("difference_ratio", "forward_error", "backward_error", "residual_score")),
                    ("H", h, ("score",)), ("I", i, ("score", "snr_change_db", "c50_change_db"))):
                item[prefix + "_present"] = int(peak is not None)
                for key in keys:
                    item[prefix + "_" + key] = peak[key] if peak else None
            data.append(item)
    return data


def compare(scope, feature, pos, neg):
    # Mann-Whitney rank probability with half credit for ties. No classifier.
    a = [r[feature] for r in pos if r[feature] is not None]
    b = [r[feature] for r in neg if r[feature] is not None]
    n, m = len(a), len(b)
    auc = None
    if n and m:
        auc = float((rankdata(a + b)[:n].sum() - n*(n+1)/2) / (n*m))
    return dict(scope=scope, feature=feature, positive_n=n, negative_n=m,
                positive_total=len(pos), negative_total=len(neg),
                positive_median=np.median(a) if n else None, negative_median=np.median(b) if m else None,
                auc_higher_is_positive=auc)


def features(rows, data):
    fields = list(data[0])[list(data[0]).index("highpass_ratio"):]
    pos = [r for r in data if r["label"] == "near_cut"]
    controls = [r for r in data if r["label"] not in ("near_cut", "ambiguous")]
    output = []
    for kind in ("normal", "natural_events", "other_spliced", "all", "alarms_only"):
        a = [r for r in pos if r["alarm"]] if kind == "alarms_only" else pos
        b = [r for r in controls if (kind == "all" or r["label"] == kind or
                                     (kind == "alarms_only" and r["alarm"]))]
        output.extend(compare(kind, f, a, b) for f in fields)
    # Keep sources equally weighted in the within-source comparison. Groups
    # containing only natural negatives are covered by the separate control table.
    by_group = []
    for group in sorted({r["source_group"] for r in data}):
        a = [r for r in pos if r["source_group"] == group]
        b = [r for r in controls if r["source_group"] == group]
        by_group.extend(compare(group, f, a, b) for f in fields)
    # One observation per recording also evaluates H/I independently of J proposals.
    for s in SCHEMES:
        for field in (("score", "snr_change_db", "c50_change_db") if s == "I" else ("score",)):
            groups = ([], [])
            for r in rows:
                value = max((p[field] for p in r["points"][s]), default=0.)
                groups[bool(r["truth"])].append({field: value})
            stat = compare("file_max", field, groups[1], groups[0])
            stat["feature"] = s + "_" + field
            output.append(stat)
    for stat in output:
        values = [v["auc_higher_is_positive"] for v in by_group
                  if stat["scope"] == "all" and v["feature"] == stat["feature"]
                  and v["auc_higher_is_positive"] is not None]
        stat["within_source_mean_auc"] = np.mean(values) if values else None
        stat["comparable_sources"] = len(values) if stat["scope"] == "all" else None
    correlations = []
    for a, b in combinations(fields, 2):
        pairs = [(r[a], r[b]) for r in pos + controls if r[a] is not None and r[b] is not None]
        rho = None
        if len(pairs) >= 3:
            x, y = map(rankdata, zip(*pairs))
            if np.ptp(x) and np.ptp(y):
                rho = float(np.corrcoef(x, y)[0, 1])
        correlations.append(dict(feature_a=a, feature_b=b, paired_n=len(pairs), spearman=rho))
    correlations.sort(key=lambda r: -abs(r["spearman"] or 0))
    return output, correlations, by_group


def main():
    rows, thresholds = load()
    summary, detail = coverage(rows, thresholds)
    extra = complement(rows)
    data = candidate_rows(rows, thresholds)
    statistics, correlations, by_group = features(rows, data)
    alarms = [r for r in data if r["alarm"]]
    OUT.mkdir(parents=True, exist_ok=True)
    write("coverage", summary)
    write("cut_details", detail)
    write("complement", extra)
    write("feature_stats", statistics)
    write("feature_by_source", by_group)
    write("correlations", correlations)
    write("j_candidates", data)
    if alarms:
        write("j_alarms", alarms)
    print("J 冻结结果：按真实剪接点一对一匹配")
    for s in summary:
        if s["scheme"] == "J":
            print(f"±{s['tolerance_ms']} ms  命中 {s['hit_points']}，低于阈值 {s['below_threshold']}，"
                  f"无保留候选 {s['no_retained_candidate']}，未匹配报警 {s['unmatched_alarms']}")
            print(f"篡改录音：位置命中 {s['supported_files']}，只在别处报警 {s['wrong_location_only_files']}，"
                  f"未报警 {s['missed_files']}。原始录音误报 {s['false_alarm_files']}")
    print("J 报警来源（±50 ms）")
    for name, g4, joint in (("仅 G4", 1, 0), ("仅联合", 0, 1), ("两者均通过", 1, 1)):
        group = [r for r in alarms if r["g4_pass"] == g4 and r["joint_pass"] == joint]
        print(f"{name}：报警 {len(group)}，命中 {sum(r['hit_50ms'] for r in group)}")
    print("相对 J 的补充能力（±500 ms）")
    for x in extra:
        if x["base"] == "J" and x["other"] in ("G5", "H", "I") and x["tolerance_ms"] == 500:
            print(f"{x['other']} 额外命中 {x['additional_truth_points']} 个剪接点，"
                  f"额外误报 {x['additional_false_alarm_files']} 条原始录音")
    print("J 候选特征 AUC（±50 ms 对比远离剪接点的候选，0.5 表示无排序优势）")
    for x in statistics:
        if x["scope"] == "all" and x["feature"] in J_FIELDS:
            auc = x["auc_higher_is_positive"]
            mean = x["within_source_mean_auc"]
            check = f"同源均值 {mean:.3f}（{x['comparable_sources']} 组）" if mean is not None else "无可比组"
            print(f"{x['feature']:<24} {auc:.3f}  {check}" if auc is not None else x["feature"] + " 样本不足")
    print("同源录音可能重复包含相同事件。以上为已有缓存的描述统计，未调整参数。", OUT)


if __name__ == "__main__":
    main()
