"""Controlled feature ablations on fixed Unified V2 candidates, without deployment."""
import csv
import argparse
import json

import study_features as study
from study_features import OUT, FULL, EXTRA, load_rows
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from features_unified import score
from detection_metrics import match_points
from run_unified import TOL, calibrated, folds, report, record
from ui_detectors import NAMES

LABELS = {**NAMES, **dict(zip(EXTRA,("SNR变化","噪声底差","噪声谱形差","短时谱形差",
              "频谱平坦度差","过零率差","相位预测误差","直流偏移")))}
GROUPS = {"full":"完整九项","drop_group_jump":"去掉高频异常、预测残差、幅度跳变",
          "drop_group_transient":"去掉孤立性、瞬态密度、能量集中度",
          "drop_group_context":"去掉C50和WavLM","drop_group_level_environment":"去掉增益变化和C50",
          "add_background":"增加三项背景特征","add_spectral":"增加谱形、平坦度和过零率",
          "add_all":"增加全部八项"}


def table(name, rows):
    path = OUT / (name+".csv")
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def dataset(cached):
    rows = load_rows()
    if cached:
        dev = {r["sample_id"]:dict(r,points=[]) for r in rows if r["split"]=="train"}
        with (study.ROOT/"results/unified_v2/candidates.csv").open(encoding="utf-8-sig") as f:
            for p in csv.DictReader(f):
                dev[p["sample_id"]]["points"].append(
                    {k:float(p[k]) if p[k] else None for k in ("time_s",)+FULL})
        return list(dev.values())
    for row in rows:
        path = OUT/"features"/(row["sample_id"]+".json")
        item = json.loads(path.read_text(encoding="utf8"))
        if not study.valid_cache(item,row["pcm_sha256"]):
            raise ValueError("Stale features: "+str(path))
        row["points"] = item["points"]
    return rows


def diagnostics(rows):
    coverage, features, labels = [], [], []
    for r in rows:
        times = [p["time_s"] for p in r["points"]]
        truth = r["truth"]
        coverage.append(dict(sample_id=r["sample_id"],split=r["split"],speaker=r["speaker_id"],
            cuts=len(truth), candidates=len(times),
            within_2ms=len(match_points(truth,times,.002)),
            within_50ms=len(match_points(truth,times,TOL))))
        if r["split"] != "train":
            continue
        for p in r["points"]:
            d = min((abs(p["time_s"]-t) for t in truth),default=np.inf)
            if .002 < d <= TOL:
                continue
            labels.append(int(d<=.002))
            features.append([p[k] for k in FULL+EXTRA])
    table("coverage",coverage)
    x,y = np.array(features,dtype=float),np.array(labels)
    corr = spearmanr(x,nan_policy="omit").statistic
    table("spearman54",[dict(feature=k,**dict(zip(FULL+EXTRA,row))) for k,row in zip(FULL+EXTRA,corr)])
    stats = []
    for k,col in zip(FULL+EXTRA,x.T):
        valid = np.isfinite(col)
        pos, neg = col[valid & (y==1)],col[valid & (y==0)]
        stats.append(dict(field=k, positive=len(pos),negative=len(neg), missing=int(sum(~valid)),
                          median_positive=np.median(pos),median_negative=np.median(neg),
                          auc_high=roc_auc_score(y[valid],col[valid]) if len(pos)*len(neg) else None))
    table("distributions54",stats)
    for split in ("train","validation","test"):
        part=[v for v in coverage if v["split"]==split]
        print(split, {k:sum(v[k] for v in part) for k in ("cuts","candidates","within_2ms","within_50ms")})


def variants():
    yield "full",FULL
    for k in FULL:
        yield "drop_"+k,tuple(v for v in FULL if v!=k)
    groups = {"jump": FULL[:3], "transient": (FULL[3],FULL[4],FULL[6]),
              "context": FULL[7:], "level_environment": (FULL[5],FULL[7])}
    for name, group in groups.items():
        yield "drop_group_"+name,tuple(k for k in FULL if k not in group)
    for k in EXTRA:
        yield "add_"+k,FULL+(k,)
    yield "add_background",FULL+EXTRA[:3]
    yield "add_spectral",FULL+EXTRA[3:6]
    yield "add_all",FULL+EXTRA


def overview(summary, ranks):
    metrics = {(m["variant"],m["speaker"]):m for m in summary}
    rows=[]
    for name,_ in variants():
        if name in GROUPS:
            label=GROUPS[name]
        else:
            op,k=name.split("_",1)
            label=("删除" if op=="drop" else "增加")+LABELS[k]
        row={"对照方案":label}
        for part,prefix in (("dev54","开发54"),("transfer36","补充36")):
            m=metrics[name,part]
            for k,title in (("f1","录音F1"),("point_f1","位置F1"),("fp","误报录音"),
                          ("fn","漏报录音"),("point_tp","命中点"),("point_fp","误报点"),
                          ("point_fn","漏检点"),("wrong_location_only","仅异位报警录音")):
                row[prefix+title]=round(m[k],4)
        for part,prefix in (("speaker_1","留出1"),("speaker_2","留出2"),
                            ("validation","原验证集"),("test","原测试集")):
            row[prefix+"位置F1"]=round(metrics[name,part]["point_f1"],4)
        for key,prefix in (("1","留出1"),("2","留出2"),("transfer","补充36")):
            row[prefix+"候选AP"]=round(ranks[name,key],4)
        rows.append(row)
    table("overview",rows)


def evaluate(cached):
    rows = dataset(cached)
    if not cached:
        diagnostics(rows)
    dev = [r for r in rows if r["split"]=="train"]
    # Fixed feature sets. Only the training partition is used to fit or calibrate.
    splits = list(folds(dev,"speaker_id"))
    if not cached:
        splits.append(("transfer",dev,[r for r in rows if r["split"]!="train"]))
    summary, predictions, thresholds = [], [], []
    ranks={}
    for name,fields in variants():
        if cached and name.startswith("add_"):
            continue
        parts = {"dev54":[]}
        if not cached:
            parts.update(transfer36=[],validation=[],test=[])
        for key,train,held in splits:
            model = calibrated(train,fields)
            thresholds.append(dict(variant=name,fold=key,threshold=model["threshold"],
                bias=model["bias"],fields="|".join(fields),weights=json.dumps(model["weights"])))
            records = []
            labels,rank_scores=[],[]
            for r in held:
                scored = score(r["points"],model)
                rec = record(r,scored,model["threshold"])
                # Threshold-free ranking for the actual training task, not the ±50ms file metric.
                for p in scored:
                    d=min((abs(p["time_s"]-t) for t in r["truth"]),default=np.inf)
                    if d<=.002 or d>TOL:
                        labels.append(int(d<=.002))
                        rank_scores.append(p["score"])
                records.append(rec)
                predictions.append(dict(variant=name,fold=key,**rec))
                if key=="transfer":
                    parts[r["split"]].append(rec)
            ranks[name,key]=average_precision_score(labels,rank_scores)
            if key=="transfer":
                parts["transfer36"]=records
            else:
                parts["dev54"].extend(records)
                parts["speaker_"+key]=records
        for part,records in parts.items():
            summary.append(report(name,part,records))
        print(name,*(f"{v['f1']:.3f}/{v['point_f1']:.3f}" for v in summary[-len(parts):][:2]),flush=True)
        table("original54" if cached else "summary",summary)
    if cached:
        return
    table("predictions",predictions)
    table("fits",thresholds)
    overview(summary,ranks)
    base = {s["speaker"]:s for s in summary if s["variant"]=="full"}
    changes=[]
    for row in summary:
        ref=base[row["speaker"]]
        changes.append(dict(variant=row["variant"],part=row["speaker"],
             **{"delta_"+k:row[k]-ref[k] for k in ("f1","fp","fn","supported_files","point_f1","point_tp","point_fp")}))
    table("changes",changes)
    baseline = study.ROOT/"results/unified_v2/summary.csv"
    with baseline.open(encoding="utf-8-sig") as f:
        old = next(row for row in csv.DictReader(f) if row["speaker"]=="all")
    print("Baseline count differences vs",baseline,
          {k:base["dev54"][k]-int(old[k]) for k in ("tp","fp","fn","point_tp","point_fp","point_fn")})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original54",action="store_true",help="Only ablate existing cached nine features")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        evaluate(args.original54)
