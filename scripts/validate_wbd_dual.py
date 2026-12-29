"""Fixed WBD thresholds. No threshold search or model updates."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from study_add23 import ROOT, DATA, WAV, CACHE, GROUPS, boundaries, table, read
from audio_io import read_audio, write_json
import numpy as np
from detection_metrics import detect, match_points

OUT = ROOT / "results/wbd_dual_holdout_v1"
CFG = read(ROOT / "results/wbd_validation_v1/settings.json")
BASE = CFG["threshold"]
RULES = {"original": (BASE, BASE), "dual": (.87, .54), "single87": (.87, .87)}


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def prepare():
    previous = {r["file"] for folder in (CACHE.parent, ROOT/"results/add23_splice_v1")
                for r in csv_rows(folder/"sample.csv")}
    previous.update(p.stem+".wav" for p in CACHE.glob("*.json"))
    manifest = csv_rows(DATA/"manifest.csv")
    source = lambda r: r["source_name"].split("_")[0]
    used = {source(r) for r in manifest if r["file_name"] in previous}
    hashes = {read(p)["key"][-64:] for p in CACHE.glob("*.json")}
    pools = {g: [] for g in GROUPS}
    for r in manifest:
        if r["file_name"] in previous or source(r) in used or int(r["bytes"]) < 64044:
            continue
        if r["source_suffix"] == "wangtao":
            continue
        group = "real" if r["official_real"] == "1" else "fake"+r["f_regions"]
        if group in pools and (group == "real" or r["source_suffix"] == "fake"):
            pools[group].append(r)
    rng = random.Random(20261230)
    selected = []
    for group, pool in pools.items():
        rng.shuffle(pool)
        target = 800 if group == "real" else 400
        for r in pool:
            if source(r) in used:
                continue
            path = WAV/r["file_name"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                continue
            hashes.add(digest)
            selected.append(dict(file=path.name,group=group,source_name=r["source_name"],
                                 truth=boundaries(r["segments"]),sha256=digest,size=path.stat().st_size))
            target -= 1
            if not target:
                break
        if target:
            raise ValueError(group)
    selected.sort(key=lambda r: -r["size"])
    table(OUT/"sample.csv",selected)
    write_json(OUT/"protocol.json",dict(rules=RULES,seed=20261230,signature=CFG["signature"],
               excluded_files=len(previous),step=.02,merge=.2,tolerance=.05))
    print(len(selected), "selected;",len(previous),"excluded")


def scan(rows, worker, workers):
    import torch
    from features_wbd import analyze
    from ui_detectors import wbd_model, version, WBD
    torch.set_num_threads(2)
    model = None
    for i,r in enumerate(rows[worker::workers],1):
        path = OUT/"cache"/(Path(r["file"]).stem+".json")
        if path.exists() and read(path)["sha256"] == r["sha256"] and read(path)["signature"] == CFG["signature"]:
            continue
        if model is None:
            model,_ = wbd_model(version(WBD))
        audio = WAV/r["file"]
        assert hashlib.sha256(audio.read_bytes()).hexdigest() == r["sha256"]
        y,rate,_ = read_audio(audio)
        assert rate == 16000 and len(y) >= 32000
        score, curve = analyze(model,y,rate)
        tmp = path.with_suffix(".tmp")
        write_json(tmp,dict(score=score,curve=curve.tolist(),sha256=r["sha256"],signature=CFG["signature"]))
        tmp.replace(path)
        if i%10 == 0 or i == 1:
            print(worker,i,r["file"],flush=True)


def evaluate(dataset, group, name, truth, positive, score, curve):
    curve = np.asarray(curve)
    assert np.isfinite(curve).all() and abs(score-np.mean(np.sort(curve)[-4:])) < 1e-8
    for rule,(gate,peak) in RULES.items():
        alarm = bool(score >= gate)
        times = detect(np.arange(len(curve))*.02,curve,peak,.2) if alarm else []
        hits = match_points(truth,times,.0500000001)
        yield dict(dataset=dataset,group=group,file=name,rule=rule,score=score,
                   positive=positive,alarm=alarm,truth=truth,times=times,hits=len(hits))


def summarize(label,rule,records):
    from detection_metrics import ratio
    a = [r for r in records if r["rule"]==rule]
    positives = sum(r["positive"] for r in a)
    tp = sum(r["positive"] and r["alarm"] for r in a)
    fp = sum(r["alarm"] for r in a)-tp
    fn = positives-tp
    negatives = len(a)-positives
    pt = sum(r["hits"] for r in a)
    cuts = sum(len(r["truth"]) for r in a)
    predicted = sum(len(r["times"]) for r in a)
    return dict(dataset=label,rule=rule,n=len(a),tp=tp,fp=fp,fn=fn,tn=negatives-fp,
                accuracy=(tp+negatives-fp)/len(a),recall=ratio(tp,positives),
                precision=ratio(tp,tp+fp),fpr=ratio(fp,negatives),f1=ratio(2*tp,2*tp+fp+fn),
                hit_files=sum(r["hits"]>0 for r in a),point_tp=pt,point_fp=predicted-pt,
                point_fn=cuts-pt,point_f1=ratio(2*pt,predicted+cuts))


def report(rows,local_only):
    protocol = read(OUT/"protocol.json")
    assert protocol["signature"] == CFG["signature"] and protocol["rules"] == json.loads(json.dumps(RULES))
    local,add = [],[]
    for stage,count in (("train54",54),("validation",18),("test",18)):
        old = read(ROOT/f"results/wbd_{stage}_v1/WBD_{stage}.json")
        assert old["signature"] == CFG["signature"] and old["threshold"] == BASE
        assert len(old["records"]) == count and old["frame_step_s"] == .02 and old["merge_s"] == .2
        for r in old["records"]:
            truth = r["truth_times"]
            rec = list(evaluate("local",stage,r["sample_id"],truth,bool(truth),r["score"],r["frame_scores"]))
            assert rec[0]["times"] == r["review_times_s"] and rec[0]["alarm"] == r["alarm"]
            local.extend(rec)
    assert len({r["file"] for r in local}) == 90
    groups = {"local":local}
    if not local_only:
        for r in rows:
            data = read(OUT/"cache"/(Path(r["file"]).stem+".json"))
            assert data["signature"] == CFG["signature"] and data["sha256"] == r["sha256"]
            add.extend(evaluate("ADD",r["group"],r["file"],json.loads(r["truth"]),
                                r["group"]!="real",data["score"],data["curve"]))
        groups.update(ADD=add,combined=add+local)
    summary = [summarize(k,rule,v) for k,v in groups.items() for rule in RULES]
    details = local+add
    breakdown = [summarize(k,rule,[r for r in details if r["group"]==k])
                 for k in sorted({r["group"] for r in details}) for rule in RULES]
    prefix = "local_" if local_only else ""
    table(OUT/(prefix+"summary.csv"),summary)
    table(OUT/(prefix+"breakdown.csv"),breakdown)
    table(OUT/(prefix+"predictions.csv"),details)
    for r in summary:
        print(r["dataset"],r["rule"],"FP",r["fp"],"FN",r["fn"],"F1",round(r["f1"],4),
              "point F1",round(r["point_f1"],4))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=["prepare","scan","local","report"])
    parser.add_argument("--worker",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    (OUT/"cache").mkdir(exist_ok=True,parents=True)
    if args.task == "prepare":
        return prepare()
    rows = csv_rows(OUT/"sample.csv")
    assert len(rows) == len({r["file"] for r in rows}) == 1600
    if args.task == "scan":
        return scan(rows,args.worker,args.workers)
    report(rows,args.task == "local")


if __name__ == "__main__":
    main()
