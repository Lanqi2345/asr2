"""Compare fixed deployment rules, using saved upstream features and WBD curves."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from audio_io import ROOT,read_split,read_audio
from validate_wbd_dual import evaluate,summarize,csv_rows,table,CFG
from features_fusion import detect_from_curve

# Historical L3-F2 ablation only. Never imported by the production detectors.
REVIEW, HIGH = -2., 0.
LEGACY = dict(weights=[3.1949504237848285, -0.018993899971506016, 0.10946326411704534,
                       0.6127690838314063, 0.47312531866301805, 5.238773360451813],
              bias=-6.383107314750414)
from features_unified import score
from detection_metrics import match_points
import numpy as np

R=ROOT/"results"
OUT=R/"fusion_f1_v1"
U=json.loads((R/"unified_v2/model.json").read_text(encoding="utf8"))


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs():
    for stage in ("validation","test"):
        old=load(R/f"wbd_{stage}_v1/WBD_{stage}.json")
        assert old["signature"]==CFG["signature"]
        curves={r["sample_id"]:r for r in old["records"]}
        for row in read_split(R/"splits_v1",stage):
            name=row["sample_id"]
            yield name,stage,ROOT/row["file_path"],row["pcm_sha256"],curves[name]
    for row in csv_rows(R/"wbd_dual_holdout_v1/sample.csv"):
        name=row["file"]
        yield name,"ADD2",ROOT/"data/external/add2023/extracted/Track2/test/wav"/name,row["sha256"],row


def run(args):
    name,stage,path,digest,row=args
    y,rate,_=read_audio(path)
    assert rate==16000
    if stage=="ADD2":
        data=load(R/"wbd_dual_holdout_v1/cache"/(path.stem+".json"))
        uc=load(R/"fusion_ablation_v1/unified"/(name+".json"))
        assert data["signature"]==CFG["signature"] and uc["signature"]==U["signature"]
        assert data["sha256"]==uc["sha256"]==digest==hashlib.sha256(path.read_bytes()).hexdigest()
        truth=json.loads(row["truth"])
        positive=row["group"]!="real"
        curve=np.asarray(data["curve"])
    else:
        uc=load(R/"feature_study_v1/features"/(name+".json"))
        assert uc["pcm"]==digest==hashlib.sha256(np.rint(y*32768).astype("<i2").tobytes()).hexdigest()
        truth=row["truth_times"]
        positive=bool(truth)
        curve=np.asarray(row["frame_scores"])
    records=list(evaluate(stage,stage,name,truth,positive,float(np.mean(np.sort(curve)[-4:])),curve))[:2]
    def add(rule,value,times):
        records.append(dict(dataset=stage,group=stage,file=name,rule=rule,score=value,
                            positive=positive,alarm=bool(times),truth=truth,times=times,
                            hits=len(match_points(truth,times,.0500000001))))
    pts=score(uc["points"],U)
    add("Unified",max((p["score"] for p in pts),default=None),
        [p["time_s"] for p in pts if p["score"]>=U["threshold"]])
    result=detect_from_curve(y,curve,classifier=LEGACY,threshold=REVIEW)
    best=max(result["chart"]["scores"])
    for gate,label in [(REVIEW,"Fusion_review"),(HIGH,"Fusion_high")]:
        times=[p["t"] for p in result["points"] if p["score"]>=gate]
        assert bool(times)==(best>=gate)
        add(label,best,times)
    return records


def main():
    OUT.mkdir(exist_ok=True)
    records=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,block in enumerate(pool.map(run,inputs()),1):
            records.extend(block)
            if i%200==0:
                print(i,flush=True)
    assert len({r["file"] for r in records})==1636
    summary=[]
    for label in ("ADD2","validation","test","local36","combined"):
        group=[r for r in records if label=="combined" or r["dataset"]==label or
               (label=="local36" and r["dataset"]!="ADD2")]
        for rule in dict.fromkeys(r["rule"] for r in group):
            s=summarize(label,rule,group)
            s["point_precision"]=s["point_tp"]/max(1,s["point_tp"]+s["point_fp"])
            s["point_recall"]=s["point_tp"]/(s["point_tp"]+s["point_fn"])
            summary.append(s)
    table(OUT/"summary.csv",summary)
    table(OUT/"predictions.csv",records)


def smoke():
    import torch
    from ui_detectors import WBD, wbd_model, version
    from features_wbd import analyze
    torch.set_num_threads(2)
    args=next(a for a in inputs() if a[0]=="1-2-M1")
    y,rate,_=read_audio(args[2])
    _,curve=analyze(wbd_model(version(WBD)),y,rate)
    actual=detect_from_curve(y,curve,classifier=LEGACY,threshold=REVIEW)
    expected=run(args)[-2]
    np.testing.assert_allclose(max(actual["chart"]["scores"]),expected["score"],atol=1e-4)
    assert [p["t"] for p in actual["points"]]==expected["times"]
    print(actual["evidence"],expected["times"])


if __name__=="__main__":
    import sys
    smoke() if "--smoke" in sys.argv else main()
