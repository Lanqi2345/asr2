"""ADD-only, single validation threshold per method. Separate experimental artifacts."""
import csv
import hashlib
import json
import random
import sys
from collections import Counter,defaultdict
import study_features as study
from study_add23 import ROOT,DATA,WAV,CACHE,read,table,boundaries,GROUPS
from audio_io import read_audio,write_json
import numpy as np

R=ROOT/"results"
OUT=R/"add_only_v1"
FIVE_OUT=R/"add_only_five_v1"
OLD=R/"wbd_dual_holdout_v1"
U=R/"fusion_ablation_v1/unified"
SEED=314159


def csvrows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def prepare():
    prev={r["file"] for r in csvrows(R/"add23_splice_v1/sample.csv")+csvrows(OLD/"sample.csv")}
    excluded=prev|{r["file"] for r in csvrows(CACHE.parent/"sample.csv")}
    data=csvrows(DATA/"manifest.csv")
    assert len(data)==50000 and sum(r["source_suffix"]=="wangtao" for r in data)==10000
    def source(r):
        return r["source_name"].split("_")[0]
    used={source(r) for r in data if r["file_name"] in excluded}
    pool=defaultdict(list)
    dev=defaultdict(list)
    rng=random.Random(SEED)
    for r in data:
        if r["source_suffix"]=="wangtao" or int(r["bytes"])<64044:
            continue
        g="real" if r["official_real"]=="1" else "fake"+r["f_regions"]
        assert g in GROUPS
        item=dict(file=r["file_name"],source=source(r),group=g,segments=r["segments"])
        if item["file"] in prev:
            dev[item["source"]].append(item)
        elif item["source"] not in used:
            pool[g].append(item)
    print("fresh",[(g,len(pool[g]),len(set(r["source"] for r in pool[g]))) for g in GROUPS])
    quota=Counter(real=400,fake1=200,fake2=200)
    splits=defaultdict(list)
    groups=list(dev.values())
    rng.shuffle(groups)
    for group in groups:
        count=Counter(r["group"] for r in group)
        if count<=quota:
            splits["validation"].extend(group)
            quota-=count
        else:
            splits["train"].extend(group)
    assert not quota and len(splits["train"])==2400
    for g,n in zip(GROUPS,[320,160,160]):
        rng.shuffle(pool[g])
        by_source=defaultdict(list)
        for r in pool[g]:
            by_source[r["source"]].append(r)
        ordered=sorted(pool[g],key=lambda r:by_source[r["source"]].index(r))
        assert len(ordered)>=n
        splits["test"].extend(ordered[:n])
    owners=set()
    for split in ("train","validation","test"):
        items=splits[split]
        keys={r["source"] for r in items}
        assert not keys&owners
        owners.update(keys)
        print(split,len(items),len(keys),Counter(r["group"] for r in items))
        items.sort(key=lambda r:-(WAV/r["file"]).stat().st_size)
        table(OUT/(split+".csv"),items)


def extract(worker,total):
    from features_wbd import analyze,load_model
    import torch
    torch.set_num_threads(2)
    model,sig=load_model(ROOT/"models/wbd","cpu")
    assert sig==read(R/"wbd_validation_v1/settings.json")["signature"]
    for i,r in enumerate(csvrows(OUT/"test.csv")[worker::total]):
        path=WAV/r["file"]
        dest=OUT/"cache"/(path.stem+".json")
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if dest.exists() and read(dest)["sha256"]==sha:
            continue
        y,rate,_=read_audio(path)
        assert rate==16000
        _,curve=analyze(model,y,rate)
        tmp=dest.with_suffix(".tmp")
        write_json(tmp,dict(sha256=sha,curve=curve.tolist(),points=study.extract(y,rate),signature=study.signature()))
        tmp.replace(dest)
        if i%20==0:
            print(worker,i,flush=True)


def features(r, train_only=False):
    from features_fusion import sparse
    from scipy.signal import find_peaks
    path=WAV/r["file"]
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if (OUT/"cache"/(path.stem+".json")).exists():
        data=uc=read(OUT/"cache"/(path.stem+".json"))
        assert uc["signature"]==study.signature() and uc["sha256"]==sha
    elif (CACHE/(path.stem+".json")).exists():
        data=uc=read(CACHE/(path.stem+".json"))
        assert data["key"].startswith(study.signature()) and data["key"].endswith(sha)
    else:
        data=read(OLD/"cache"/(path.stem+".json"))
        uc=read(U/(path.name+".json"))
        assert data["sha256"]==uc["sha256"]==sha and uc["signature"]==study.signature()
    if train_only:
        return dict(r,sha=sha,truth=boundaries(r["segments"]),points=uc["points"])
    y,rate,_=read_audio(path)
    c=np.asarray(data["curve"])
    assert rate==16000 and len(c)==len(y)//320 and np.isfinite(c).all()
    frames=find_peaks(np.r_[-np.inf,c,-np.inf])[0]-1
    idx=np.clip(frames[:,None]*320+np.arange(-800,801),1,len(y)-1)
    loc,x=sparse(y,idx)
    ts=idx[np.arange(len(loc)),loc]/rate
    return dict(r,sha=sha,curve=c,truth=boundaries(r["segments"]),points=uc["points"],
                times=ts,x=np.column_stack([x,c[frames]]),centers=frames*.02)


def local90(out=OUT):
    from audio_io import read_split
    from features_fusion import sparse
    from scipy.signal import find_peaks
    cfg=read(out/"frozen.json")
    data=[]
    for split,stage in (("train","train54"),("validation","validation"),("test","test")):
        old=read(R/f"wbd_{stage}_v1/WBD_{stage}.json")
        assert old["signature"]==read(R/"wbd_validation_v1/settings.json")["signature"]
        curves={r["sample_id"]:r for r in old["records"]}
        for row in read_split(R/"splits_v1",split):
            name=row["sample_id"]
            path=ROOT/row["file_path"]
            y,rate,_=read_audio(path)
            digest=hashlib.sha256(np.rint(y*32768).astype("<i2").tobytes()).hexdigest()
            cache=read(R/"feature_study_v1/features"/(name+".json"))
            assert digest==row["pcm_sha256"] and study.valid_cache(cache,digest)
            assert hashlib.sha256(path.read_bytes()).hexdigest() not in cfg["development_hashes"]
            c=np.asarray(curves[name]["frame_scores"])
            truth=json.loads(row["splice_times"])
            assert rate==16000 and len(c)==len(y)//320 and np.isfinite(c).all()
            assert truth==curves[name]["truth_times"]
            frames=find_peaks(np.r_[-np.inf,c,-np.inf])[0]-1
            idx=np.clip(frames[:,None]*320+np.arange(-800,801),1,len(y)-1)
            loc,x=sparse(y,idx)
            data.append(dict(file=name,group=row["method"] if truth else "real",
                             curve=c,truth=truth,points=cache["points"],
                             times=idx[np.arange(len(loc)),loc]/rate,x=np.column_stack([x,c[frames]])))
    assert len({r["file"] for r in data})==90
    assert sum(bool(r["truth"]) for r in data)==50 and sum(len(r["truth"]) for r in data)==70
    report("local90",predict(data,cfg["models"]),cfg["thresholds"],out)


def get(split, train_only=False):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(lambda r: features(r,train_only),csvrows(OUT/(split+".csv"))))
    print(split,len(result),flush=True)
    return result


def predict(data,models):
    from features_unified import score
    from evaluate_fusion import outputs
    result=defaultdict(list)
    for r in data:
        curve=r["curve"]
        peaks=np.arange(len(curve))*.02
        u=score(r["points"],models["Unified V2"])
        f=models["Fusion V1"]
        values=r["x"]@f["weights"]+f["bias"]
        for method,s in [("Unified V2",max((p["score"] for p in u),default=-1e9)),
                         ("WBD",float(np.mean(np.sort(curve)[-4:]))),
                         ("Fusion V1",float(max(values)))]:
            # Respect each detector's own peak selection and merge spacing.
            if method=="Unified V2":
                events=[(p["time_s"],p["score"]) for p in u]
            elif method=="Fusion V1":
                events=[(float(t),float(v)) for v,_,t in outputs(r["times"],values,[])]
            else:
                from detection_metrics import detect
                events=[(t,float(curve[round(t/.02)])) for t in detect(peaks,curve,0,.2)]
            result[method].append(dict(file=r["file"],group=r["group"],positive=r["group"]!="real",
                                       truth=r["truth"],score=s,events=events))
    return result


def report(split,preds,thresholds,out=OUT):
    from detection_metrics import match_points
    from validate_wbd_dual import summarize
    from sklearn.metrics import roc_auc_score,average_precision_score
    details,summary=[],[]
    for method,items in preds.items():
        cut=thresholds[method]
        for r in items:
            times=sorted(t for t,v in r["events"] if v>=cut) if r["score"]>=cut else []
            details.append(dict(rule=method,file=r["file"],group=r["group"],score=r["score"],
                                positive=r["positive"],alarm=r["score"]>=cut,truth=r["truth"],
                                times=times,hits=len(match_points(r["truth"],times,.0500000001))))
        s=summarize(split,method,details)
        y=[r["positive"] for r in items]
        v=[r["score"] for r in items]
        s.update(threshold=cut,auc=roc_auc_score(y,v),ap=average_precision_score(y,v),
                 point_precision=s["point_tp"]/max(1,s["point_tp"]+s["point_fp"]),
                 point_recall=s["point_tp"]/(s["point_tp"]+s["point_fn"]))
        summary.append(s)
        print(split,method,cut,s["f1"],s["point_f1"],flush=True)
    table(out/(split+"_metrics.csv"),summary)
    table(out/(split+"_predictions.csv"),details)


def fit_dev():
    from run_unified import fit
    from evaluate_fusion import fit as fit_linear
    from sklearn.metrics import precision_recall_curve
    train=get("train")
    # 50 ms support for both candidate types. Fusion labels its search window.
    u=fit(train,study.FULL,positive_s=.0500000001)
    x=np.vstack([r["x"] for r in train])
    labels=[any(abs(t-q)<=.0500000001 for q in r["truth"]) for r in train for t in r["centers"]]
    w,b=fit_linear(x,labels)
    models={"Unified V2":u,"Fusion V1":dict(weights=w.tolist(),bias=b)}
    dev=get("validation")
    assert not {r["sha"] for r in train}&{r["sha"] for r in dev}
    preds=predict(dev,models)
    cuts={}
    for method,items in preds.items():
        p,r,t=precision_recall_curve([i["positive"] for i in items],[i["score"] for i in items])
        f1=2*p[:-1]*r[:-1]/np.maximum(1e-15,p[:-1]+r[:-1])
        cuts[method]=float(t[np.flatnonzero(f1==max(f1))[-1]])
    write_json(OUT/"frozen.json",dict(models=models,thresholds=cuts,
               development_hashes=sorted({r["sha"] for r in train+dev})))
    report("validation",preds,cuts)


def evaluate(out=OUT):
    cfg=read(out/"frozen.json")
    data=get("test")
    hashes={r["sha"] for r in data}
    assert len(hashes)==640 and not hashes.intersection(cfg["development_hashes"])
    report("test",predict(data,cfg["models"]),cfg["thresholds"],out)


def compare_five():
    from run_unified import fit
    from unified_five import FIELDS
    from sklearn.metrics import precision_recall_curve
    cfg=read(OUT/"frozen.json")
    train=get("train",train_only=True)
    assert len(train)==2400
    cfg["models"]["Unified V2"]=fit(train,FIELDS,positive_s=.0500000001)
    dev=get("validation")
    a,b=({r["sha"] for r in rows} for rows in (train,dev))
    assert len(dev)==800 and not a&b and a|b==set(cfg["development_hashes"])
    preds=predict(dev,cfg["models"])
    items=preds["Unified V2"]
    p,r,t=precision_recall_curve([i["positive"] for i in items],[i["score"] for i in items])
    f1=2*p[:-1]*r[:-1]/np.maximum(1e-15,p[:-1]+r[:-1])
    cfg["thresholds"]["Unified V2"]=float(t[np.flatnonzero(f1==max(f1))[-1]])
    FIVE_OUT.mkdir(exist_ok=True)
    tmp=FIVE_OUT/"frozen.tmp"
    write_json(tmp,cfg)
    tmp.replace(FIVE_OUT/"frozen.json")
    report("validation",preds,cfg["thresholds"],FIVE_OUT)
    evaluate(FIVE_OUT)
    local90(FIVE_OUT)
    for split in ("validation","test","local90"):
        path=split+"_predictions.csv"
        def baseline(folder):
            return [r for r in csvrows(folder/path) if r["rule"]!="Unified V2"]
        assert baseline(OUT)==baseline(FIVE_OUT), split
    print("WBD and Fusion V1 predictions unchanged.",flush=True)


if __name__=="__main__":
    (OUT/"cache").mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="extract":
        extract(*map(int,sys.argv[2:]))
    elif sys.argv[1]=="fit":
        fit_dev()
    elif sys.argv[1]=="test":
        evaluate()
    elif sys.argv[1]=="local90":
        local90()
    elif sys.argv[1]=="five":
        compare_five()
