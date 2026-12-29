"""Matched ablation: 5 localization rules x 2 feature sets."""
from fusion_windows import OUT,R, RATE,W, np
import csv,json,time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from detection_metrics import match_points
from features_unified import score


def table(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def dataset():
    paths=sorted((OUT/"windows").glob("*.npz"))
    assert len(paths)==3290
    dense=np.empty((101304,2*W+1,5),dtype="f")
    files=[]
    start=0
    for path in paths:
        split,name=path.stem.split("_",1)
        with np.load(path) as z:
            x=z["x"]
            end=start+len(x)
            dense[start:end]=x
            files.append(dict(split=split,name=name,sl=slice(start,end),
                              **{k:z[k] for k in z.files if k!="x"}))
        start=end
    assert start==len(dense)
    return dense,files


def fit(x,y):
    x=x.astype(float)
    mean=x.mean(0)
    std=np.maximum(x.std(0),1e-7)
    clf=LogisticRegression(C=.5,max_iter=1000).fit((x-mean)/std,y)
    w=clf.coef_[0]/std
    return w,float(clf.intercept_[0]-w@mean)


def maxloc(x,w):
    loc=np.empty(len(x),int)
    for i in range(0,len(x),512):
        v=np.einsum("ijk,k->ij",x[i:i+512],w[:5].astype("f"))
        loc[i:i+len(v)]=v.argmax(1)
    return loc


def outputs(ts,values,truth):
    kept=[]
    for j in np.argsort(-values,kind="stable"):
        if all(abs(ts[j]-t)>=.2-1e-10 for t,_ in kept):
            kept.append((ts[j],values[j]))
    # Kept points cannot compete for one label within +/-50ms.
    return [(v,any(abs(t-a)<=.0500000001 for a in truth),t) for t,v in kept]


def metrics(name,split,data):
    labels=np.array([bool(r["truth"]) for r in data])
    values=[r["file_score"] for r in data]
    f,t,_=roc_curve(labels,values,drop_intermediate=False)
    ranked=sorted([p for r in data for p in r["events"]],key=lambda p:-p[0])
    correct=np.cumsum([p[1] for p in ranked])
    cuts=sum(len(r["truth"]) for r in data)
    ends=np.r_[np.diff([p[0] for p in ranked])!=0,True]
    ap=np.sum(np.diff(np.r_[0,correct[ends]])*(correct/np.arange(1,len(ranked)+1))[ends])/cuts
    return dict(split=split,method=name,n=len(data),auc=roc_auc_score(labels,values),
                ap=average_precision_score(labels,values),r05=max(t[f<=.05]),r10=max(t[f<=.10]),
                fpr95=min(f[t>=.95]),boundary_ap=ap)


def main():
    dense,files=dataset()
    print("Loaded",dense.shape,flush=True)
    centers=np.concatenate([r["centers"] for r in files])
    peak=np.concatenate([r["peak"] for r in files])
    train=np.zeros(len(peak),bool)
    y=np.zeros_like(train)
    fixed=[]
    for r in files:
        s=r["sl"]
        r["truth"]=r["truth"].tolist()
        train[s]=r["split"] in ("ADD1","train")
        for t in r["truth"]:
            y[s]|=abs(centers[s]/RATE-t)<=.0500000001
        if r["split"] in ("validation","test"):
            ts=(centers[s]/RATE).tolist()
            for m in match_points(r["truth"],ts,.0500000001):
                fixed.append((s.start+ts.index(m["prediction_s"]),m["truth_s"]))
    assert sum(train)==47056+sum(len(r["peak"]) for r in files if r["split"]=="train")
    print("Training windows",sum(train),"positive",sum(y&train),flush=True)
    ij=np.arange(len(peak))
    locs=np.concatenate([r["loc"] for r in files],axis=1)
    predictions=[]
    summary=[]
    positions=[]
    models={}
    def evaluate(name,loc,values):
        data=[]
        for r in files:
            split=r["split"]
            if split not in ("ADD2","validation","test"):
                continue
            s=r["sl"]
            truth=r["truth"]
            times=np.clip(centers[s]+loc[s]-W,1,round(float(r["duration"])*RATE)-1)/RATE
            vs=values[s]
            if name=="Unified":
                path=R/"feature_study_v1/features"/(r["name"]+".json")
                if split=="ADD2":
                    path=OUT/"unified"/(r["name"]+".json")
                cache=json.loads(path.read_text(encoding="utf8"))
                if split=="ADD2":
                    assert cache["signature"] == unified["signature"]
                pts=score(cache["points"],unified)
                times=np.array([p["time_s"] for p in pts])
                vs=np.array([p["score"] for p in pts])
            events=outputs(times,vs,truth)
            value=float(r["score"]) if name=="WBD" else float(max(vs,default=-1e6))
            data.append(dict(split=split,truth=truth,file_score=value,events=events))
            predictions.append(dict(method=name,split=split,file=r["name"],positive=int(bool(truth)),
                                    file_score=value,events=json.dumps([(float(t),float(v)) for v,_,t in events])))
        for split in ("ADD2","validation","test","local36"):
            block=[r for r in data if r["split"]==split or (split=="local36" and r["split"]!="ADD2")]
            assert len(block)==dict(ADD2=1600,validation=18,test=18,local36=36)[split]
            summary.append(metrics(name,split,block))
        if name not in ("WBD","peak","Unified"):
            before=np.array([abs(centers[i]/RATE-t) for i,t in fixed])*1000
            after=np.array([abs((centers[i]+loc[i]-W)/RATE-t) for i,t in fixed])*1000
            positions.append(dict(method=name,n=len(after),median_ms=np.median(after),mean_ms=np.mean(after),
                                  improved=sum(after<before-1e-7),worse=sum(after>before+1e-7),
                                  **{f"hits{m}":sum(after<=m+1e-7) for m in (1,5,20,50)}))
    unified=json.loads((R/"unified_v2/model.json").read_text(encoding="utf8"))
    for name in ("WBD","peak","Unified"):
        evaluate(name,locs[0],peak)
    for l in range(5):
        for f in (1,2):
            name=f"L{l}-F{f}"
            start=time.perf_counter()
            loc=locs[min(l,3)]
            # Latent max pooling: warm start from L3, alternate 3 training-only
            # selections and refits. The WBD peak is constant within a window.
            for step in range(4 if l==4 else 1):
                x=dense[ij,loc].astype(float)
                if f==2:
                    x=np.column_stack([x,peak])
                w,b=fit(x[train],y[train])
                if l==4 and step<3:
                    loc=maxloc(dense,w)
            start_pred=time.perf_counter()
            if l==4:
                loc=maxloc(dense,w)
            values=dense[ij,loc]@w[:5]+b
            if f==2:
                values+=peak*w[5]
            models[name]=dict(weights=w.tolist(),bias=b,predict_seconds=time.perf_counter()-start_pred)
            evaluate(name,loc,values)
            print(name,round(time.perf_counter()-start,2),flush=True)
    table("metrics",summary)
    table("localization",positions)
    table("predictions",predictions)
    (OUT/"fits.json").write_text(json.dumps(dict(models=models,train_windows=int(train.sum()),
        positive_windows=int(sum(y&train)),feature_seconds=sum(float(r["elapsed"]) for r in files),
        audio_seconds=sum(float(r["duration"]) for r in files)),indent=2),encoding="utf8")


if __name__=="__main__":
    main()
