"""Paired source-cluster bootstrap on ADD2 and operating points."""
from evaluate_fusion import OUT,R,table,csv,np,json
from sklearn.metrics import roc_curve
from collections import defaultdict


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    rec=defaultdict(dict)
    for r in read(OUT/"predictions.csv"):
        if r["split"]=="ADD2":
            rec[r["method"]][r["file"]]=r
    manifest=read(R/"wbd_dual_holdout_v1/sample.csv")
    names=[r["file"] for r in manifest]
    y=np.array([r["group"]!="real" for r in manifest])
    sources=[r["source_name"].split("_")[0] for r in manifest]
    groups,idx=np.unique(sources,return_inverse=True)
    rng=np.random.default_rng(87)
    counts=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)[:,idx]
    curves={}
    alarms=[]
    for method,data in rec.items():
        if method=="Unified" and len(data)<len(names):
            continue
        values=np.array([float(data[n]["file_score"]) for n in names])
        order=np.argsort(values)
        ends=np.r_[np.diff(values[order])>0,True]
        pos=np.cumsum((counts*y)[:,order],axis=1)[:,ends]
        neg=np.cumsum((counts*~y)[:,order],axis=1)[:,ends]
        curves[method]=(np.diff(pos,axis=1,prepend=0)*(neg+np.column_stack(
            [np.zeros(len(neg)),neg[:,:-1]]))).sum(1)/(2*pos[:,-1]*neg[:,-1])
        # Diagnostic operating point on this ROC, not a deployable threshold.
        f,t,th=roc_curve(y,values,drop_intermediate=False)
        cutoff=th[np.flatnonzero(t>=.95)[0]]
        minutes=points=0
        for row in manifest:
            if row["group"]=="real":
                minutes+=(int(row["size"])-44)/32000/60
                r=data[row["file"]]
                if float(r["file_score"])>=cutoff:
                    points+=sum(v>=cutoff for _,v in json.loads(r["events"]))
        alarms.append(dict(method=method,negative_minutes=minutes,false_points=points,per_minute=points/minutes))
    result=[]
    for name in curves:
        for ref in ("WBD","peak","L3-F2",name[:3]+"F1"):
            if ref not in curves or name==ref:
                continue
            a,b=np.quantile(curves[name]-curves[ref],[.025,.975])
            result.append(dict(method=name,reference=ref,low=a,high=b))
    table("intervals",result)
    table("alarms95",alarms)


if __name__=="__main__":
    main()
