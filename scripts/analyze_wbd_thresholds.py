"""Offline paired threshold sweep on the fixed ADD splice sample."""
import csv
import json
from pathlib import Path

import numpy as np
from detection_metrics import detect, match_points

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/add23_splice_v1/1600"
OUT = DATA / "wbd_thresholds"
CACHE = ROOT / "results/add23_study_v1/cache"


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    with (DATA / "predictions.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "WBD"]
    assert len(rows) == len({r["file"] for r in rows}) == 1600
    base = float(rows[0]["threshold"])
    scores = {g: [] for g in ("real","fake1","fake2")}
    peaks, hits, supported, normal_peaks = [], [], [], []
    retained = []
    cuts = 0
    for r in rows:
        item = json.loads((CACHE / Path(r["file"]).with_suffix(".json")).read_text(encoding="utf8"))
        curve = np.asarray(item["curve"])
        s = float(np.mean(np.sort(curve)[-4:]))
        truth = json.loads(r["truth"])
        cuts += len(truth)
        assert s == float(r["score"]) and base == float(r["threshold"]) == item["threshold"]
        scores[r["group"]].append(s)
        times = np.arange(len(curve)) * .02
        selected = detect(times, curve, 0, .2)
        # Lower thresholds only add weaker peaks. A peak requires both gates.
        active = sorted([(min(s, curve[round(t/.02)]), t) for t in selected], reverse=True)
        original = sorted(t for v,t in active if v >= base)
        assert original == json.loads(r["times"]) and (s >= base) == (r["alarm"] == "True")
        matched = len(match_points(truth,original,.0500000001))
        assert matched == int(r["hits"])
        retained.append((s,len(original),matched,int(matched>0)))
        pred, last = [], 0
        for v,t in active:
            peaks.append(v)
            if r["group"] == "real":
                normal_peaks.append(v)
            if last == len(truth):
                continue
            pred.append(t)
            n = len(match_points(truth,pred,.0500000001))
            if n > last:
                hits.append(v)
                if not last:
                    supported.append(v)
                last = n
    assert [len(a) for a in scores.values()] == [800,400,400] and cuts == 1952
    scores["splice"] = scores["fake1"] + scores["fake2"]
    q = [0,.01,.05,.10,.25,.50,.75,.90,.95,.99,1]
    stats = [dict(group=g, mean=np.mean(a), **{f"p{int(p*100)}":np.quantile(a,p) for p in q})
             for g,a in scores.items()]
    save("distribution",stats)
    bins = np.linspace(0,1,51)
    hist = {g:np.histogram(a,bins)[0] for g,a in scores.items()}
    save("histogram",[dict(low=bins[i],high=bins[i+1],**{g:a[i] for g,a in hist.items()})
                      for i in range(50)])
    thresholds = np.unique(np.r_[np.arange(1001)/1000,base,peaks,scores["real"],scores["splice"]])
    def count(values):
        return len(values)-np.searchsorted(np.sort(values),thresholds)
    tp,fp = count(scores["splice"]),count(scores["real"])
    pt,pa = count(hits),count(peaks)
    metrics = dict(threshold=thresholds,tp=tp,fp=fp,fn=800-tp,tn=800-fp,
                   recall=tp/800,fpr=fp/800,precision=tp/np.maximum(1,tp+fp),
                   accuracy=(tp+800-fp)/1600,f1=2*tp/(800+tp+fp),
                   single_recall=count(scores["fake1"])/400,double_recall=count(scores["fake2"])/400,
                   hit_files=count(supported),point_tp=pt,point_fp=pa-pt,point_fn=cuts-pt,
                   normal_peaks=count(normal_peaks),point_f1=2*pt/(cuts+pa))
    sweep = [dict(zip(metrics,values)) for values in zip(*metrics.values())]
    save("sweep",sweep)
    choices = {"current":base, **{str(t):t for t in (.6,.7,.75,.8,.85,.9,.925,.95,.97,.98,.99)},
               "max_file_f1":thresholds[metrics["f1"].argmax()],
               "max_point_f1":thresholds[metrics["point_f1"].argmax()]}
    for target in (.95,.90):
        choices[f"recall_{target}"] = thresholds[metrics["recall"]>=target][-1]
    for cap in (.10,.05,.01):
        choices[f"fpr_{cap}"] = thresholds[metrics["fpr"]<=cap][0]
    summary = [dict(choice=k,**sweep[np.searchsorted(thresholds,t)]) for k,t in choices.items()]
    save("summary",summary)
    separate = []
    for k,t in choices.items():
        if t < base:
            continue
        alarms,correct,files = np.array([x[1:] for x in retained if x[0]>=t]).sum(axis=0)
        separate.append(dict(choice=k,file_threshold=t,peak_threshold=base,
                             hit_files=files,point_tp=correct,point_fp=alarms-correct,
                             point_fn=cuts-correct,point_f1=2*correct/(cuts+alarms)))
    save("separate_gates",separate)
    for r in summary:
        print(r["choice"],round(r["threshold"],7),r["fp"],r["fn"],round(r["f1"],4),round(r["point_f1"],4))
    plot(hist,bins,metrics,base)


def plot(hist,bins,m,base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#cbd5df","text.color":"#193447"})
    fig,axes = plt.subplots(2,1,figsize=(11,8),layout="constrained")
    teal,orange,blue = "#007d73","#d5592b","#3157a5"
    for g,label,c in [("real","正常录音",teal),("splice","拼接录音",orange)]:
        axes[0].stairs(hist[g]/8,bins,fill=True,alpha=.58,color=c,label=label)
    axes[0].set(title="WBD 录音分数分布   ·   每组 800 条，每格 0.02",ylabel="组内占比 (%)",xlabel="最高四帧平均分")
    for k,label,c in [("recall","召回率",teal),("fpr","误报率",orange),("f1","录音 F1",blue),
                      ("point_f1","定位 F1 (±50 ms)","#8561ad")]:
        axes[1].plot(m["threshold"],m[k],label=label,color=c,lw=2)
    axes[1].set(title="阈值敏感性   ·   同步调整录音和边界峰值阈值",xlabel="阈值",ylim=(0,1.04))
    for ax in axes:
        ax.axvline(base,ls="--",color="#586474",label=f"当前 {base:.4f}")
        ax.set(xlim=(0,1),xticks=np.linspace(0,1,11))
        ax.grid(axis="y",alpha=.16)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=5,frameon=False)
    fig.savefig(OUT/"sensitivity.png",dpi=150)


if __name__ == "__main__":
    main()
