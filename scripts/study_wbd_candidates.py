"""Candidate recall from cached WBD curves, without any recording gate."""
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from detection_metrics import detect, match_points

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "wbd_candidates_v1"
BASE = json.loads((R/"wbd_validation_v1/settings.json").read_text(encoding="utf8"))
TH = (0,.001,.005,.01,.02,.03,.05,.075,.1,.15,.2,.25,.3,.4,.5,BASE["threshold"],.6,.7,.8,.87,.9)
MS = (20,50,100)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(worker=0,total=1):
    used = set()
    for tag,src,cache in [
        ("ADD1",R/"add23_splice_v1/1600/predictions.csv",R/"add23_study_v1/cache"),
        ("ADD2",R/"wbd_dual_holdout_v1/sample.csv",R/"wbd_dual_holdout_v1/cache")]:
        with src.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("method","WBD") != "WBD":
                    continue
                name = r["file"]
                assert name not in used
                used.add(name)
                if (len(used)-1)%total!=worker:
                    continue
                d = load(cache/Path(name).with_suffix(".json"))
                if tag == "ADD2":
                    assert d["sha256"] == r["sha256"] and d["signature"] == BASE["signature"]
                yield tag,name,json.loads(r["truth"]),d["curve"],d.get("duration", (int(r.get("size",44))-44)/32000),float(r.get("score",d.get("score"))),[p["time_s"] for p in d.get("points",[])]
    for stage in ("train54","validation","test"):
        data = load(R/f"wbd_{stage}_v1/WBD_{stage}.json")
        assert data["signature"] == BASE["signature"]
        for r in data["records"]:
            used.add(r["sample_id"])
            if (len(used)-1)%total!=worker:
                continue
            yield "local",r["sample_id"],r["truth_times"],r["frame_scores"],r["duration_s"],r["score"],[]


def hits(truth,times,ms=50):
    return len(match_points(truth,times,ms/1000+1e-10))


def main():
    OUT.mkdir(exist_ok=True)
    stats = defaultdict(Counter)
    baseline = Counter()
    for tag,name,truth,curve,duration,score,wave in rows():
        c = np.array(curve)
        assert np.isfinite(c).all() and abs(np.mean(np.sort(c)[-4:])-score)<1e-8
        assert abs(len(c)*.02-duration)<.0201
        t = np.arange(len(c))*.02
        if tag == "ADD1":
            baseline.update(wave=len(wave),wave_hits=hits(truth,wave))
        for gap in (0,60,100,200):
            peaks = detect(t,c,0,gap/1000)
            values = [(p,c[round(p/.02)]) for p in peaks]
            if gap == 200 and score >= BASE["threshold"]:
                baseline[tag] += hits(truth,[p for p,v in values if v>=BASE["threshold"]])
            for th in TH:
                chosen = [p for p,v in values if v>=th]
                a = stats[tag,gap,th]
                a.update(n=1,duration=duration,cuts=len(truth),count=len(chosen))
                if truth:
                    h = [hits(truth,chosen,m) for m in MS]
                    a.update(positive=1,any_hit=int(h[1]>0),all_hit=int(h[1]==len(truth)),
                             h20=h[0],h50=h[1],h100=h[2])
                if tag == "ADD1":
                    extra = [x for x in wave if all(abs(x-p)>.05 for p in chosen)]
                    a.update(extra=len(extra),union_hits=hits(truth,chosen+extra))
    print(baseline,flush=True)
    assert baseline == dict(ADD1=1300,ADD2=1411,local=55,wave=44258,wave_hits=1679)
    for gap in (0,60,100,200):
        for th in TH:
            stats["ADD",gap,th] = stats["ADD1",gap,th]+stats["ADD2",gap,th]
    result = []
    for (tag,gap,th),a in stats.items():
        assert a["n"] == {"local":90,"ADD":3200}.get(tag,1600)
        result.append(dict(dataset=tag,gap_ms=gap,threshold=th,files=a["n"],cuts=a["cuts"],
                           candidates=a["count"],per_second=a["count"]/a["duration"],
                           per_file=a["count"]/a["n"],hits50=a["h50"],
                           **{f"coverage{m}":a[f"h{m}"]/a["cuts"] for m in MS},
                           hit_files=a["any_hit"],complete_files=a["all_hit"],positives=a["positive"],
                           extra_wave=a["extra"] if tag=="ADD1" else None,
                           union_hits=a["union_hits"] if tag=="ADD1" else None))
    with (OUT/"coverage.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    for r in result:
        if r["gap_ms"]==0 and r["dataset"] in ("ADD","local"):
            print(r["dataset"],round(r["threshold"],4),r["candidates"],round(r["per_second"],2),
                  *[round(r["coverage"+str(ms)]*100,1) for ms in MS],r["hit_files"])


if __name__ == "__main__":
    main()
