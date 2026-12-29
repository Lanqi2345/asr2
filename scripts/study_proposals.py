"""Ablate reranking of the same raw high-pass proposals on positive development files."""
import csv
import hashlib
from collections import defaultdict

from study_features import OUT, ROOT, load_rows, read_audio
import numpy as np
from detection_metrics import match_points
from unified_wave import adapt, analyze, ramp, rescore, suppress


def compare(y, rate):
    steps = []
    for start in range(0,len(y),15*rate):
        end = min(len(y),start+15*rate)
        offset = max(0,start-2*rate)
        for p in analyze(y[offset:end+2*rate],rate,offset,len(y)):
            if start <= p["sample"] < end:
                steps.append(rescore(p,y,rate))
    yield "raw", [p["time_s"] for p in steps]
    def values(field):
        return np.asarray([p[field] for p in steps])
    terms = {
        "highpass":.25*ramp(np.log1p(values("highpass_ratio")),np.log(5),np.log(31)),
        "lpc":.20*ramp(values("lpc_ratio"),3,14),
        "isolation":.35*values("multiscale_isolation"),
        "jump":.20*ramp(values("jump_ratio"),3,10),
    }
    for omit in ("none",*terms,"gain_gate","burst"):
        base = sum(term for key,term in terms.items() if key!=omit)
        rel = 1 if omit=="gain_gate" else values("reliability")
        penalty = 1 if omit=="burst" else 1-.35*values("burst")
        changed = [dict(p,absolute_score=float(v)) for p,v in zip(steps,base*rel*penalty)]
        adapt(changed)
        kept = suppress([p for p in changed if p["score"]>0],round(.1*rate))
        yield "full" if omit=="none" else "without_"+omit,[p["time_s"] for p in kept]


def main():
    original=defaultdict(list)
    with (ROOT/"results/unified_v2/candidates.csv").open(encoding="utf-8-sig") as f:
        for p in csv.DictReader(f):
            original[p["sample_id"]].append(float(p["time_s"]))
    totals=defaultdict(lambda:np.zeros(3,dtype=int))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"proposal_checks.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["sample_id","variant","cuts","proposals","hits_2ms","hits_50ms"])
        for row in load_rows():
            if row["split"]!="train" or not row["truth"]:
                continue
            sid=row["sample_id"]
            y,rate,_=read_audio(ROOT/row["file_path"])
            if rate!=16000 or hashlib.sha256(np.rint(y*32768).astype("<i2").tobytes()).hexdigest()!=row["pcm_sha256"]:
                raise ValueError(sid)
            for name,times in compare(y,rate):
                if name=="full" and times!=sorted(original[sid]):
                    raise ValueError("Proposal mismatch "+sid)
                counts=[len(times)]+[len(match_points(row["truth"],times,t)) for t in (.002,.05)]
                totals[name]+=counts
                writer.writerow([sid,name,len(row["truth"]),*counts])
            f.flush()
    for name,counts in totals.items():
        print(name,*counts)


if __name__=="__main__":
    main()
