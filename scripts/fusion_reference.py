"""Fill missing frozen Unified features on the second ADD batch only."""
import sys
import csv
import hashlib
from fusion_windows import R,ROOT,OUT,read_audio
import study_features as study
from audio_io import write_json


def main(worker,total):
    import torch
    torch.set_num_threads(2)
    folder=OUT/"unified"
    folder.mkdir(exist_ok=True)
    with (R/"wbd_dual_holdout_v1/sample.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    for i,r in enumerate(rows[worker::total]):
        dest=folder/(r["file"]+".json")
        if dest.exists():
            continue
        path=ROOT/"data/external/add2023/extracted/Track2/test/wav"/r["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
        y,rate,_=read_audio(path)
        points=study.extract(y,rate)
        tmp=dest.with_suffix(".tmp")
        write_json(tmp,dict(points=points,sha256=r["sha256"],signature=study.signature()))
        tmp.replace(dest)
        if i%25==0:
            print(worker,i,flush=True)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
