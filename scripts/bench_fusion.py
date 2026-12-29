"""Compare fusion inference costs, keeping trained weights unchanged."""
from fusion_windows import OUT, ROOT, R, W, np, residual, features, read_audio, read_split
from evaluate_fusion import maxloc, outputs, table
import json
from time import perf_counter as now


from features_fusion import sparse


def main():
    fits=json.loads((OUT/"fits.json").read_text())["models"]
    local=read_split(R/"splits_v1","test")
    paths=[("test_"+r["sample_id"],ROOT/r["file_path"]) for r in local]
    add=sorted((OUT/"windows").glob("ADD2_*.npz"))
    paths.extend((p.stem,ROOT/"data/external/add2023/extracted/Track2/test/wav"/p.stem[5:])
                 for p in add[::40])
    results=[]
    for j,(name,path) in enumerate(paths):
        y,_,_=read_audio(path)
        with np.load(OUT/"windows"/(name+".npz")) as z:
            centers,peak,ref,original=z["centers"],z["peak"],z["x"],z["loc"][3]
        times={}
        for method in (["L3","L4","L3_dense"] if j%2 else ["L3_dense","L4","L3"]):
            m=fits[method[:2]+"-F2"]
            w=np.array(m["weights"])
            start=now()
            idx=np.clip(centers[:,None]+np.arange(-W,W+1),1,len(y)-1)
            if method=="L3":
                loc,x=sparse(y,idx)
            else:
                dense=features(y)[idx]
                loc=maxloc(dense,w) if method=="L4" else dense[:,:,1].argmax(1)
                x=dense[np.arange(len(loc)),loc]
            values=x@w[:5]+m["bias"]+peak*w[5]
            outputs(idx[np.arange(len(loc)),loc]/16000,values,[])
            times[method]=now()-start
            np.testing.assert_array_equal(loc,original if method!="L4" else maxloc(ref,w))
            np.testing.assert_allclose(x,ref[np.arange(len(loc)),loc],atol=1e-6)
        results.append(dict(name=name,duration=len(y)/16000,peaks=len(peak),**times))
        if j%10==0:
            print(j,times,flush=True)
    table("bench",results)
    for block in (results[:18],results[18:],results):
        print(len(block),{k:round(sum(r[k] for r in block),4) for k in results[0] if k!="name"})


if __name__=="__main__":
    main()
