"""Offline feature cache for the WBD localization ablation."""
import os
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
import sys
import time
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks
from numpy.lib.stride_tricks import sliding_window_view as windows
from features_fusion import residual
from study_wbd_candidates import R, ROOT, rows
from audio_io import read_audio,read_split

OUT=R/"fusion_ablation_v1"
RATE=16000
W=800




def features(y):
    lpc=np.sqrt(residual(y)*np.roll(residual(y[::-1])[::-1],1))
    # Reflect only at recording edges. All branches use the same feature grid.
    x=np.pad(y,401,mode="reflect")
    delta=abs(np.diff(x))
    n=len(y)
    def shift(a,j):
        return a[400+j:400+j+n]
    peak=shift(delta,0)
    iso=np.zeros(n)
    for w,weight in zip((8,16,32,80,160),(1,2,3,2,1)):
        m=maximum_filter1d(delta,w,origin=w//2-1)
        high=np.maximum(shift(m,-1),shift(m,w))
        iso+=weight*np.clip((peak/np.maximum(high,1e-6)-1)/1.8,0,1)/9
    # Count occupied 0.5 ms bins and exact span of competing jumps.
    limit=np.maximum(.5*peak,1e-6)
    occupied=np.zeros(n,dtype=np.int16)
    lo=np.zeros_like(occupied)
    hi=np.zeros_like(occupied)
    offsets=np.arange(-160,161)
    for b in range(-20,21):
        group=offsets[(np.rint(offsets/8)==b)&(offsets!=0)]
        seen=np.zeros(n,bool)
        for j in group:
            hit=shift(delta,j)>=limit
            seen|=hit
            if j<0:
                np.minimum(lo,j,out=lo,where=hit)
            else:
                np.maximum(hi,j,out=hi,where=hit)
        occupied+=seen
    burst=np.clip((occupied-1)/8,0,1)*np.clip(((hi-lo)/16-.5)/4.5,0,1)
    p=np.r_[0.,np.cumsum(x*x)]
    a,b=np.diff(windows(p,801)[:,[0,400,800]],axis=1)[1:n+1].T
    gain=abs(10*np.log10((a+1e-12)/(b+1e-12)))
    e=np.r_[0.,np.cumsum(np.diff(x,n=8)**2)]
    frac=(shift(e,1)-shift(e,-7))/(shift(e,57)-shift(e,-63)+1e-12)
    return np.stack([iso,np.log1p(lpc),frac,burst,np.log1p(gain)],axis=1).astype("f")


def main(worker,total):
    folder=OUT/"windows"
    folder.mkdir(exist_ok=True,parents=True)
    local={r["sample_id"]:r for s in ("train","validation","test") for r in read_split(R/"splits_v1",s)}
    for j,(tag,name,truth,curve,duration,score,_) in enumerate(rows(worker,total)):
        key=local[name]["split"] if tag=="local" else tag
        dest=folder/f"{key}_{name}.npz"
        if dest.exists():
            continue
        path=ROOT/local[name]["file_path"] if tag=="local" else ROOT/"data/external/add2023/extracted/Track2/test/wav"/name
        y,rate,_=read_audio(path)
        assert rate==RATE and abs(len(y)/rate-duration)<.001
        t=time.perf_counter()
        peaks=find_peaks(np.r_[-np.inf,curve,-np.inf])[0]-1
        centers=peaks*320
        idx=centers[:,None]+np.arange(-W,W+1)
        idx=np.clip(idx,1,len(y)-1)
        d=np.diff(y,prepend=y[0])
        third=np.diff(np.pad(y,(2,1),mode="reflect"),n=3)
        loc=[np.full(len(peaks),W),abs(d[idx]).argmax(1),abs(third[idx]).argmax(1)]
        x=features(y)[idx]
        loc.append(x[:,:,1].argmax(1))
        elapsed=time.perf_counter()-t
        assert np.isfinite(x).all()
        tmp=dest.with_suffix(".tmp.npz")
        np.savez(tmp,x=x,loc=loc,centers=centers,peak=np.asarray(curve)[peaks],
                 truth=truth,duration=duration,score=score,elapsed=elapsed)
        tmp.replace(dest)
        if j%50==0:
            print(j,name,round(elapsed,3),flush=True)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
