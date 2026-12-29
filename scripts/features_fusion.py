"""Fusion V1: frozen L3-F2 linear margins, on refined WBD peaks."""
from math import gcd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
from scipy.signal import find_peaks, resample_poly

# Exported from fusion_ablation_v1/fits.json. Scaling is folded into weights.
WEIGHTS = np.array([3.1949504237848285, -0.018993899971506016, 0.10946326411704534,
                    0.6127690838314063, 0.47312531866301805, 5.238773360451813])
BIAS = -6.383107314750414
LABELS = ["突变孤立性", "LPC 预测残差", "高频能量集中度", "瞬态密度", "增益变化", "WBD 峰值"]
RATE, RADIUS = 16000, 800
# Provisional review bands in raw linear units, not probabilities.
REVIEW, HIGH = -2., 0.


def residual(y):
    # One 12th-order LPC fit per 32-sample block, based on preceding 25 ms.
    x=np.pad(y,(400,32),mode="reflect")
    blocks=windows(x,432)[::32]
    h=blocks[:,:400]
    r=np.stack([np.einsum("ij,ij->i",h[:,k:],h[:,:400-k]) for k in range(13)],1)
    r[:,0]+=np.maximum(1e-9,.001*r[:,0])
    lag=np.arange(12)
    a=np.linalg.solve(r[:,abs(lag[:,None]-lag)],r[:,1:,None])[:,:,0]
    e=blocks[:,12:]-np.einsum("ijk,ik->ij",windows(blocks,13,axis=1)[:,:,:12],a[:,::-1])
    scale=np.maximum(np.sqrt(np.mean(e[:,:388]**2,axis=1)),2/32768)
    return np.minimum(abs(e[:,388:]/scale[:,None]).ravel()[:len(y)],40)


def sparse(y,idx):
    lpc=np.log1p(np.sqrt(residual(y)*np.roll(residual(y[::-1])[::-1],1))).astype("f")
    loc=lpc[idx].argmax(1)
    i=idx[np.arange(len(idx)),loc]
    x=np.pad(y,401,mode="reflect")
    d=abs(np.diff(x))
    offsets=np.arange(-160,161)
    delta=d[i[:,None]+400+offsets]
    peak=delta[:,160].copy()
    delta[:,160]=0
    iso=0
    for w,weight in zip((8,16,32,80,160),(1,2,3,2,1)):
        high=delta[:,160-w:161+w].max(1)
        iso+=weight*np.clip((peak/np.maximum(high,1e-6)-1)/1.8,0,1)/9
    strong=delta>=np.maximum(.5*peak,1e-6)[:,None]
    occupied=np.add.reduce([strong[:,np.rint(offsets/8)==b].any(1) for b in range(-20,21)])
    span=np.ptp(strong*offsets,axis=1)
    burst=np.clip((occupied-1)/8,0,1)*np.clip((span/16-.5)/4.5,0,1)
    p=np.r_[0.,np.cumsum(x*x)]
    gain=abs(10*np.log10((p[i+401]-p[i+1]+1e-12)/(p[i+801]-p[i+401]+1e-12)))
    e=np.r_[0.,np.cumsum(np.diff(x,n=8)**2)]
    frac=(e[i+401]-e[i+393])/(e[i+457]-e[i+337]+1e-12)
    return loc,np.stack([iso,lpc[i],frac,burst,np.log1p(gain)],axis=1).astype("f")


def candidates(y, curve, weights=WEIGHTS, bias=BIAS):
    peaks = find_peaks(np.r_[-np.inf, curve, -np.inf])[0]-1
    best = {}
    # Align both ends with the forward and backward 32-sample LPC grids.
    block = 10 * RATE
    offsets = np.arange(-RADIUS, RADIUS+1)
    for start in range(0, len(y), block):
        lo, hi = np.searchsorted(peaks, [start//320, (start+block)//320])
        frames = peaks[lo:hi]
        if not len(frames):
            continue
        left = max(0, start-1600)
        right = min(len(y), start+block+1600+len(y)%32)
        idx = np.clip(frames[:,None]*320 + offsets, 1, len(y)-1)-left
        loc, acoustic = sparse(y[left:right], idx)
        samples = idx[np.arange(len(frames)),loc]+left
        features = np.column_stack([acoustic,curve[frames]])
        terms = features * weights
        scores = features @ weights + bias
        if not np.isfinite(scores).all():
            raise ValueError("融合评分异常")
        for i,sample in enumerate(samples):
            row = (float(scores[i]), int(sample), int(frames[i]), terms[i].tolist())
            if sample not in best or row[0] > best[sample][0]:
                best[sample] = row
    return sorted(best.values(), key=lambda x:x[1])


def detect(model, y, rate):
    from features_wbd import analyze
    if rate != RATE:
        d = gcd(rate,RATE)
        y = resample_poly(y,RATE//d,rate//d)
    _, curve = analyze(model,y,RATE)
    return detect_from_curve(y,curve)


def detect_from_curve(y, curve, *, classifier=None, threshold=None):
    """Run the production fusion stages on 16 kHz audio and its WBD frames."""
    if len(curve) != len(y)//320 or not np.isfinite(curve).all():
        raise ValueError("WBD 评分曲线与录音不匹配")
    # Only the historical comparison script uses the original review bands.
    if classifier is None and threshold is None:
        rows = candidates(y, curve)
        cut = REVIEW
    else:
        weights = np.asarray(classifier["weights"], dtype=float)
        bias = float(classifier["bias"])
        cut = float(threshold)
        if weights.shape != (len(LABELS),) or not np.isfinite(np.r_[weights, bias, cut]).all():
            raise ValueError("深度融合模型参数与六项特征不匹配")
        rows = candidates(y, curve, weights, bias)
    if not rows:
        raise ValueError("没有有效的 WBD 候选点")
    kept = {}
    gap = RATE//5
    for score,sample,frame,_ in sorted(rows,key=lambda r:(-r[0],r[2])):
        if score < cut:
            break
        bucket = sample//gap
        if any(abs(sample-kept[k][0])<gap for k in range(bucket-1,bucket+2) if k in kept):
            continue
        point = dict(t=sample/RATE, note=f"融合分 {score:.4f} · WBD 峰值 {curve[frame]:.4f}")
        if classifier is None:
            point["level"] = "高风险" if score >= HIGH else "中风险"
        kept[bucket] = (sample, point)
    points = [p for _,p in sorted(kept.values())]
    top = max(r[0] for r in rows)
    chart = dict(kind="fusion", labels=LABELS, threshold=cut,
                 times=[r[1]/RATE for r in rows], scores=[r[0] for r in rows],
                 terms=[r[3] for r in rows], peaks=[float(curve[r[2]]) for r in rows])
    if classifier is not None:
        chart.update(curve=curve.tolist(), step=.02, peakFrames=[r[2] for r in rows])
        return dict(points=points, chart=chart, score=top, evidence=[
            ("最高融合分", f"{top:.4f}"),
            ("精定位候选点", str(len(rows)))])
    risk = "高风险" if top >= HIGH else "中风险" if top >= REVIEW else "低风险"
    chart["high"] = HIGH
    return dict(points=points, risk=risk, chart=chart, evidence=[
        ("最高融合分", f"{top:.3f}"), ("高风险位置", str(sum(p["level"]=="高风险" for p in points))),
        ("中风险位置", str(sum(p["level"]=="中风险" for p in points)))])
