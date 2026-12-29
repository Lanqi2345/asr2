"""Fusion and WBD share one cached boundary model."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from math import gcd

import numpy as np

from audio_io import ROOT

UNIFIED = "Unified V2"
WBD = "WBD"
FUSION = "Fusion V1"
FROZEN = ROOT / "results/add_only_five_v1/frozen.json"
# ADD validation (400 edited, 400 genuine), recording recall >= .95 and FPR <= .05.
# Paired with the five-feature frozen models. Never use these cuts in benchmarks.
RISK_CUTS = {
    UNIFIED: (-2.438347000809035, 0.6786463359916324),
    WBD: (0.7609046027064323, 0.9355694577097893),
    FUSION: (-0.31059177662247617, 0.7526517642779229),
}
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio-inference")
NAMES = {
    "highpass_ratio": "高频异常", "lpc_ratio": "预测残差", "jump_ratio": "幅度跳变",
    "multiscale_isolation": "突变孤立性", "burst": "瞬态密度", "gain_change_db": "增益变化",
    "energy_fraction": "高频能量集中度", "c50_change_db": "混响变化", "wavlm_novelty": "语音特征变化",
}


def version(method):
    folder = ROOT / "scripts"
    if method in (WBD, FUSION):
        files = [ROOT / "results/wbd_validation_v1/settings.json", folder / "features_wbd.py"]
        files.extend(sorted(p for p in (ROOT / "models/wbd").rglob("*")
                            if p.name in {"front.ckpt", "back.ckpt", "wav2vec.ckpt", "CKPT.yaml"}))
    else:
        files = [folder / "features_unified.py", folder / "unified_five.py", folder / "unified_wave.py"]
    return tuple((p, info.st_mtime_ns, info.st_size) for p in files for info in (p.stat(),))


@lru_cache(maxsize=1)
def wbd_model(files):
    import torch
    from features_wbd import load_model

    settings = json.loads(files[0][0].read_text(encoding="utf-8"))
    model, signature = load_model(ROOT / "models/wbd", "cuda" if torch.cuda.is_available() else "cpu")
    if settings["scheme"] != WBD or signature != settings["signature"]:
        raise ValueError("WBD 权重与校准文件不匹配，请检查 models/wbd。")
    return model


@lru_cache(maxsize=1)
def frozen_config(modified_ns):
    cfg = json.loads(FROZEN.read_text(encoding="utf-8"))
    return cfg["models"], cfg["thresholds"]


def run_system(method, files, y, rate, cache=None):
    """Grade the recording once. Points are ungraded review markers."""
    low, high = RISK_CUTS[method]
    result = run(method, files, y, rate, cache, point_cut=low)
    chart = result["chart"]
    score = result["score"]
    if score is None:
        risk = "unscored"
    elif score >= high:
        risk = "high"
    elif score >= low:
        risk = "medium"
    else:
        risk = "low"
    chart["high"] = high
    result["risk"] = risk
    return result


def run(method, files, y, rate, cache=None, *, point_cut=None):
    if not FROZEN.is_file():
        raise ValueError(f"缺少 ADD 冻结参数 {FROZEN}")
    models, thresholds = frozen_config(FROZEN.stat().st_mtime_ns)
    threshold = float(thresholds[method] if point_cut is None else point_cut)
    if not np.isfinite(threshold):
        raise ValueError("检测阈值无效")
    if method in (WBD, FUSION):
        from features_wbd import analyze
        if rate != 16000:
            from scipy.signal import resample_poly
            d = gcd(rate, 16000)
            y = resample_poly(y, 16000 // d, rate // d)
        # Cache only this track's frame scores, never its method-specific decisions.
        if cache is None:
            cache = {}
        if cache.get("version") != files:
            score, curve = analyze(wbd_model(files), y, 16000)
            cache.update(version=files, score=score, curve=curve)
        score, curve = cache["score"], cache["curve"]
        if method == FUSION:
            from features_fusion import detect_from_curve
            return detect_from_curve(y, curve, classifier=models[FUSION], threshold=threshold)

        from detection_metrics import detect as peaks
        step = .02
        times = peaks(np.arange(len(curve)) * step, curve, threshold, .2) if score >= threshold else []
        points = [dict(t=t, note=f"辅助定位 · 边界峰值 {curve[round(t/step)]:.6f}")
                  for t in times]
        chart = dict(kind="frames", step=step, threshold=threshold, scores=curve.tolist(),
                     top=np.sort(np.argpartition(curve, -4)[-4:]).tolist())
        return dict(points=points, chart=chart, score=float(score), evidence=[
            ("录音评分（最高 4 帧均值）", f"{score:.6f}"),
            ("最高帧分", f"{curve.max():.6f}"),
        ])

    from unified_five import FIELDS, detect
    model = dict(models[UNIFIED], threshold=threshold)
    if (model["fields"] != list(FIELDS) or not np.isfinite(model["bias"])
            or any(len(model[k]) != len(FIELDS) or not np.isfinite(model[k]).all()
                   for k in ("mean", "scale", "weights")) or min(model["scale"]) <= 0):
        raise ValueError("声学模型与当前特征不匹配，或模型参数无效。")
    result = detect(y, rate, model)
    points = []
    for p in result["alarms"]:
        note = f"候选得分 {p['score']:.4f}"
        points.append(dict(t=p["time_s"], note=note))
    candidates = sorted(result["candidates"], key=lambda p: p["time_s"])
    best = max((p["score"] for p in candidates), default=None)
    # Show the same five standardized terms used to score each candidate.
    chart = dict(kind="candidates", threshold=result["threshold"],
                 labels=[NAMES[k] for k in FIELDS],
                 times=[p["time_s"] for p in candidates],
                 scores=[p["score"] for p in candidates],
                 terms=[[p["contributions"][k] for k in FIELDS]
                        for p in candidates])
    return dict(points=points, chart=chart, score=best, evidence=[
        ("最高候选得分", f"{best:.4f}" if best is not None else "无候选点"),
        ("候选点数", str(len(candidates))),
    ])
