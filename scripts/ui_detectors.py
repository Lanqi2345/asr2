"""Two independent detectors. Only the selected model is loaded."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json

import numpy as np

from audio_io import ROOT

UNIFIED = "Unified V2"
WBD = "WBD"
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio-inference")
NAMES = {
    "highpass_ratio": "高频异常", "lpc_ratio": "预测残差", "jump_ratio": "幅度跳变",
    "multiscale_isolation": "突变孤立性", "burst": "瞬态密度", "gain_change_db": "增益变化",
    "energy_fraction": "高频能量集中度", "c50_change_db": "混响变化", "wavlm_novelty": "语音特征变化",
}


def version(method):
    folder = ROOT / "scripts"
    if method == WBD:
        files = [ROOT / "results/wbd_validation_v1/settings.json", folder / "features_wbd.py"]
        files.extend(sorted(p for p in (ROOT / "models/wbd").rglob("*")
                            if p.name in {"front.ckpt", "back.ckpt", "wav2vec.ckpt", "CKPT.yaml"}))
    else:
        files = [ROOT / "results/unified_v2/model.json", folder / "features_unified.py",
                 folder / "unified_context.py", folder / "unified_wave.py"]
    return tuple((p, info.st_mtime_ns, info.st_size) for p in files for info in (p.stat(),))


@lru_cache(maxsize=1)
def wbd_model(files):
    import torch
    from features_wbd import load_model

    settings = json.loads(files[0][0].read_text(encoding="utf-8"))
    model, signature = load_model(ROOT / "models/wbd", "cuda" if torch.cuda.is_available() else "cpu")
    if settings["scheme"] != WBD or signature != settings["signature"]:
        raise ValueError("WBD 权重与校准文件不匹配，请检查 models/wbd。")
    return model, float(settings["threshold"])


def run(method, files, y, rate):
    if method == WBD:
        from detection_metrics import detect as peaks
        from features_wbd import analyze
        model, threshold = wbd_model(files)
        score, curve = analyze(model, y, rate)
        times = peaks(np.arange(len(curve)) * .02, curve, threshold, .2) if score >= threshold else []
        points = [dict(t=t, note=f"边界峰值 {curve[round(t/.02)]:.6f}　·　阈值 {threshold:.6f}")
                  for t in times]
        return dict(points=points, evidence=[
            ("录音评分（最高 4 帧均值）", f"{score:.6f}"),
            ("报警阈值", f"{threshold:.6f}"),
            ("最高帧分", f"{curve.max():.6f}"),
        ])

    from features_unified import FULL, detect
    from run_unified import signature
    model = json.loads(files[0][0].read_text(encoding="utf-8"))
    if (model["signature"] != signature() or model["fields"] != list(FULL)
            or model["sample_rate"] != 16000 or not np.isfinite([model["bias"], model["threshold"]]).all()
            or any(len(model[k]) != len(FULL) or not np.isfinite(model[k]).all()
                   for k in ("mean", "scale", "weights")) or min(model["scale"]) <= 0):
        raise ValueError("Unified V2 模型与当前特征不匹配，或模型参数无效。")
    result = detect(y, rate, model)
    points = []
    for p in result["alarms"]:
        ranked = sorted(p["contributions"].items(), key=lambda kv: -kv[1])
        reasons = [f"{NAMES[k]} {value:+.3f}" for k, value in ranked if value > 0][:3]
        note = f"候选得分 {p['score']:.4f}　·　阈值 {result['threshold']:.4f}"
        if reasons:
            note += "\n主要正向贡献　" + "　".join(reasons)
        points.append(dict(t=p["time_s"], note=note))
    candidates = result["candidates"]
    best = max((p["score"] for p in candidates), default=None)
    return dict(points=points, evidence=[
        ("最高候选得分", f"{best:.4f}" if best is not None else "无候选点"),
        ("报警阈值", f"{result['threshold']:.4f}"),
        ("候选点数", str(len(candidates))),
    ])
