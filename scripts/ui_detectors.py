"""Run project detectors on the same decoded channel. No labels enter this module."""
from contextlib import ExitStack
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from detection_metrics import detect
from features_g import detect_g
from features_g2 import detect_g2
from features_g3 import scan_g3
from features_g4 import scan_g4
from features_g5 import DEFAULT_THRESHOLD, scan_g5
from run_g import ROOT
from features_hi import MODELS, DEFAULTS, RATE, analyze, backend

UNIFIED = "Unified V2"

NAMES = {
    "A": "背景噪声", "B": "多维特征", "C": "多尺度融合",
    "D": "随机森林", "E": "随机森林＋自然突变", "F": "声学连续性",
    "G": "双向预测", "G2": "断裂与环境双分支", "G3": "波形断裂",
    "G4": "多尺度孤立度",
    "G5": "双向预测与高阶差分",
    "H": "WavLM 声学特征变化", "I": "Brouhaha 环境一致性",
    "J": "G4 与 G5 联合复核",
    UNIFIED: "波形、C50 与 WavLM 融合",
}
G_SCANS = {"G": detect_g, "G2": detect_g2, "G3": scan_g3, "G4": scan_g4, "G5": scan_g5}
RESULTS = ROOT / "results"
AE = RESULTS / "detection_fit_v1/detectors.joblib"
F_DIR = RESULTS / "f_fit_v1"


def settings_path(scheme):
    folder = "g_validation_v2" if scheme == "G" else f"{scheme.lower()}_validation_v1"
    return RESULTS / folder / "settings.json"


def assets(scheme):
    if scheme == UNIFIED:
        return [RESULTS / "unified_v2/model.json"] + [
            Path(__file__).with_name(f"features_{s}.py") for s in ("g", "g2", "g3", "g4", "hi", "unified")]
    if scheme == "J":
        return [settings_path(scheme)] + [Path(__file__).with_name(f"features_{s}.py")
                                          for s in ("j", "g", "g2", "g3", "g4", "g5")]
    if scheme in MODELS:
        return [settings_path(scheme), Path(__file__).with_name("features_hi.py")]
    if scheme in G_SCANS:
        return [settings_path(scheme)]
    if scheme == "F":
        return [F_DIR / "settings.json", F_DIR / "forest_f.joblib"]
    return [AE]


def unified_model():
    from features_unified import FULL
    from run_unified import signature
    data = assets(UNIFIED)[0].read_bytes()
    model = json.loads(data)
    if (model["signature"] != signature() or model["fields"] != list(FULL)
            or model["sample_rate"] != RATE or not np.isfinite([model["threshold"], model["bias"]]).all()
            or any(len(model[k]) != len(FULL) or not np.isfinite(model[k]).all()
                   for k in ("mean", "scale", "weights")) or min(model["scale"]) <= 0):
        raise ValueError("Unified V2 模型与特征代码不匹配或参数无效")
    return model, hashlib.sha256(data).hexdigest()


def unified_result(y, rate):
    from features_unified import detect as detect_unified
    model, digest = unified_model()
    output = detect_unified(y, rate, model)
    points = output["candidates"]
    for p in points:
        p["sample"] = round(p["time_s"] * RATE)
    return dict(candidates=points, rate=RATE, threshold=model["threshold"], merge_s=.1,
                origin="分组校准", environment_hints=[], model_sha256=digest,
                bias=model["bias"], c50_available_count=output["c50_available_count"])


def fingerprint(scheme):
    return tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else None
                 for p in assets(scheme))


def native_settings(scheme):
    path = settings_path(scheme)
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if cfg.get("scheme", "G") != scheme:
            raise ValueError(f"校准文件与方案不符 {path.name}")
        threshold, merge = cfg["threshold"], cfg["merge_s"]
        if not np.isfinite([threshold, merge]).all() or threshold < 0 or merge <= 0:
            raise ValueError(f"阈值或最小间隔无效，请检查 {path}")
        origin = "校准"
    else:
        threshold = {"G": 2.5, "G2": .60, "G3": .45, "G4": .45, "G5": DEFAULT_THRESHOLD}[scheme]
        merge = .2 if scheme == "G" else .1
        origin = "默认"
    return threshold, merge, origin


def native(scheme, y, rate):
    threshold, merge, origin = native_settings(scheme)
    result = G_SCANS[scheme](y, rate, merge)
    candidates, hints = result if isinstance(result, tuple) else (result, [])
    return dict(candidates=candidates, environment_hints=hints, rate=rate,
                threshold=threshold, merge_s=merge, origin=origin)


def run_selected(y, rate, schemes, existing=None, status=None):
    """Reuse the temporary WAV and A–E features within this request."""
    with ExitStack() as stack:
        artifact = shared = wav = None
        computed = dict(existing or {})
        for scheme in schemes:
            try:
                if status and (scheme == UNIFIED or scheme in MODELS):
                    if len(y) < 2 * rate or np.std(y) < 1e-7:
                        raise ValueError("请使用至少 2 秒且包含有效声音的录音")
                    required = ("I", "H") if scheme == UNIFIED else (scheme,)
                    for part in required:
                        status(scheme, f"正在加载 {MODELS[part]}")
                        backend(part)  # cached by features_hi, reused during inference
                    status(scheme, f"模型已就绪，正在分析 {len(y)/rate:.1f} 秒音频")
                if scheme == UNIFIED:
                    result = unified_result(y, rate)
                elif scheme == "J":
                    from features_j import combine, join
                    cfg = json.loads(settings_path("J").read_text(encoding="utf-8"))
                    def source_points(s, merge):
                        item = computed.get(s)
                        if item and item["merge_s"] == merge and item["version"] == fingerprint(s):
                            return item["candidates"]
                        return G_SCANS[s](y, rate, merge)[0]
                    points = join(source_points("G4", cfg["merge_s"]), source_points("G5", cfg["g5_merge_s"]))
                    result = dict(candidates=list(combine(points, cfg)), rate=rate, environment_hints=[],
                                  threshold=1., merge_s=cfg["merge_s"], origin="联合校准")
                elif scheme in MODELS:
                    from run_hi import settings
                    path = settings_path(scheme)
                    threshold, merge = DEFAULTS[scheme]
                    if path.is_file():
                        cfg = settings(scheme, path)
                        threshold, merge = cfg["threshold"], cfg["merge_s"]
                    points, curve = analyze(y, rate, scheme, merge)
                    result = dict(candidates=points, curve=curve, rate=16000,
                                  environment_hints=[], threshold=threshold, merge_s=merge,
                                  origin="录音级校准" if path.is_file() else "未校准")
                elif scheme in G_SCANS:
                    result = native(scheme, y, rate)
                    computed[scheme] = dict(result, version=fingerprint(scheme))
                else:
                    import joblib
                    from run_detection import code_hashes, digest, score_rows

                    if wav is None:
                        # F accepts only paths inside the project.
                        temp = stack.enter_context(tempfile.TemporaryDirectory(
                            dir=ROOT if "F" in schemes else None, prefix=".ui-audio-"))
                        divisor = math.gcd(16000, rate)
                        samples = y if rate == 16000 else resample_poly(y, 16000 // divisor, rate // divisor)
                        path = Path(temp) / "analysis.wav"
                        sf.write(path, samples, 16000, subtype="PCM_16")
                        wav = path
                    row = {"sample_id": "upload", "file_path": str(wav)}
                    if scheme == "F":
                        from run_f import features_for, score

                        cfg = json.loads((F_DIR / "settings.json").read_text(encoding="utf-8"))
                        if digest(Path(__file__).with_name("features_f.py")) != cfg["feature_code_sha256"]:
                            raise ValueError("F 特征代码已变化，请重新训练。")
                        feature = features_for([row])
                        model = joblib.load(F_DIR / "forest_f.joblib")
                        scores = score(model, feature, cfg["feature_names"])["upload"]
                        threshold = cfg["threshold"]
                    else:
                        from detection_features import FeatureConfig, extract

                        if artifact is None:
                            # Only project-owned model files, never the uploaded file.
                            artifact = joblib.load(AE)
                        if artifact["code_hashes"] != code_hashes():
                            raise ValueError("A～E 检测代码已变化，请重新训练。")
                        if shared is None:
                            shared = {"upload": extract(wav, FeatureConfig(**artifact["feature_config"]))}
                        cfg, feature = artifact, shared
                        scores = score_rows(scheme, [row], feature, cfg)["upload"]
                        threshold = cfg["thresholds"][scheme]
                    times = feature["upload"]["times"]
                    # Suppression processes higher peaks first, so later filtering
                    # by any threshold gives the same peaks as detect(threshold).
                    peaks = detect(times, scores, -np.inf, cfg["merge_s"])
                    candidates = [dict(time_s=t, sample=round(t * 16000),
                                       score=float(scores[np.searchsorted(times, t)])) for t in peaks]
                    result = dict(candidates=candidates, environment_hints=[], rate=16000,
                                  threshold=threshold, merge_s=cfg["merge_s"], origin="校准")
                yield scheme, result, None
            except Exception as error:
                # A missing or incompatible model must not discard other results.
                yield scheme, None, str(error)
