"""Run project detectors on the same decoded channel. No labels enter this module."""
import json
import math
import tempfile
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from detection_features import FeatureConfig, extract
from detection_metrics import detect
from features_g import detect_g
from features_g2 import detect_g2
from features_g3 import scan_g3
from features_g4 import scan_g4
from run_detection import code_hashes, digest, score_rows
from run_f import features_for, score
from run_g import ROOT

NAMES = {
    "A": "背景噪声", "B": "多维特征", "C": "多尺度融合",
    "D": "随机森林", "E": "随机森林＋自然突变", "F": "声学连续性",
    "G": "双向预测", "G2": "断裂与环境双分支", "G3": "波形断裂",
    "G4": "多尺度孤立度",
}
G_SCANS = {"G": detect_g, "G2": detect_g2, "G3": scan_g3, "G4": scan_g4}
RESULTS = ROOT / "results"
AE = RESULTS / "detection_fit_v1/detectors.joblib"
F_DIR = RESULTS / "f_fit_v1"


def settings_path(scheme):
    folder = "g_validation_v2" if scheme == "G" else f"{scheme.lower()}_validation_v1"
    return RESULTS / folder / "settings.json"


def assets(scheme):
    if scheme in G_SCANS:
        return [settings_path(scheme)]
    if scheme == "F":
        return [F_DIR / "settings.json", F_DIR / "forest_f.joblib"]
    return [AE]


def fingerprint(scheme):
    return tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else None
                 for p in assets(scheme))


def native(scheme, y, rate):
    path = settings_path(scheme)
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if cfg.get("scheme", "G") != scheme:
            raise ValueError(f"校准文件与方案不符 {path.name}")
        threshold, merge = cfg["threshold"], cfg["merge_s"]
        origin = "校准"
    else:
        threshold = {"G": 2.5, "G2": .60, "G3": .45, "G4": .45}[scheme]
        merge = .2 if scheme == "G" else .1
        origin = "默认"
    result = G_SCANS[scheme](y, rate, merge)
    candidates, hints = result if isinstance(result, tuple) else (result, [])
    return dict(candidates=candidates, environment_hints=hints, rate=rate,
                threshold=threshold, merge_s=merge, origin=origin)


def run_selected(y, rate, schemes):
    """Reuse the temporary WAV and A–E features within this request."""
    # F validates that every input path resolves within the project.
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".ui-audio-") as temp:
        wav = Path(temp) / "analysis.wav"
        artifact = shared = None
        for scheme in schemes:
            try:
                if scheme in G_SCANS:
                    result = native(scheme, y, rate)
                else:
                    if not wav.exists():
                        divisor = math.gcd(16000, rate)
                        samples = y if rate == 16000 else resample_poly(y, 16000 // divisor, rate // divisor)
                        sf.write(wav, samples, 16000, subtype="PCM_16")
                    row = {"sample_id": "upload", "file_path": str(wav)}
                    if scheme == "F":
                        cfg = json.loads((F_DIR / "settings.json").read_text(encoding="utf-8"))
                        if digest(Path(__file__).with_name("features_f.py")) != cfg["feature_code_sha256"]:
                            raise ValueError("F 特征代码已变化，请重新训练。")
                        feature = features_for([row])
                        model = joblib.load(F_DIR / "forest_f.joblib")
                        scores = score(model, feature, cfg["feature_names"])["upload"]
                        threshold = cfg["threshold"]
                    else:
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
