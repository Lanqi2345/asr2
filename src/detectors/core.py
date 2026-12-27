from dataclasses import dataclass, asdict
from time import perf_counter
from pathlib import Path
import numpy as np
import joblib
from config import DetectionConfig, MODELS, SCHEMA_VERSION
from ..feature_extraction import extract_features
from ..multiscale import difference_features, scale_scores

class ModelUnavailable(ValueError):
    pass

@dataclass
class DetectionResult:
    algorithm: str
    times: list
    scores: list
    points: list
    threshold: float
    elapsed: float
    score_kind: str
    warning: str = '参考方法的简化实现；结果仅表示疑似剪接，不能证明篡改。'

    def to_dict(self):
        return asdict(self)

def suppress_peaks(times, scores, threshold, gap):
    """固定门限 + 局部极大值 + 按分数非极大值抑制。"""
    candidates = []
    for i, value in enumerate(scores):
        if value >= threshold and (i==0 or value>=scores[i-1]) and (i==len(scores)-1 or value>scores[i+1]):
            candidates.append(i)
    chosen = []
    for i in sorted(candidates,key=lambda k:(-scores[k],times[k])):
        if all(abs(times[i]-times[j]) > gap for j in chosen):
            chosen.append(i)
    return sorted(chosen, key=lambda k:times[k])

def detect(audio, algorithm='C', config=None, features=None, model_path=None):
    start = perf_counter()
    cfg = config or DetectionConfig()
    if algorithm not in 'ABCDE' or len(algorithm)!=1:
        raise ValueError('未知算法')
    f = features if features is not None else extract_features(audio)
    scales = (.5,) if algorithm in ('A','B') else cfg.scales
    bundle = None
    if algorithm in ('D','E'):
        path = Path(model_path or MODELS/f'{algorithm}.joblib')
        if not path.exists():
            raise ModelUnavailable(f'方案 {algorithm} 模型尚未训练。请在后台执行 python cli.py train --algorithms D E')
        # 仅允许加载用户自己在本地训练的可信 joblib 文件。
        bundle = joblib.load(path)
        if bundle['schema'] != SCHEMA_VERSION or bundle['algorithm'] != algorithm:
            raise ModelUnavailable('模型版本或方案不匹配，请重新训练')
        if tuple(bundle['scales']) != tuple(cfg.scales) or bundle['step'] != cfg.step:
            raise ModelUnavailable('当前尺度/步长与训练配置不一致，请使用训练参数或重新训练')
    times, x, names = difference_features(f, audio.duration, cfg.step, scales)
    if algorithm == 'A':
        scores = x[:,f.names.index('noise_db')]*12.
        threshold, kind = cfg.threshold_a, '局部噪声差 / dB'
    elif algorithm in ('B','C'):
        per_scale = scale_scores(x,len(f.names),len(scales))
        scores = per_scale[:,0] if algorithm=='B' else np.average(per_scale,axis=1,weights=cfg.weights)
        threshold = cfg.threshold_b if algorithm=='B' else cfg.threshold_c
        kind = '固定物理单位下的融合距离（非概率）'
    else:
        if names != bundle['feature_names']:
            raise ModelUnavailable('特征定义不一致，请重新训练')
        scores = bundle['model'].predict_proba(bundle['scaler'].transform(x))[:,1] if len(x) else np.array([])
        threshold, kind = cfg.threshold_rf, '随机森林正类得分（非真实篡改概率）'
    points = []
    for i in suppress_peaks(times,scores,threshold,cfg.merge_seconds):
        if algorithm=='A':
            reason = ['noise_db']
        else:
            d = len(f.names)
            influence = x[i].reshape(len(scales),2*d+2)[:,:d].mean(axis=0)
            reason = [f.names[j] for j in np.argsort(influence)[-3:][::-1]]
        points.append({'time':float(times[i]),'score':float(scores[i]),'evidence':', '.join(reason)})
    return DetectionResult(algorithm,times.tolist(),scores.tolist(),points,float(threshold),
                           perf_counter()-start,kind)
