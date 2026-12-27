import numpy as np

# 物理量参考单位；并非从当前录音估计的标准化参数。
FIXED_UNITS = np.array([30.]*13+[10.]*13+[12., .15, 1500., 1500., .3, 3000., 12.]+[12.]*8)

def difference_features(features, duration, step=.05, scales=(.1,.5,2.)):
    """边缘使用实际可用帧；两侧都需至少 2 帧，时间为真实切分时刻。"""
    times = np.arange(step, duration, step)
    valid, rows = [], []
    names = []
    for scale in scales:
        names += [f'{scale:g}s/mean/{n}' for n in features.names]
        names += [f'{scale:g}s/std/{n}' for n in features.names]
        names += [f'{scale:g}s/spectral_distance', f'{scale:g}s/cosine_distance']
    z = features.values/FIXED_UNITS
    for t in times:
        parts = []
        for scale in scales:
            a, c, b = np.searchsorted(features.times, [t-scale,t,t+scale])
            left, right = z[a:c], z[c:b]
            if min(len(left),len(right)) < 2:
                break
            lm, rm = left.mean(axis=0), right.mean(axis=0)
            mean, std = np.abs(lm-rm), np.abs(left.std(axis=0)-right.std(axis=0))
            spectral = np.linalg.norm(mean[-8:])/np.sqrt(8)
            denom = np.linalg.norm(lm[:13])*np.linalg.norm(rm[:13])
            cosine = 0. if denom < 1e-15 else np.clip(1-np.dot(lm[:13],rm[:13])/denom,0,2)
            parts.extend([*mean,*std,spectral,cosine])
        else:
            valid.append(t)
            rows.append(parts)
    return np.asarray(valid), np.asarray(rows).reshape(-1,len(names)), names

def scale_scores(matrix, feature_count, scale_count):
    if not len(matrix):
        return np.empty((0,scale_count))
    x = matrix.reshape(-1,scale_count,2*feature_count+2)
    # 按组平均，避免 MFCC 维度数量支配所有其他声学特征。
    m, s = x[:,:,:feature_count], x[:,:,feature_count:2*feature_count]
    def groups(v):
        return np.stack([v[:,:,:13].mean(axis=2),v[:,:,13:26].mean(axis=2),
                         v[:,:,26:32].mean(axis=2), v[:,:,32:].mean(axis=2)],axis=2).mean(axis=2)
    return .75*groups(m)+.15*groups(s)+.05*x[:,:,-2]+.05*x[:,:,-1]
