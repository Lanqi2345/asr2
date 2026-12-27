import numpy as np

def estimate_noise(rms, power, centers, radius=.5, estimator='low_quantile'):
    """低能量帧近似，非 Pan 峰度算法；保留 estimator 扩展接口。"""
    if estimator != 'low_quantile':
        raise NotImplementedError('当前仅实现低能量分位数估计，尚未实现峰度估计')
    noise = np.empty(len(rms))
    bands = np.empty((len(rms), 8))
    band_power = np.stack([b.mean(axis=0) for b in np.array_split(power, 8, axis=0)], axis=1)
    for i, t in enumerate(centers):
        a, b = np.searchsorted(centers, [t-radius, t+radius], side='left')
        b = max(a+1, b)
        local = rms[a:b]
        q = np.quantile(local, .2)
        mask = local <= q
        noise[i] = 20*np.log10(max(q, 1e-8))
        bands[i] = 10*np.log10(np.maximum(band_power[a:b][mask].mean(axis=0), 1e-16))
    return noise, bands
