from pathlib import Path
from time import perf_counter
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from config import DetectionConfig, MODELS, SCHEMA_VERSION
from .preprocessing import load_audio
from .feature_extraction import extract_features
from .multiscale import difference_features
from .dataset_builder import assert_no_leakage
from .utils import fingerprint

def candidate_labels(times, splice_times, positive=.1, ignore=.3):
    if not 0 < positive < ignore:
        raise ValueError('需满足 0 < 正样本容差 < 模糊区外边界')
    if not splice_times:
        return np.zeros(len(times),dtype=int)
    distance = np.min(np.abs(times[:,None]-np.asarray(splice_times)[None,:]),axis=1)
    labels=np.full(len(times),-1,dtype=int)
    labels[distance <= positive+1e-9]=1
    labels[distance > ignore+1e-9]=0
    return labels

def train_model(manifest, algorithm='D', n_estimators=200, max_depth=None,
                config=None, output_path=None, progress=None):
    if algorithm not in ('D','E'):
        raise ValueError('只能训练 D 或 E')
    cfg=config or DetectionConfig()
    assert_no_leakage(manifest['records'])
    rows=[r for r in manifest['records'] if r['split']=='train']
    if algorithm=='D':
        rows=[r for r in rows if r['natural_event'] in ('none','')]
    elif not any(r['natural_event'] not in ('none','') and not r['is_spliced'] for r in rows):
        raise ValueError('E 需要未经剪接的自然突变训练负样本，请先采集或生成模拟测试数据')
    start=perf_counter()
    matrices,targets,base_matrices=[],[],[]
    for i,r in enumerate(rows):
        a=load_audio(r['file_path'])
        f=extract_features(a)
        times,x,names=difference_features(f,a.duration,cfg.step,cfg.scales)
        y=candidate_labels(times,r['splice_times'])
        mask=y>=0
        if mask.any():
            matrices.append(x[mask])
            targets.append(y[mask])
            if r['natural_event'] in ('none',''):
                base_matrices.append(x[mask])
        if progress:
            progress((i+1)/max(1,len(rows)))
    if not matrices or not base_matrices:
        raise ValueError('训练集没有有效候选样本')
    x,y=np.vstack(matrices),np.concatenate(targets)
    if len(np.unique(y))<2:
        raise ValueError('训练集必须同时包含正常与剪接正样本')
    # D/E 使用相同基础训练行拟合尺度，困难负样本是唯一实验变量。
    scaler=StandardScaler().fit(np.vstack(base_matrices))
    model=RandomForestClassifier(n_estimators=int(n_estimators),random_state=42,
                                 class_weight='balanced',max_depth=max_depth,n_jobs=-1)
    model.fit(scaler.transform(x),y)
    bundle=dict(schema=SCHEMA_VERSION,algorithm=algorithm,model=model,scaler=scaler,
                scales=cfg.scales,step=cfg.step,feature_names=names,
                class_counts={'normal':int((y==0).sum()),'splice':int((y==1).sum())},
                dataset_fingerprint=fingerprint(manifest),
                training_sources=sorted({s for r in rows for s in r['source_files']}),
                training_speakers=sorted({s for r in rows for s in r.get('source_speakers',[]) if s}),
                train_audio_count=len(rows),synthetic=any(r['synthetic'] for r in rows),
                positive_tolerance=.1,ignore_tolerance=.3,elapsed=perf_counter()-start,
                params=model.get_params())
    path=Path(output_path or MODELS/f'{algorithm}.joblib')
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,path)
    return bundle
