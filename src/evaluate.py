from time import perf_counter
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import linear_sum_assignment
from config import MODELS
from .detectors import detect
from .preprocessing import load_audio
from .dataset_builder import assert_no_leakage
from .utils import fingerprint

def match_points(truth, predicted, tolerance=.2):
    """先最大化一对一匹配数，再最小化匹配误差。"""
    if tolerance<=0:
        raise ValueError('匹配容差必须为正')
    truth,predicted=np.asarray(truth),np.asarray(predicted)
    pairs=[]
    if len(truth) and len(predicted):
        distances=np.abs(truth[:,None]-predicted[None,:])
        penalty=(min(len(truth),len(predicted))+1)*(tolerance+1)
        cost=np.where(distances <= tolerance+1e-9,distances,penalty)
        a,b=linear_sum_assignment(cost)
        pairs=[(int(i),int(j),float(distances[i,j])) for i,j in zip(a,b) if distances[i,j] <= tolerance+1e-9]
    return dict(tp=len(pairs),fp=len(predicted)-len(pairs),fn=len(truth)-len(pairs),pairs=pairs)

def summarize(rows):
    tp=sum(r['tp'] for r in rows)
    fp=sum(r['fp'] for r in rows)
    fn=sum(r['fn'] for r in rows)
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    errors=[e for r in rows for e in r['errors']]
    normal=[r for r in rows if not r['actual']]
    duration=sum(r['duration'] for r in rows)
    return dict(precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
                audio_accuracy=sum(r['actual']==r['predicted'] for r in rows)/len(rows) if rows else None,
                normal_false_alarm_rate=sum(r['predicted'] for r in normal)/len(normal) if normal else None,
                false_alarms_per_minute=fp/(duration/60) if duration else None,
                localization_mae=float(np.mean(errors)) if errors else None,
                mean_seconds=float(np.mean([r['seconds'] for r in rows])) if rows else None,
                tp=tp,fp=fp,fn=fn,audio_count=len(rows),
                audio_tn=sum(not r['actual'] and not r['predicted'] for r in rows),
                audio_fp=sum(not r['actual'] and r['predicted'] for r in rows),
                audio_fn=sum(r['actual'] and not r['predicted'] for r in rows),
                audio_tp=sum(r['actual'] and r['predicted'] for r in rows))

def evaluate_dataset(manifest, algorithms=('A','B','C'), config=None, tolerance=.2,
                     split='test', model_dir=None, progress=None):
    if split not in ('val','test'):
        raise ValueError('评估只允许使用验证集或独立测试集')
    assert_no_leakage(manifest['records'])
    rows=[r for r in manifest['records'] if r['split']==split]
    if not rows:
        raise ValueError('所选集合为空')
    models= model_dir or MODELS
    warnings=[]
    bundles={}
    for algorithm in algorithms:
        if algorithm in ('D','E'):
            path=models/f'{algorithm}.joblib'
            if not path.exists():
                raise ValueError(f'{algorithm} 模型未训练')
            b=joblib.load(path)
            if b['dataset_fingerprint']!=fingerprint(manifest):
                raise ValueError(f'{algorithm} 模型与当前数据清单不对应，请重新训练，避免误用模型')
            tested={s for r in rows for s in r['source_files']}
            if tested.intersection(b['training_sources']):
                raise ValueError('评估来源出现在模型训练集中')
            bundles[algorithm]=b
    if 'D' in bundles and 'E' in bundles:
        for key in ('n_estimators','max_depth','class_weight','random_state'):
            if bundles['D']['params'][key]!=bundles['E']['params'][key]:
                warnings.append('D/E 模型参数不同，不能将差异仅归因为自然突变负样本')
                break
    detail=[]
    total=len(rows)*len(algorithms)
    for algorithm in algorithms:
        for r in rows:
            start=perf_counter()
            audio=load_audio(r['file_path'])
            result=detect(audio,algorithm,config,model_path=models/f'{algorithm}.joblib')
            predicted=[p['time'] for p in result.points]
            m=match_points(r['splice_times'],predicted,tolerance)
            detail.append(dict(algorithm=algorithm,audio_id=r['audio_id'],duration=r['duration'],
                               splice_type=r['splice_type'],natural_event=r['natural_event'],
                               actual=bool(r['is_spliced']),predicted=bool(predicted),tp=m['tp'],fp=m['fp'],fn=m['fn'],
                               errors=[p[2] for p in m['pairs']],seconds=perf_counter()-start,
                               truth=r['splice_times'],predicted_times=predicted))
            if progress:
                progress(len(detail)/total)
    summary=[dict(algorithm=a,**summarize([r for r in detail if r['algorithm']==a])) for a in algorithms]
    breakdown=[]
    for a in algorithms:
        for field in ('splice_type','natural_event'):
            for value in sorted({r[field] for r in detail if r['algorithm']==a}):
                group=[r for r in detail if r['algorithm']==a and r[field]==value]
                breakdown.append(dict(algorithm=a,group=field,value=value,**summarize(group)))
    return dict(summary=summary,detail=detail,breakdown=breakdown,tolerance=tolerance,
                split=split,synthetic=any(r['synthetic'] for r in rows),warnings=warnings,
                dataset_fingerprint=fingerprint(manifest),
                config=vars(config) if config else vars(__import__('config').DetectionConfig()))

def export_evaluation(report, directory):
    from pathlib import Path
    from .utils import dump_json
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    dump_json(directory/'evaluation.json',report)
    for key in ('summary','detail','breakdown'):
        pd.DataFrame(report[key]).to_csv(directory/f'{key}.csv',index=False,encoding='utf-8-sig')
