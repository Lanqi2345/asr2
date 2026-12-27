"""两说话人小样本：speaker-topic 联合分组，事件录音独立分层划分。"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from .real_data import read_csv_safe
from .utils import dump_json,load_json,fingerprint

def create_split_plan(records,paths,seed=42,n_splits=5):
    paths.prepare()
    signature=fingerprint(sorted((r['file_name'],r['source_sha256'],r['group_id']) for r in records))
    plan_path=paths.labels/'split_plan.json'
    if plan_path.exists():
        plan=load_json(plan_path)
        if plan['source_signature']!=signature or plan['seed']!=seed or plan['n_splits']!=n_splits:
            raise ValueError('来源或分组参数已改变；请归档旧 split_plan.json/派生样本后新建实验，不能悄悄重分现有样本')
        return plan
    normal=[r for r in records if r['sample_type']=='normal']
    natural=[r for r in records if r['sample_type']=='natural_events']
    groups=sorted({r['group_id'] for r in normal})
    if not 3<=n_splits<=len(groups):
        raise ValueError('交叉验证折数应为 3 到正常录音联合组数之间')
    rng=np.random.default_rng(seed)
    shuffled=np.array(groups,dtype=object)
    rng.shuffle(shuffled)
    nt=max(1,round(len(groups)*.15))
    nv=max(1,round(len(groups)*.15))
    group_split={g:'test' if i<nt else 'val' if i<nt+nv else 'train' for i,g in enumerate(shuffled)}
    event_groups={e:sorted([r for r in natural if r['natural_event']==e],key=lambda r:r['file_name']) for e in sorted({r['natural_event'] for r in natural})}
    event_order={}
    for e,rs in event_groups.items():
        order=list(range(len(rs)))
        rng.shuffle(order)
        event_order[e]=[rs[i] for i in order]
    def events_for_fold(fold):
        roles={}
        for e,rs in event_order.items():
            if len(rs)<3:
                raise ValueError(f'{e} 至少需 3 条独立来源供 train/val/test，实际 {len(rs)}')
            for i,r in enumerate(rs):
                offset=(i-fold)%len(rs)
                roles[r['file_name']]='test' if offset==0 else 'val' if offset==1 else 'train'
        return roles
    fixed={r['file_name']:group_split[r['group_id']] for r in normal}
    fixed.update(events_for_fold(0))
    folds=[]
    cv=GroupKFold(n_splits=n_splits)
    indices=np.arange(len(normal))
    for fold,(remaining,test) in enumerate(cv.split(indices,groups=[r['group_id'] for r in normal])):
        remaining_groups=sorted({normal[i]['group_id'] for i in remaining})
        fold_rng=np.random.default_rng(seed+fold)
        fold_rng.shuffle(remaining_groups)
        val_groups=set(remaining_groups[:max(1,round(len(remaining_groups)*.15))])
        test_groups={normal[i]['group_id'] for i in test}
        roles={r['file_name']:'test' if r['group_id'] in test_groups else 'val' if r['group_id'] in val_groups else 'train' for r in normal}
        roles.update(events_for_fold(fold))
        folds.append(dict(fold=fold,splits=roles,test_groups=sorted(test_groups),val_groups=sorted(val_groups)))
    plan=dict(source_signature=signature,seed=seed,n_splits=n_splits,
              policy='speaker_topic; natural events independently stratified by recording',fixed=fixed,folds=folds)
    dump_json(plan_path,plan)
    pd.DataFrame([dict(file_name=r['file_name'],source_sha256=r['source_sha256'],group_id=r['group_id'],
                       sample_type=r['sample_type'],split=fixed[r['file_name']]) for r in records]).to_csv(paths.labels/'dataset_split.csv',index=False,encoding='utf-8-sig')
    dump_json(paths.labels/'group_folds.json',folds)
    return plan

def apply_split(rows,plan,fold=None):
    roles=plan['fixed'] if fold is None else plan['folds'][int(fold)]['splits']
    result=[]
    for r in rows:
        labels={roles[name] for name in r['source_names']}
        if len(labels)!=1:
            raise ValueError('同一派生样本的来源被分到了不同集合')
        result.append(dict(r,split=labels.pop()))
    return result
