"""逐折重新拟合基础 scaler 与 D/E；固定检测门限不从测试集选择。"""
from pathlib import Path
from config import DetectionConfig,RESULTS
from .semantic_splicing import export_reviewed
from .utils import load_json,dump_json
from .train import train_model
from .evaluate import evaluate_dataset,export_evaluation

def run_group_cross_validation(paths,config=None,n_estimators=200,max_depth=None,progress=None,output=None):
    config=config or DetectionConfig()
    plan=load_json(paths.labels/'split_plan.json')
    directory=Path(output or RESULTS/'group_cv')
    directory.mkdir(parents=True,exist_ok=True)
    reports=[]
    for i,fold in enumerate(plan['folds']):
        destination=directory/f'fold_{i}'
        models=destination/'models'
        manifest=export_reviewed(paths,fold=i,manifest_path=destination/'dataset.json')
        if not any(r['is_spliced'] and r['split']=='train' for r in manifest['records']):
            raise ValueError(f'第 {i+1} 折无审核通过的训练正样本，请先完成质量审核')
        for a in ('D','E'):
            train_model(manifest,a,n_estimators=n_estimators,max_depth=max_depth,config=config,output_path=models/f'{a}.joblib')
        report=evaluate_dataset(manifest,list('ABCDE'),config=config,model_dir=models)
        export_evaluation(report,destination)
        reports.append(dict(fold=i,**report))
        if progress:
            progress((i+1)/len(plan['folds']))
    import pandas as pd
    summary=pd.DataFrame([dict(fold=r['fold'],**s) for r in reports for s in r['summary']])
    summary.to_csv(directory/'fold_summary.csv',index=False,encoding='utf-8-sig')
    aggregates=summary.groupby('algorithm')[['precision','recall','f1','audio_accuracy','normal_false_alarm_rate','false_alarms_per_minute','localization_mae']].agg(['mean','std'])
    aggregates.to_csv(directory/'mean_std.csv',encoding='utf-8-sig')
    dump_json(directory/'fold_reports.json',reports)
    return summary
