"""真实语音数据审核工作台；不加载检测模型，避免按检测成败筛选样本。"""
from pathlib import Path
import json
import pandas as pd
import soundfile as sf
import streamlit as st
from src.real_data import real_paths
from src.forced_alignment import FunASRAligner
from src.semantic_splicing import (METHODS,preview_plans,generate_candidates,effective_labels,
                                   export_reviewed)
from src.grouped_dataset import create_split_plan
from src.dataset_visualization import splicing_figure
from src.utils import load_json

@st.cache_resource(show_spinner=False)
def alignment_backend():
    return FunASRAligner()

def _read_decoded(paths):
    manifest=paths.cache/'decoded_manifest.json'
    return load_json(manifest)['records'] if manifest.exists() else []

def _play(path,caption=None):
    if caption:
        st.caption(caption)
    if Path(path).suffix.lower()=='.m4a':
        st.audio(Path(path).read_bytes(),format='audio/mp4')
    else:
        st.audio(str(path),format='audio/wav')

def _invalidate():
    st.session_state.pop('detection_result',None)
    st.session_state.pop('evaluation_report',None)



def generation_tab(paths,decoded):
    normal=[r for r in decoded if r['sample_type']=='normal']
    if not normal:
        st.info('请先解码和对齐正常录音')
        return
    st.caption('仅同一说话人、同一主题 A/B 来源。先预览文字，再生成待审核候选；M2 不会自动被纳入正式实验。')
    c1,c2=st.columns(2)
    speakers=c1.multiselect('说话人',sorted({r['speaker_id'] for r in normal}),default=sorted({r['speaker_id'] for r in normal}),key='sem_speakers')
    topics=c2.multiselect('主题编号',sorted({r['topic_id'] for r in normal}),default=sorted({r['topic_id'] for r in normal}),key='sem_topics')
    methods=st.multiselect('语义剪接方式',list(METHODS),default=['M1','M3','M4','M5'],format_func=lambda k:{'M1':'M1 目标替换','M2':'M2 目标插入','M3':'M3 目标删除','M4':'M4 开始位置切源','M5':'M5 结束位置切源'}[k])
    extra=st.checkbox('允许预览非默认主题的 M1/M3（仍须人工审核）')
    signature=(tuple(speakers),tuple(topics),tuple(methods),extra)
    if st.button('预览组合文稿',key='semantic_preview'):
        if not speakers or not topics or not methods:
            raise ValueError('请至少选择一个说话人、主题及方法')
        plans,issues=preview_plans(decoded,paths,methods,speakers,topics,extra)
        st.session_state['semantic_preview_result']=(signature,plans,issues)
    saved=st.session_state.get('semantic_preview_result')
    if not saved or saved[0]!=signature:
        return
    _,plans,issues=saved
    for issue in issues:
        st.warning(issue)
    if not plans:
        st.info('没有可用组合，请先完成配对录音的真实对齐')
        return
    directions=st.multiselect('剪接方向',sorted({p['splice_direction'] for p in plans}),default=sorted({p['splice_direction'] for p in plans}))
    filtered=[p for p in plans if p['splice_direction'] in directions]
    preview=pd.DataFrame([{k:p[k] for k in ('audio_id','speaker_id','topic_id','splice_method','rule','generated_transcript')} for p in filtered])
    st.dataframe(preview,width='stretch')
    omit=st.multiselect('排除语义不合理的组合（不生成）',[p['audio_id'] for p in filtered],format_func=lambda key:next(p['rule']+' · '+p['group_id'] for p in filtered if p['audio_id']==key))
    eligible=[p for p in filtered if p['audio_id'] not in omit]
    if not eligible:
        return
    selected=st.selectbox('单条组合预览',[p['audio_id'] for p in eligible],format_func=lambda key:next(p['group_id']+' · '+p['splice_method']+' · '+p['rule'] for p in eligible if p['audio_id']==key))
    p=next(p for p in eligible if p['audio_id']==selected)
    st.write('组合文字：',p['generated_transcript'])
    for col,environment in zip(st.columns(2),['A','B']):
        r=next(r for r in normal if r['group_id']==p['group_id'] and r['environment']==environment)
        with col:
            _play(r['decoded_path'],f'原始 {environment} · '+r['file_name'])
            st.write(p['original_transcript'][environment])
    col1,col2=st.columns(2)
    single=col1.button('生成所选单条候选',key='semantic_single')
    batch=col2.button('批量生成当前预览候选',type='primary',key='semantic_batch')
    if single or batch:
        result=generate_candidates([p] if single else eligible,decoded,paths)
        st.success(f'新增：{result["created"]}；已有组合不重复生成。全部待审核。')
        st.session_state['last_generated_id']=p['audio_id']
    effective=effective_labels(paths)
    generated=next((r for r in effective if r['audio_id']==selected),None)
    if generated:
        data,_=sf.read(generated['file_path'],dtype='float32')
        _play(generated['file_path'],'生成候选：'+generated['rule'])
        st.plotly_chart(splicing_figure(data,generated),width='stretch',key='generation_wave_'+selected)
        st.write(f'真实接缝数 {generated["splice_count"]}；采样点 {generated["splice_samples"]}；秒 {generated["splice_times"]}')


def statistics_tab(paths,decoded):
    rows=effective_labels(paths)
    if not rows:
        st.info('尚无标签；解码及生成候选后显示统计')
        return
    df=pd.DataFrame(rows)
    formal=df[(~df['is_spliced']) | (df['review_status']=='审核通过')]
    cols=st.columns(4)
    cols[0].metric('正常连续',int((df['splice_type']=='normal').sum()))
    cols[1].metric('自然突变负样本',int((df['splice_type']=='natural').sum()))
    cols[2].metric('候选 / 已通过剪接',f'{int(df["is_spliced"].sum())} / {int((formal["is_spliced"]).sum())}')
    cols[3].metric('正式集真实接缝',int(formal['splice_count'].sum()))
    st.caption(f'候选集接缝总数 {int(df["splice_count"].sum())}；未审核/未通过样本不会进入正式集。')
    st.dataframe(df.groupby(['splice_method','review_status']).size().rename('数量').reset_index(),width='stretch')
    st.dataframe(formal.groupby(['split','splice_type']).size().rename('正式数量').reset_index(),width='stretch')
    st.dataframe(df.groupby(['speaker_id','topic_id','splice_method']).size().rename('候选数量').reset_index(),width='stretch')
    plan=create_split_plan(decoded,paths)
    mode=st.selectbox('正式集分组模式',['固定分组','GroupKFold 第 1 折','GroupKFold 第 2 折','GroupKFold 第 3 折','GroupKFold 第 4 折','GroupKFold 第 5 折'])
    fold=None if mode=='固定分组' else int(mode.split('第 ')[1][0])-1
    if st.button('导出审核通过的正式数据集',type='primary'):
        manifest=export_reviewed(paths,fold=fold)
        _invalidate()
        st.success(f'已更新 data/labels/dataset.json，共 {len(manifest["records"])} 条；训练和评估页使用该正式清单。')
    st.caption('GroupKFold 以 speaker-topic 联合组为单位，正常 A/B 及全部派生样本保持同组；自然事件每类独立划分。只有两位说话人，不声称跨说话人泛化。')
    st.download_button('下载全部候选标签 CSV',pd.DataFrame([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows]).to_csv(index=False).encode('utf-8-sig'),'generated_labels.csv')
    st.download_button('下载全部候选标签 JSON',json.dumps({'records':rows},ensure_ascii=False,indent=2),'generated_labels.json')
    st.download_button('下载分组交叉验证计划',json.dumps(plan['folds'],ensure_ascii=False,indent=2),'group_folds.json')

def cross_validation_tab(paths,decoded):
    rows=effective_labels(paths)
    if not rows:
        st.info('请先准备数据并生成候选样本。')
        return
    formal=pd.DataFrame([r for r in rows if not r['is_spliced'] or r['review_status']=='审核通过'])
    st.subheader('按联合主题组交叉验证')
    st.caption('每折重新拟合训练集 scaler 和同参数 D/E，在同一测试折比较 A–E。尚未审核的候选不参与。自然事件按事件类型独立轮转划分，单折训练/测试不重叠；因为每类只有 4 条，5 折间自然事件测试录音会有重复。')
    from .common import parameters
    cv_config=parameters('group_cv')
    trees=st.number_input('交叉验证 D/E 共同决策树数量',10,1000,200,10,key='cv_trees')
    fixed=st.checkbox('交叉验证参数已预先固定，不根据测试折调参',key='cv_frozen')
    if st.button('运行五折 A–E 对照实验',key='run_group_cv'):
        if not fixed:
            st.warning('请先使用训练/验证部分确定并冻结参数')
        elif not formal['is_spliced'].any():
            st.warning('没有审核通过的剪接样本，不能运行正式对照实验')
        else:
            from src.group_cross_validation import run_group_cross_validation
            bar=st.progress(0.)
            with st.spinner('逐折重新训练并评估…'):
                summary=run_group_cross_validation(paths,cv_config,n_estimators=int(trees),progress=bar.progress)
            st.dataframe(summary,width='stretch')
            st.success('逐折报告与均值/标准差已保存 results/group_cv/')

def render():
    paths=real_paths()
    if not paths.ground_truth.exists():
        st.info('请把真实资料放到 data/raw/，人工文稿放到 data/labels/ground_truth.csv。当前页面不会用模拟文稿替代。')
        if st.checkbox('打开历史模拟演示（仅软件测试）',key='no_real_demo'):
            from .dataset import render_legacy
            render_legacy()
        return
    report_path=paths.cache/'integrity_report.json'
    report=load_json(report_path) if report_path.exists() else None
    decoded=_read_decoded(paths)
    from .review_workspace import review_page,alignment_page,preparation_page
    task=st.radio('当前任务',['审核样本','检查切句','准备数据','更多工具'],horizontal=True,key='dataset_task')
    if task=='审核样本':
        review_page(paths)
    elif task=='检查切句':
        alignment_page(paths,decoded)
    elif task=='准备数据':
        preparation_page(paths,report,decoded)
    else:
        tool=st.selectbox('选择工具',['生成样本','统计与导出','交叉验证','历史模拟演示'],key='dataset_tool')
        if tool=='生成样本':
            generation_tab(paths,decoded)
        elif tool=='统计与导出':
            statistics_tab(paths,decoded)
        elif tool=='交叉验证':
            cross_validation_tab(paths,decoded)
        else:
            from .dataset import render_legacy
            render_legacy()
