import json
import hashlib
from pathlib import Path
import streamlit as st
import pandas as pd
from config import LABELS
from src.preprocessing import load_audio
from src.utils import load_json

ALGORITHMS={'A':'A · 单一背景噪声','B':'B · 单尺度特征融合','C':'C · 多尺度特征融合',
            'D':'D · 基础随机森林','E':'E · 自然突变负样本随机森林'}


def choose_audio(key):
    edited=st.session_state.get('edited_result')
    options=['演示音频','上传音频'] if LABELS.exists() else ['上传音频']
    if edited:
        options.append('刚生成的音频')
    if st.session_state.get(key+'_source') not in options:
        st.session_state[key+'_source']=options[0]
    source=st.radio('音频来源',options,horizontal=True,key=key+'_source')
    if source=='上传音频':
        upload=st.file_uploader('选择录音文件',type=['wav','flac','mp3','m4a'],key=key+'_file')
        if upload is None:
            return None,None,None
        return load_audio(upload),None,upload.name+'_'+hashlib.sha256(upload.getvalue()).hexdigest()
    if source=='刚生成的音频':
        return edited.audio,dict(edited.metadata,splice_type='手工剪辑'),edited.metadata['audio_id']
    records=load_json(LABELS)['records']
    categories={'剪接录音':[r for r in records if r['is_spliced']],
                '正常录音':[r for r in records if not r['is_spliced'] and r.get('natural_event','none') in ('none','')],
                '自然突变录音':[r for r in records if not r['is_spliced'] and r.get('natural_event','none') not in ('none','')]}
    categories={k:v for k,v in categories.items() if v}
    if not categories:
        st.info('暂无演示音频，请选择上传音频。')
        return None,None,None
    category=st.selectbox('演示类型',list(categories),key=key+'_category')
    rows=categories[category]
    by_id={r['audio_id']:r for r in rows}
    selected=st.selectbox('选择音频',list(by_id),format_func=lambda k:record_name(by_id[k]),key=key+'_record')
    r=by_id[selected]
    return load_audio(r['file_path']),r,r['audio_id']

def record_name(record):
    topic=record.get('topic_id','')
    speaker=record.get('speaker_id','')
    label=f'{speaker}号说话人'+(f' · 主题{topic}' if topic else '')
    method=record.get('splice_method',record.get('splice_type',''))
    methods={'M1':'目标句替换','M2':'目标句插入','M3':'目标句删除','M4':'句首切换来源','M5':'句尾切换来源'}
    if method in methods:
        direction=record.get('splice_direction','')
        base='校园为主' if direction.startswith('A') else '自习室为主'
        variant=' · 前插' if direction.endswith('_before') else ' · 后插' if direction.endswith('_after') else ''
        return label+' · '+methods[method]+' · '+base+variant
    if record.get('natural_event','none') not in ('none',''):
        return label+' · '+record['natural_event']+' · '+Path(record.get('source_names',[record['file_name']])[0]).stem
    environment={'A':'校园','B':'自习室'}.get(record.get('environment',''),'原始录音')
    return label+' · '+environment


def downloads(result, key):
    st.download_button('下载 JSON',json.dumps(result.to_dict(),ensure_ascii=False,indent=2),file_name='detection.json',mime='application/json',key=key+'json')
    st.download_button('下载疑似点 CSV',pd.DataFrame(result.points,columns=['time','score','evidence']).to_csv(index=False).encode('utf-8-sig'),file_name='points.csv',key=key+'csv')
    timeline=pd.DataFrame({'time_seconds':result.times,'score':result.scores,'threshold':result.threshold})
    st.download_button('下载完整得分时间轴 CSV',timeline.to_csv(index=False).encode('utf-8-sig'),file_name='scores.csv',key=key+'scores')
