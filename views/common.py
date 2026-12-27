from dataclasses import replace
import json
import hashlib
from pathlib import Path
import streamlit as st
import pandas as pd
from config import DetectionConfig, LABELS, DATA
from src.preprocessing import load_audio
from src.utils import load_json

ALGORITHMS={'A':'A · 单一背景噪声','B':'B · 单尺度特征融合','C':'C · 多尺度特征融合',
            'D':'D · 基础随机森林','E':'E · 自然突变负样本随机森林'}

def get_manifest():
    if LABELS.exists():
        m=load_json(LABELS)
        if m['synthetic_only']:
            st.warning('当前为模拟信号数据集，仅验证软件流程，不能用于正式实验结论。')
        return m
    st.info('尚无数据集，请先到“数据集管理”导入真实录音或生成模拟测试数据。')
    return None

def choose_audio(key):
    upload=st.file_uploader('上传 WAV / FLAC / MP3',type=['wav','flac','mp3'],key=key+'_file')
    if upload is not None:
        return load_audio(upload),None,upload.name+'_'+hashlib.sha256(upload.getvalue()).hexdigest()
    if LABELS.exists():
        m=load_json(LABELS)
        records=m['records']
        selected=st.selectbox('或选择数据集音频',range(len(records)),format_func=lambda i:
                              f"{records[i]['audio_id']} · {records[i]['split']} · {records[i]['splice_type']}",key=key+'_record')
        r=records[selected]
        return load_audio(r['file_path']),r,r['audio_id']
    st.info('上传录音，或先生成测试数据集。')
    return None,None,None

def parameters(key):
    cfg=DetectionConfig()
    with st.expander('检测参数（固定阈值；正式测试前冻结）'):
        st.caption('默认阈值是工程起点，未经真实验证集标定。调整后属于探索实验；不得根据测试集反复调参宣称正式性能。D/E 步长与尺度必须和训练一致。')
        step=st.selectbox('检测步长 / 秒',[.05,.1,.02],key=key+'_step')
        gap=st.number_input('报警合并间隔 / 秒',0.,2.,.3,.05,key=key+'_gap')
        a=st.number_input('A：噪声差固定阈值 / dB',.01,100.,6.,.5,key=key+'_a')
        b=st.number_input('B：融合距离固定阈值',.001,50.,1.2,.1,key=key+'_b')
        c=st.number_input('C：融合距离固定阈值',.001,50.,1.2,.1,key=key+'_c')
        rf=st.slider('D/E：正类得分固定阈值',.05,.95,.5,.05,key=key+'_rf')
        weights=tuple(st.number_input(f'C 尺度 {s:g}s 权重',0.,10.,1.,.1,key=f'{key}_w{i}') for i,s in enumerate(cfg.scales))
    return replace(cfg,step=step,merge_seconds=gap,threshold_a=a,threshold_b=b,threshold_c=c,threshold_rf=rf,weights=weights)

def downloads(result, key):
    st.download_button('下载 JSON',json.dumps(result.to_dict(),ensure_ascii=False,indent=2),file_name='detection.json',mime='application/json',key=key+'json')
    st.download_button('下载疑似点 CSV',pd.DataFrame(result.points,columns=['time','score','evidence']).to_csv(index=False).encode('utf-8-sig'),file_name='points.csv',key=key+'csv')
    timeline=pd.DataFrame({'time_seconds':result.times,'score':result.scores,'threshold':result.threshold})
    st.download_button('下载完整得分时间轴 CSV',timeline.to_csv(index=False).encode('utf-8-sig'),file_name='scores.csv',key=key+'scores')
