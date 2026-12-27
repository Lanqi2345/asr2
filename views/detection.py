import streamlit as st
import pandas as pd
from time import perf_counter
from src.feature_extraction import extract_features
from src.detectors import detect
from src.preprocessing import wav_bytes
from src.visualization import result_figure,acoustic_figure
from config import DetectionConfig,MODELS
from .common import choose_audio, ALGORITHMS, downloads

def render():
    st.header('音频检测')
    audio,record,name=choose_audio('detection')
    algorithm=st.selectbox('检测算法',list(ALGORITHMS),index=4 if (MODELS/'E.joblib').exists() else 2,format_func=ALGORITHMS.get)
    cfg=DetectionConfig()
    if audio is None:
        return
    st.audio(wav_bytes(audio),format='audio/wav')
    if st.button('开始检测',type='primary'):
        with st.spinner('提取声学特征并检测…'):
            start=perf_counter()
            f=extract_features(audio)
            result=detect(audio,algorithm,cfg,features=f)
            result.elapsed=perf_counter()-start
            st.session_state['detection_result']=(name,algorithm,cfg,f,result)
    saved=st.session_state.get('detection_result')
    if not saved or saved[0]!=name or saved[1]!=algorithm or saved[2]!=cfg:
        return
    _,_,_,features,result=saved
    cols=st.columns(4)
    for col,label,value in zip(cols,['时长','采样率','疑似剪接点','检测耗时'],
                               [f'{audio.duration:.2f} s',f'{audio.sr} Hz',len(result.points),f'{result.elapsed:.3f} s']):
        col.metric(label,value)
    st.caption(result.score_kind+'；使用预先固定的阈值。')
    detection_tab,features_tab=st.tabs(['检测结果','声学分析'])
    with detection_tab:
        truth=record.get('splice_times') if record else None
        show_truth=st.checkbox('同时显示已知的真实接缝',key='detection_truth') if truth is not None else False
        st.plotly_chart(result_figure(audio,result,truth if show_truth else None),width='stretch',key='detection_plot')
        st.caption('红线为疑似位置，橙色横线为固定阈值。'+('黄线为真实接缝。' if show_truth else ''))
        if result.points:
            st.dataframe(pd.DataFrame(result.points).rename(columns={'time':'疑似时间 / 秒','score':'得分','evidence':'变化特征'}),width='stretch',hide_index=True)
            selected=st.selectbox('回听疑似位置',range(len(result.points)),format_func=lambda i:f'{result.points[i]["time"]:.3f} 秒')
            t=result.points[selected]['time']
            st.audio(wav_bytes(audio,max(0,t-2),t+2),format='audio/wav')
        else:
            st.info('本次未检出疑似位置；这不代表能够证明录音未经过编辑。')
    with features_tab:
        st.plotly_chart(acoustic_figure(features),width='stretch',key='acoustic_plot')
        selected=st.selectbox('查看单项声学特征',features.names)
        table=pd.DataFrame(features.values,columns=features.names,index=features.times)
        st.line_chart(table[[selected]],height=200)
    with st.expander('导出检测结果'):
        downloads(result,'det_')
