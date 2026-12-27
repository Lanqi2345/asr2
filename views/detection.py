import streamlit as st
import pandas as pd
from time import perf_counter
from src.feature_extraction import extract_features
from src.detectors import detect
from src.preprocessing import wav_bytes
from src.visualization import diagnostic_figure
from .common import choose_audio, parameters, ALGORITHMS, downloads

def render():
    st.header('音频检测')
    audio,record,name=choose_audio('detection')
    algorithm=st.selectbox('检测算法',list(ALGORITHMS),format_func=ALGORITHMS.get)
    cfg=parameters('detection')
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
    st.caption(f'原采样率 {audio.original_sr} Hz；{result.score_kind}。耗时包含特征提取与检测，不含页面音频读取和图表生成。')
    st.plotly_chart(diagnostic_figure(audio,features,result,record['splice_times'] if record else None),width='stretch')
    if record:
        st.caption('黄色虚线为标签，红线为疑似点。')
    st.dataframe(pd.DataFrame(result.points,columns=['time','score','evidence']).rename(columns={'time':'检测时间 / 秒','score':'异常得分','evidence':'主要差异特征'}),width='stretch')
    st.caption('“主要差异特征”是左右窗口变化最大的原始特征，不代表随机森林的因果解释。')
    for i,p in enumerate(result.points):
        if st.button(f'回听 {i+1} · {p["time"]:.3f} 秒',key=f'listen_{i}'):
            st.audio(wav_bytes(audio,max(0,p['time']-2),p['time']+2),format='audio/wav')
    with st.expander('查看各声学特征随时间变化'):
        selected=st.multiselect('特征',features.names,default=['rms_db','noise_db','centroid'])
        table=pd.DataFrame(features.values,columns=features.names,index=features.times)
        for n in selected:
            st.line_chart(table[[n]],height=170)
        st.download_button('下载完整特征 CSV',table.to_csv(index_label='time_seconds').encode('utf-8-sig'),'features.csv')
    downloads(result,'det_')
