import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.detectors import detect, ModelUnavailable
from src.evaluate import match_points
from config import DetectionConfig
from .common import choose_audio,ALGORITHMS

def render():
    st.header('算法对比')
    audio,record,name=choose_audio('compare')
    algorithms=st.multiselect('对比方法',list(ALGORITHMS),default=list(ALGORITHMS),format_func=ALGORITHMS.get)
    cfg=DetectionConfig()
    if audio is None:
        return
    if st.button('运行算法对比',type='primary'):
        if not algorithms:
            st.info('请至少选择一个方法')
            return
        results=[]
        with st.spinner('对同一录音运行所选方法…'):
            for algorithm in algorithms:
                try:
                    results.append(detect(audio,algorithm,cfg))
                except ModelUnavailable as exc:
                    st.warning(str(exc))
        st.session_state['showcase_comparison']=(name,tuple(algorithms),results)
    saved=st.session_state.get('showcase_comparison')
    if not saved or saved[0]!=name or saved[1]!=tuple(algorithms) or not saved[2]:
        return
    results=saved[2]
    truth=record.get('splice_times') if record else None
    fig=make_subplots(rows=len(results),cols=1,shared_xaxes=True,subplot_titles=[ALGORITHMS[r.algorithm] for r in results])
    rows=[]
    for i,r in enumerate(results,1):
        fig.add_trace(go.Scatter(x=r.times,y=r.scores,name=r.algorithm),row=i,col=1)
        fig.add_hline(y=r.threshold,line_dash='dash',row=i,col=1)
        for p in r.points:
            fig.add_vline(x=p['time'],line_color='#ff5c6c',row=i,col=1)
        for t in truth or []:
            fig.add_vline(x=t,line_color='#e9d56f',line_dash='dot',row=i,col=1)
        row={'算法':r.algorithm,'疑似点数':len(r.points),'耗时 / 秒':round(r.elapsed,3)}
        if truth is not None:
            m=match_points(truth,[p['time'] for p in r.points],.2)
            row.update({'命中接缝':m['tp'],'多报点':m['fp'],'漏检点':m['fn'],
                        '平均定位误差 / 秒':sum(p[2] for p in m['pairs'])/len(m['pairs']) if m['pairs'] else None})
        rows.append(row)
    fig.update_layout(height=190*len(results),template='plotly_dark',showlegend=False)
    st.caption('各子图具有独立纵轴和阈值。红线：预测；黄线：真实标签。不同方法分数不能当作同一种概率。')
    st.plotly_chart(fig,width='stretch')
    if truth is not None:
        st.caption('接缝采用 ±0.2 秒的一对一匹配。这里展示当前录音的结果，不是整套数据集的性能。')
    st.dataframe(pd.DataFrame(rows),width='stretch',hide_index=True)
