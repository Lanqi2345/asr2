import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.detectors import detect, ModelUnavailable
from src.evaluate import match_points
from .common import choose_audio,parameters,ALGORITHMS

def render():
    st.header('算法对比')
    audio,record,name=choose_audio('compare')
    algorithms=st.multiselect('同时运行的方法',list(ALGORITHMS),default=['A','B','C'],format_func=ALGORITHMS.get)
    cfg=parameters('compare')
    has_truth=st.checkbox('手动提供真实标签（上传音频时）',value=False)
    manual=st.text_input('真实剪接时间 / 秒，逗号分隔；留空表示已知正常') if has_truth else ''
    tolerance=st.selectbox('定位容差 / 秒',[.2,.1,.5])
    if audio is None or not st.button('运行算法对比',type='primary'):
        return
    truth=record['splice_times'] if record else None
    if has_truth:
        truth=[float(s.strip()) for s in manual.split(',') if s.strip()]
        if any(t<0 or t>audio.duration for t in truth):
            raise ValueError('真实点必须位于音频时间范围内')
    if not algorithms:
        st.info('请至少选择一个方法')
        return
    fig=make_subplots(rows=len(algorithms),cols=1,shared_xaxes=True,subplot_titles=[ALGORITHMS[a] for a in algorithms])
    rows=[]
    for i,a in enumerate(algorithms,1):
        try:
            r=detect(audio,a,cfg)
        except ModelUnavailable as exc:
            st.warning(str(exc))
            continue
        fig.add_trace(go.Scatter(x=r.times,y=r.scores,name=a),row=i,col=1)
        fig.add_hline(y=r.threshold,line_dash='dash',row=i,col=1)
        for p in r.points:
            fig.add_vline(x=p['time'],line_color='#ff5c6c',row=i,col=1)
        for t in truth or []:
            fig.add_vline(x=t,line_color='#e9d56f',line_dash='dot',row=i,col=1)
        row={'算法':a,'分数单位':r.score_kind,'疑似点数':len(r.points),'耗时 / 秒':r.elapsed}
        if truth is not None:
            m=match_points(truth,[p['time'] for p in r.points],tolerance)
            row.update({'定位 TP':m['tp'],'误报点 FP':m['fp'],'漏检 FN':m['fn'],
                        '平均定位误差 / 秒':sum(p[2] for p in m['pairs'])/len(m['pairs']) if m['pairs'] else None})
        rows.append(row)
    fig.update_layout(height=230*len(algorithms),template='plotly_dark')
    st.caption('各子图具有独立纵轴和阈值。红线：预测；黄线：真实标签。不同方法分数不能当作同一种概率。')
    st.plotly_chart(fig,width='stretch')
    st.dataframe(pd.DataFrame(rows),width='stretch')
