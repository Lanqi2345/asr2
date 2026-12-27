import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def diagnostic_figure(audio, features, result, truth=None):
    fig=make_subplots(rows=4,cols=1,shared_xaxes=True,vertical_spacing=.045,
                      subplot_titles=('原始波形','梅尔频谱 / dB（绝对参考）','局部背景噪声 / dB','检测得分'))
    stride=max(1,len(audio.samples)//18000)
    # 波形包络保留短时瞬态峰值，避免下采样漏掉拍击。
    y=audio.samples
    if stride>1:
        usable=y[:len(y)//stride*stride].reshape(-1,stride)
        times=np.arange(len(usable))*stride/audio.sr
        fig.add_trace(go.Scattergl(x=times,y=usable.max(axis=1),line=dict(color='#23c7c2',width=1),name='波形峰值'),row=1,col=1)
        fig.add_trace(go.Scattergl(x=times,y=usable.min(axis=1),line=dict(color='#23c7c2',width=1),showlegend=False),row=1,col=1)
    else:
        fig.add_trace(go.Scattergl(x=np.arange(len(y))/audio.sr,y=y,line=dict(color='#23c7c2'),name='波形'),row=1,col=1)
    ds=max(1,len(features.times)//1200)
    fig.add_trace(go.Heatmap(x=features.times[::ds],y=np.arange(40),z=features.mel_db[:,::ds],colorscale='Blues',showscale=False),row=2,col=1)
    fig.add_trace(go.Scattergl(x=features.times,y=features.noise_db,line=dict(color='#3a9cff'),name='噪声'),row=3,col=1)
    fig.add_trace(go.Scattergl(x=result.times,y=result.scores,line=dict(color='#23c7c2'),name='得分'),row=4,col=1)
    fig.add_hline(y=result.threshold,line_dash='dash',line_color='#ffbe6b',row=4,col=1)
    for p in result.points:
        fig.add_vline(x=p['time'],line_color='#ff5c6c',line_width=1)
    for t in truth or []:
        fig.add_vline(x=t,line_color='#e9d56f',line_dash='dot')
    fig.update_layout(height=850,template='plotly_dark',paper_bgcolor='#0b182d',plot_bgcolor='#0b182d',margin=dict(l=30,r=20,t=50,b=30))
    fig.update_xaxes(range=[0,audio.duration])
    fig.update_xaxes(title_text='录音时间 / 秒',row=4,col=1)
    return fig
