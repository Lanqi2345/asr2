import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .dataset_visualization import waveform_trace

def result_figure(audio,result,truth=None):
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.12,subplot_titles=('音频波形','疑似剪接得分'))
    fig.add_trace(waveform_trace(audio.samples,audio.sr),row=1,col=1)
    fig.add_trace(go.Scattergl(x=result.times,y=result.scores,line=dict(color='#23c7c2'),name='检测得分'),row=2,col=1)
    fig.add_hline(y=result.threshold,line_dash='dash',line_color='#ffbe6b',row=2,col=1)
    for point in result.points:
        fig.add_vline(x=point['time'],line_color='#ff5c6c',line_width=1)
    for time in truth or []:
        fig.add_vline(x=time,line_color='#e9d56f',line_dash='dot')
    fig.update_layout(height=460,template='plotly_dark',showlegend=False,margin=dict(t=45,b=30,l=35,r=15))
    fig.update_xaxes(range=[0,audio.duration])
    fig.update_xaxes(title_text='录音时间 / 秒',row=2,col=1)
    return fig

def acoustic_figure(features):
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.12,subplot_titles=('梅尔频谱 / dB','背景噪声 / dB'))
    ds=max(1,len(features.times)//1200)
    fig.add_trace(go.Heatmap(x=features.times[::ds],y=np.arange(40),z=features.mel_db[:,::ds],colorscale='Blues',showscale=False),row=1,col=1)
    fig.add_trace(go.Scattergl(x=features.times,y=features.noise_db,line=dict(color='#23c7c2')),row=2,col=1)
    fig.update_layout(height=460,template='plotly_dark',showlegend=False,margin=dict(t=45,b=30,l=35,r=15))
    fig.update_xaxes(title_text='录音时间 / 秒',row=2,col=1)
    return fig

