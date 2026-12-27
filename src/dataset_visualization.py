import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS={'P':'#3a9cff','T':'#ffad55','S':'#23c78d','A':'#3a9cff','B':'#23c7c2'}

def waveform_trace(samples,sr=16000,name='波形'):
    stride=max(1,len(samples)//14000)
    if stride>1:
        chunks=samples[:len(samples)//stride*stride].reshape(-1,stride)
        positions=np.arange(len(chunks))*stride
        # 交错最大/最小包络保留拍击峰，不改变水平坐标。
        x=np.repeat(positions/sr,2)
        y=np.column_stack([chunks.min(axis=1),chunks.max(axis=1)]).ravel()
    else:
        x=np.arange(len(samples))/sr
        y=samples
    return go.Scattergl(x=x,y=y,line=dict(color='#c2d9eb',width=.7),name=name)

def alignment_figure(samples,start,end,sr=16000):
    fig=go.Figure(waveform_trace(samples,sr))
    for part,a,b in [('P',0,start),('T',start,end),('S',end,len(samples))]:
        fig.add_vrect(x0=a/sr,x1=b/sr,fillcolor=COLORS[part],opacity=.2,line_width=0,
                      annotation_text=part,annotation_position='top left')
    fig.update_layout(height=290,template='plotly_dark',xaxis_title='真实解码音频时间 / 秒',yaxis_title='原始幅度')
    return fig

def splicing_figure(samples,row,sr=16000):
    fig=go.Figure(waveform_trace(samples,sr))
    for s in row['segment_sequence']:
        fig.add_vrect(x0=s['output_start_sample']/sr,x1=s['output_end_sample']/sr,
                      fillcolor=COLORS[s['environment']],opacity=.23,line_width=0,
                      annotation_text=f'{s["part"]}_{s["environment"]}',annotation_position='top left')
    for t in row['splice_times']:
        fig.add_vline(x=t,line_dash='dash',line_color='#ff5c6c')
    fig.update_layout(height=300,template='plotly_dark',xaxis_title='输出音频时间 / 秒',yaxis_title='幅度')
    return fig
