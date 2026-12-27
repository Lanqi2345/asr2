import json
import streamlit as st
import plotly.graph_objects as go
from src.audio_editor import edit_audio,save_edit,OPERATIONS
from src.dataset_visualization import waveform_trace
from .common import choose_audio

def _go_detect():
    st.session_state['main_nav']='音频检测'
    st.session_state['detection_source']='刚生成的音频'

def _range(label,audio,key,default=None):
    duration=audio.duration
    step=min(.01,1/audio.sr) if duration<.1 else .01
    return st.slider(label,0.,duration,default or (0.,duration),step=step,format='%.3f 秒',key=key)

def render():
    st.header('音频剪辑')
    st.caption('选择音频与时间范围，生成剪辑结果后可直接检测或下载。')
    operation=st.selectbox('剪辑操作',list(OPERATIONS),format_func=OPERATIONS.get,key='edit_operation')
    st.markdown('**主音频**')
    base,base_record,base_name=choose_audio('editor')
    if base is None:
        return
    from src.preprocessing import wav_bytes
    st.audio(wav_bytes(base),format='audio/wav')
    if operation=='insert':
        position=st.slider('插入位置',0.,base.duration,base.duration/2,step=min(.01,base.duration),format='%.3f 秒',key='edit_at_'+base_name)
        start,end=0.,base.duration
    else:
        default=(base.duration/3,base.duration*2/3) if operation in ('delete','replace') else (0.,base.duration)
        start,end=_range('主音频时间范围',base,'edit_range_'+base_name+'_'+operation,default)
        position=None
    donor=donor_record=donor_name=None
    donor_start=0.
    donor_end=None
    if operation in ('concat','replace','insert'):
        st.markdown('**第二段音频**')
        donor,donor_record,donor_name=choose_audio('editor_donor')
        if donor is None:
            return
        donor_start,donor_end=_range('第二段音频时间范围',donor,'edit_donor_range_'+donor_name)
    signature=(operation,base_name,start,end,donor_name,donor_start,donor_end,position)
    if st.button('生成剪辑音频',type='primary',key='editor_generate'):
        result=edit_audio(base,operation,start,end,donor,donor_start,donor_end,position,
                          base_truth=base_record.get('splice_times') if base_record else None,
                          donor_truth=donor_record.get('splice_times') if donor_record else None)
        save_edit(result)
        st.session_state['edited_result']=result
        st.session_state['edited_signature']=signature
    result=st.session_state.get('edited_result')
    if result is None or st.session_state.get('edited_signature')!=signature:
        return
    st.subheader('剪辑结果')
    st.caption(f'时长 {result.audio.duration:.3f} 秒 · 新拼接位置 '+(', '.join(f'{t:.3f}秒' for t in result.metadata['new_splice_times']) or '无内部新接缝'))
    st.audio(result.wav,format='audio/wav')
    fig=go.Figure(waveform_trace(result.audio.samples,result.audio.sr))
    for t in result.metadata['new_splice_times']:
        fig.add_vline(x=t,line_color='#ff5c6c',line_dash='dash')
    fig.update_layout(height=240,template='plotly_dark',xaxis_title='剪辑后的时间 / 秒',margin=dict(t=15,b=30))
    st.plotly_chart(fig,width='stretch',key='edited_wave')
    c1,c2=st.columns(2)
    c1.download_button('下载 WAV',result.wav,'edited_audio.wav',mime='audio/wav',width='stretch')
    c2.button('检测这段音频',on_click=_go_detect,width='stretch',key='editor_detect')
    with st.expander('剪辑信息'):
        st.download_button('下载剪辑标签 JSON',json.dumps(result.metadata,ensure_ascii=False,indent=2),'edited_audio.json')
