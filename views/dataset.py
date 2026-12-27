from pathlib import Path
import streamlit as st
import pandas as pd
from config import DATA
from src.dataset_builder import scan_sources,build_dataset,create_demo,TYPES
from src.preprocessing import load_audio,wav_bytes
from src.utils import dump_json
from .common import get_manifest

def render_legacy():
    st.header('数据集管理')
    st.caption('真实录音目录：data/raw/{normal,natural_events,cross_environment,cross_device}；元数据文件：data/raw/metadata.csv。')
    st.caption('此历史入口仅供程序回归测试，不允许对真实录音做随机位置剪接。真实数据请使用语义审核流程。')
    use_demo=st.checkbox('使用模拟信号来源（仅软件测试）',value=True,disabled=True)
    root=DATA/'demo'/'sources'
    if use_demo and st.button('生成少量模拟来源'):
        create_demo(root)
        st.success('已生成 12 个独立模拟来源组；不是真实语音或真实自然事件')
    records,errors=scan_sources(root)
    st.write(f'扫描到 {len(records)} 个可读文件；{len(errors)} 个无效文件')
    if errors:
        st.dataframe(pd.DataFrame(errors))
    if records:
        table=pd.DataFrame(records)
        if st.button('扫描并保存原始录音清单'):
            dump_json(DATA/'labels'/'sources.json',{'sources':records,'errors':errors})
            st.success('已保存 data/labels/sources.json')
        st.download_button('下载原始录音清单 CSV',table.to_csv(index=False).encode('utf-8-sig'),'sources.csv')
        st.dataframe(table,width='stretch')
        for col,label in [('speaker_id','说话人'),('environment','环境'),('device_id','设备')]:
            with st.expander(f'{label}分布'):
                st.bar_chart(table[col].value_counts())
    count=st.number_input('新增剪接样本总数（正常来源全部保留）',min_value=3,max_value=20000,value=60,step=3)
    types=st.multiselect('合成类型',TYPES,default=TYPES)
    seed=st.number_input('固定随机种子',min_value=0,value=42)
    if st.button('生成带标签数据集',type='primary'):
        if not types:
            raise ValueError('至少选择一种剪接类型')
        with st.spinner('先划分来源组，再在各集合内合成…'):
            manifest=build_dataset(records,count=int(count),types=types,seed=int(seed))
        st.session_state.pop('detection_result',None)
        st.session_state.pop('evaluation_report',None)
        st.success(f'已生成 {len(manifest["records"])} 条音频；当前清单已更新。已有模型需重新训练。')
        for warning in manifest['warnings']:
            st.warning(warning)
    manifest=get_manifest()
    if not manifest:
        return
    data=pd.DataFrame(manifest['records'])
    st.subheader('当前数据集')
    st.dataframe(data.groupby(['split','splice_type']).size().rename('数量').reset_index(),width='stretch')
    st.dataframe(data[['audio_id','split','duration','is_spliced','splice_type','splice_times','natural_event']],width='stretch')
    i=st.selectbox('浏览并播放',range(len(data)),format_func=lambda i:data.iloc[i]['audio_id'])
    row=data.iloc[i]
    st.write('真实剪接时间 / 秒：',row['splice_times'])
    st.audio(wav_bytes(load_audio(row['file_path'])),format='audio/wav')
    st.download_button('下载标签 CSV',data.to_csv(index=False).encode('utf-8-sig'),'labels.csv')

def render():
    from .real_dataset import render as render_real
    render_real()
