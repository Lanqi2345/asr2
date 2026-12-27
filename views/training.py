import streamlit as st
import pandas as pd
import joblib
from config import MODELS,DetectionConfig
from src.train import train_model
from .common import get_manifest

def render():
    st.header('模型训练')
    manifest=get_manifest()
    if not manifest:
        return
    st.caption('D 排除自然突变困难负样本；E 增加该类负样本。两者使用相同特征、基础训练集标准化参数和随机种子。为了有效对照，请使用相同森林参数。')
    algorithms=st.multiselect('训练方案',['D','E'],default=['D','E'])
    trees=st.number_input('决策树数量',min_value=10,max_value=1000,value=200,step=10)
    depth=st.number_input('最大深度（0 表示不限制）',min_value=0,max_value=100,value=0)
    if st.button('开始训练并保存',type='primary'):
        for a in algorithms:
            st.write(f'方案 {a}：提取候选点特征…')
            bar=st.progress(0.)
            bundle=train_model(manifest,a,n_estimators=int(trees),max_depth=int(depth) or None,progress=bar.progress)
            st.session_state.pop('detection_result',None)
            st.session_state.pop('evaluation_report',None)
            st.success(f'{a} 已保存到 models/{a}.joblib，耗时 {bundle["elapsed"]:.2f} 秒')
    st.subheader('已保存模型')
    st.caption('只加载本项目本地训练的可信 joblib 文件。反序列化不可信模型可能执行代码。')
    for a in ('D','E'):
        path=MODELS/f'{a}.joblib'
        if not path.exists():
            st.info(f'{a} 尚未训练')
            continue
        b=joblib.load(path)
        st.write(f'{a} · 训练音频 {b["train_audio_count"]} · 正常候选 {b["class_counts"]["normal"]} · 剪接候选 {b["class_counts"]["splice"]}')
        if b['synthetic']:
            st.warning('此模型包含模拟数据，只能用于流程演示')
        imp=pd.DataFrame({'特征':b['feature_names'],'重要性':b['model'].feature_importances_}).sort_values('重要性',ascending=False)
        st.bar_chart(imp.head(20).set_index('特征'))
        with st.expander(f'{a} 模型配置'):
            st.json({k:b[k] for k in ('schema','scales','step','params','dataset_fingerprint')})
