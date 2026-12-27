import streamlit as st
from config import prepare_dirs
from src.real_data import real_paths
from views import detection,comparison,dataset,training,evaluation

st.set_page_config(page_title='音频剪接检测与声学分析平台',page_icon=None,layout='wide')
prepare_dirs()
st.markdown('''<style>
.stApp { background: #081426; }
[data-testid="stSidebar"] { background: #0d2038; border-right: 1px solid #193c5b; }
h1,h2,h3 { color: #e7f4ff; }
[data-testid="stMetric"] { background: #102840; border-top: 2px solid #23c7c2; padding: 16px; border-radius: 7px; }
.stButton>button[kind="primary"] { background: #067b9c; border: none; }
</style>''',unsafe_allow_html=True)
st.title('音频剪接检测与声学分析平台')
st.caption('Audio Splicing Detection & Localization')
pages={'音频检测':detection,'算法对比':comparison,'数据集管理':dataset,'模型训练':training,'实验评估':evaluation}
page=st.sidebar.radio('工作台',list(pages),index=2 if real_paths().ground_truth.exists() else 0)
with st.sidebar.expander('关于平台'):
    st.caption('研究原型，参考方法的简化实现，非论文严格复现。结果仅表示疑似剪接，不能证明篡改。')
    st.caption('CPU 本地处理 · 检测仅使用声学特征')
try:
    pages[page].render()
except (ValueError, OSError, KeyError) as exc:
    st.error(str(exc))
    st.caption('请检查音频、数据清单与模型配置。详细使用说明见 README.md。')
