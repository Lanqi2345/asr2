import json
import streamlit as st
import pandas as pd
import plotly.express as px
from config import RESULTS
from src.evaluate import evaluate_dataset,export_evaluation
from .common import get_manifest,parameters,ALGORITHMS

def render():
    st.header('实验评估')
    manifest=get_manifest()
    if not manifest:
        return
    algorithms=st.multiselect('评估方案',list(ALGORITHMS),default=['A','B','C'],format_func=ALGORITHMS.get)
    split=st.selectbox('评估集合',['test','val'],format_func=lambda s:'独立测试集（参数必须预先冻结）' if s=='test' else '验证集（用于确定参数）')
    tolerance=st.selectbox('一对一定位容差 / 秒',[.2,.1,.5])
    cfg=parameters('evaluation')
    st.caption('点级 Precision/Recall/F1 与整段音频准确率分开计算。每分钟误报为全部未匹配预测点数 / 全部评估音频分钟数；定位 MAE 只统计匹配成功的点，无匹配显示为空。')
    frozen=st.checkbox('已在验证集确定并冻结参数，未根据此测试集调参') if split=='test' else True
    if st.button('开始独立评估',type='primary'):
        if not algorithms:
            raise ValueError('请选择评估算法')
        if not frozen:
            st.warning('正式测试需先冻结参数；可先在验证集探索。')
            return
        bar=st.progress(0.)
        with st.spinner('逐条运行检测与一对一匹配…'):
            report=evaluate_dataset(manifest,algorithms,cfg,tolerance,split,progress=bar.progress)
        export_evaluation(report,RESULTS/split)
        st.session_state['evaluation_report']=report
    report=st.session_state.get('evaluation_report')
    if not report:
        return
    st.caption(f'下方为最近一次运行：集合 {report["split"]}，容差 ±{report["tolerance"]} 秒。结果及配置保存在 results/{report["split"]}/。')
    if report['synthetic']:
        st.warning('模拟数据运行结果，不可解释为真实录音检测性能。')
    for w in report['warnings']:
        st.warning(w)
    summary=pd.DataFrame(report['summary'])
    st.dataframe(summary,width='stretch')
    melted=summary.melt(id_vars='algorithm',value_vars=['precision','recall','f1','audio_accuracy','normal_false_alarm_rate'])
    st.plotly_chart(px.bar(melted,x='algorithm',y='value',color='variable',barmode='group',range_y=[0,1]),width='stretch')
    st.subheader('整段音频混淆矩阵')
    cols=st.columns(len(summary))
    for col,r in zip(cols,report['summary']):
        z=[[r['audio_tn'],r['audio_fp']],[r['audio_fn'],r['audio_tp']]]
        fig=px.imshow(z,x=['预测正常','预测疑似'],y=['真实正常','真实剪接'],text_auto=True,title=r['algorithm'],color_continuous_scale='Blues')
        fig.update_layout(coloraxis_showscale=False)
        col.plotly_chart(fig,width='stretch')
    breakdown=pd.DataFrame(report['breakdown'])
    st.subheader('按剪接与自然突变类型统计')
    st.dataframe(breakdown,width='stretch')
    natural=breakdown[(breakdown['group']=='natural_event') & (breakdown['value']!='none')]
    if len(natural):
        st.plotly_chart(px.bar(natural,x='value',y='normal_false_alarm_rate',color='algorithm',barmode='group',range_y=[0,1]),width='stretch')
    splice=breakdown[breakdown['group']=='splice_type']
    st.plotly_chart(px.bar(splice,x='value',y='f1',color='algorithm',barmode='group',range_y=[0,1]),width='stretch')
    st.download_button('导出汇总 CSV',summary.to_csv(index=False).encode('utf-8-sig'),'summary.csv')
    st.download_button('导出完整评估 JSON',json.dumps(report,ensure_ascii=False,indent=2),'evaluation.json')
