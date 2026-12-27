"""单任务审核界面：一条文稿、一个播放器、一次保存。"""
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from src.real_data import REVIEW_STATES,audit_dataset
from src.audio_decode import decode_dataset
from src.forced_alignment import read_alignments,partition_pcm,review_alignment,batch_align
from src.semantic_splicing import effective_labels,review_sample
from src.dataset_visualization import alignment_figure,splicing_figure
from src.preprocessing import Audio,wav_bytes

METHOD_NAMES={'M1':'替换目标句','M2':'插入目标句','M3':'删除目标句','M4':'目标句开始处换来源','M5':'目标句结束后换来源'}
PROBLEM_STATES=[s for s in REVIEW_STATES if s not in ('待审核','审核通过')]

def _move(ids,current,cursor,delta=1):
    st.session_state[cursor]=ids[(ids.index(current)+delta)%len(ids)]

def _select(label,ids,key,cursor,format_func=None):
    requested=st.session_state.pop(cursor,None)
    if requested in ids:
        st.session_state[key]=requested
    elif st.session_state.get(key) not in ids:
        st.session_state[key]=ids[0]
    return st.selectbox(label,ids,format_func=format_func or str,key=key)

def _notice():
    message=st.session_state.pop('review_notice',None)
    if message:
        st.success(message)

def _invalidate():
    st.session_state.pop('detection_result',None)
    st.session_state.pop('evaluation_report',None)

def _candidate_name(row):
    base=row['splice_direction'].split('_')[0]
    environment={'A':'校园录音','B':'自习室录音'}.get(base,base)
    variant=' · 插在前面' if row['splice_direction'].endswith('_before') else ' · 插在后面' if row['splice_direction'].endswith('_after') else ''
    return f'说话人 {row["speaker_id"]} · 主题 {row["topic_id"]} · {METHOD_NAMES.get(row["splice_method"],row["splice_method"])} · {environment}为主体'+variant

def review_page(paths):
    rows=[r for r in effective_labels(paths) if r['is_spliced']]
    st.subheader('逐条审核样本')
    st.caption('先读文稿，再听音频；确认句子完整、组合说得通。保存后自动进入下一条。')
    _notice()
    if not rows:
        st.info('还没有剪接候选。先准备录音、检查切句，再到“更多工具 → 生成样本”。')
        return
    pending=sum(r['review_status']=='待审核' for r in rows)
    passed=sum(r['review_status']=='审核通过' for r in rows)
    problems=len(rows)-pending-passed
    a,b,c=st.columns(3)
    a.metric('待审核',pending)
    b.metric('已通过',passed)
    c.metric('已标记问题',problems)
    st.progress((len(rows)-pending)/len(rows),text=f'已处理 {len(rows)-pending} / {len(rows)} 条')
    bucket=st.radio('显示哪些样本',['待审核','全部','已通过','有问题'],horizontal=True,key='quality_filter')
    choices=[r for r in rows if bucket=='全部' or (bucket=='待审核' and r['review_status']=='待审核') or
             (bucket=='已通过' and r['review_status']=='审核通过') or (bucket=='有问题' and r['review_status'] in PROBLEM_STATES)]
    if not choices:
        st.info('这个分类下没有样本。可以切换上方筛选，或到“更多工具”导出已通过的数据。')
        return
    by_id={r['audio_id']:r for r in choices}
    ids=list(by_id)
    selected=_select('当前样本',ids,'quality_candidate','quality_cursor',lambda k:_candidate_name(by_id[k]))
    row=by_id[selected]
    st.caption(f'当前列表第 {ids.index(selected)+1} / {len(ids)} 条 · {row["review_status"]}')
    with st.container(border=True):
        st.markdown('**这条录音应该说的内容**')
        st.write(row['generated_transcript'])
    data,sr=sf.read(row['file_path'],dtype='float32')
    ranges=['完整音频']+[f'接缝 {i+1} 附近' for i in range(len(row['splice_times']))]
    listening=st.radio('试听范围',ranges,horizontal=True,key='review_listen_'+selected)
    if listening=='完整音频':
        st.audio(wav_bytes(Audio(data,sr)),format='audio/wav')
    else:
        i=ranges.index(listening)-1
        t=row['splice_times'][i]
        st.caption(f'{t:.3f} 秒处，前后各 2 秒')
        st.audio(wav_bytes(Audio(data,sr),max(0,t-2),min(len(data)/sr,t+2)),format='audio/wav')
    with st.form('quality_review_'+selected):
        status=st.selectbox('审核结论',REVIEW_STATES,index=REVIEW_STATES.index(row['review_status']),
                            format_func=lambda s:{'待审核':'暂不决定','审核通过':'通过：语句完整，组合合理',
                                                  '语义不连贯':'有问题：语义不连贯','存在明显断字':'有问题：存在断字',
                                                  '对齐错误':'有问题：切句位置错误','需要重新生成':'需要重新生成','排除样本':'排除这条样本'}[s],key='quality_verdict_'+selected)
        note=st.text_input('备注（可选）',key='quality_note_'+selected)
        confirm=st.checkbox('我已回听音频并核对文稿',key='quality_confirm_'+selected)
        submitted=st.form_submit_button('保存并审核下一条',type='primary',key='quality_save')
    if submitted:
        if status=='审核通过' and not confirm:
            st.warning('通过前，请先试听并勾选已核对文稿。')
        else:
            review_sample(paths,selected,status,note,confirm)
            _invalidate()
            _move(ids,selected,'quality_cursor')
            st.session_state['review_notice']=f'已保存：{status}'
            st.rerun()
    left,right=st.columns(2)
    left.button('上一条',on_click=_move,args=(ids,selected,'quality_cursor',-1),key='quality_previous',width='stretch')
    right.button('先跳过，看下一条',on_click=_move,args=(ids,selected,'quality_cursor'),key='quality_skip',width='stretch')
    with st.expander('不确定怎么判断？'):
        st.markdown('**可以通过**：内容与文稿一致、没有断字，上下文能理解。替换观点或删除条件本身是实验设计。\n\n**标记问题**：多出半个字、漏字、无解释的重复或矛盾。环境声音变化本身不用排除。\n\n**拿不准**：保留“暂不决定”并跳过。请按内容和音频质量判断，不按检测算法能否识别来筛选。')
    with st.expander('对照原始文稿和录音'):
        for environment,text in row['original_transcript'].items():
            st.markdown(f'**原始 {environment}**')
            st.write(text)
            source=next((s for s in row['segment_sequence'] if s['environment']==environment),None)
            if source:
                st.audio(source['decoded_path'],format='audio/wav')
    with st.expander('查看波形与接缝位置'):
        st.plotly_chart(splicing_figure(data,row),width='stretch',key='quality_wave_'+selected)
        st.caption(f'组合：{row["rule"]}；接缝时间：'+', '.join(f'{t:.3f} 秒' for t in row['splice_times']))

def alignment_page(paths,decoded):
    normal=[r for r in decoded if r['sample_type']=='normal']
    st.subheader('检查目标句是否切完整')
    st.caption('主要听橙色目标句：开头和结尾不要缺字。发现问题时再展开微调。')
    _notice()
    if not normal:
        st.info('请先到“准备数据”完成录音准备。')
        return
    alignments=read_alignments(paths)
    checked=sum(r['review_status']=='审核通过' for r in alignments)
    st.progress(checked/len(normal),text=f'已确认 {checked} / {len(normal)} 条原始录音')
    lookup={r['file_name']:r for r in normal}
    ids=list(lookup)
    selected=_select('选择原始录音',ids,'align_file','align_cursor')
    row=lookup[selected]
    a=next((r for r in alignments if r['file_name']==selected),None)
    if not a or a['alignment_status']!='success':
        st.info('该条尚未成功切句。请在下方“自动切句工具”中运行。')
    else:
        data,sr=sf.read(row['decoded_path'],dtype='int16')
        p,t,s=partition_pcm(data,a['target_start_sample'],a['target_end_sample'])
        with st.container(border=True):
            st.markdown('**目标句应该是**')
            st.write(row['target'])
        labels={'目标句':t,'前一句':p,'后一句':s,'完整录音':data}
        scope=st.radio('试听部分',list(labels),horizontal=True,key='alignment_listen_'+selected)
        y=labels[scope]
        if len(y):
            st.audio(wav_bytes(Audio(y.astype(np.float32)/32768,sr)),format='audio/wav')
        with st.expander('边界不合适？微调时间'):
            st.plotly_chart(alignment_figure(data.astype(float)/32768,a['target_start_sample'],a['target_end_sample']),width='stretch',key='alignment_wave_'+selected)
            c1,c2=st.columns(2)
            boundary_key=f'{selected}_{a["target_start_sample"]}_{a["target_end_sample"]}'
            begin=c1.number_input('目标开始 / 秒',0.,float(row['decoded_duration']),float(a['target_start']),step=.01,format='%.5f',key='align_begin_'+boundary_key)
            end=c2.number_input('目标结束 / 秒',0.,float(row['decoded_duration']),float(a['target_end']),step=.01,format='%.5f',key='align_end_'+boundary_key)
        if st.button('目标句完整，保存并检查下一条',type='primary',key='alignment_confirm'):
            start_sample,end_sample=round(begin*sr),round(end*sr)
            review_alignment(paths,selected,start_sample,end_sample,'审核通过','用户确认目标句完整')
            _invalidate()
            _move(ids,selected,'align_cursor')
            st.session_state['review_notice']='已保存切句复核。修改边界的相关候选需要重新生成。' if (start_sample,end_sample)!=(a['target_start_sample'],a['target_end_sample']) else '已确认这条目标句完整。'
            st.rerun()
        st.button('先跳过，看下一条',on_click=_move,args=(ids,selected,'align_cursor'),key='alignment_skip')
        with st.expander('查看前后文稿'):
            st.write('前一句：'+row['prefix'])
            st.write('后一句：'+row['suffix'])
    with st.expander('自动切句工具'):
        from .real_dataset import alignment_backend
        scope=st.selectbox('处理范围',['当前录音','先处理 1-1-A/B','全部正常录音','失败录音'],key='align_scope')
        force=st.checkbox('重新运行并重置所选录音的人工微调',key='align_force')
        if st.button('运行自动切句',key='alignment_run'):
            targets=[selected] if scope=='当前录音' else ['1-1-A.m4a','1-1-B.m4a'] if scope=='先处理 1-1-A/B' else None if scope=='全部正常录音' else [r['file_name'] for r in alignments if r['alignment_status']=='failed']
            if targets==[]:
                st.info('没有失败录音。')
            else:
                with st.spinner('正在切句…'):
                    bar=st.progress(0.)
                    results=batch_align(decoded,paths,names=targets,force=force,progress=bar.progress,aligner=alignment_backend())
                st.success(f'完成 {sum(r["alignment_status"]=="success" for r in results)} / {len(results)} 条')
                st.rerun()
        if alignments:
            st.dataframe(pd.DataFrame(alignments)[['file_name','alignment_status','review_status','error']],width='stretch')

def preparation_page(paths,report,decoded):
    st.subheader('准备原始录音')
    st.caption('已有录音准备完成后，日常审核不需要重复执行。')
    if report:
        a,b,c=st.columns(3)
        a.metric('原始录音',report['actual_audio_count'])
        b.metric('文稿匹配',report['matched_count'])
        c.metric('已解码',len(decoded))
        if report['ready'] and len(decoded)==report['actual_audio_count']:
            st.success('录音已准备好，可以去“检查切句”或“审核样本”。')
        for key,label in [('missing_files','缺失文件'),('missing_transcripts','缺失文稿'),('duplicate_records','重复记录'),
                          ('duplicate_audio','重复文件名'),('errors','异常文件'),('missing_ab_pairs','缺少 A/B 配对')]:
            if report[key]:
                st.error(f'{label}：{report[key]}')
    if st.button('检查并准备录音',type='primary',key='decode_real'):
        with st.spinner('检查文件和文稿，并准备可播放的音频…'):
            current=audit_dataset(paths)
            if not current['ready']:
                st.warning('检查发现问题，请按列表修正后重试。')
                st.rerun()
            bar=st.progress(0.)
            result=decode_dataset(current,paths,progress=bar.progress)
        if result['errors']:
            st.error(str(result['errors']))
        else:
            st.session_state['review_notice']=f'已准备 {len(result["records"])} 条录音。'
            _invalidate()
            st.rerun()
    _notice()
    with st.expander('原始录音、文稿与检查详情'):
        if st.button('重新检查文件',key='real_scan'):
            audit_dataset(paths)
            st.rerun()
        if report and report['records']:
            rows=report['records']
            name=st.selectbox('原始录音',[r['file_name'] for r in rows],key='raw_listen')
            row=next(r for r in rows if r['file_name']==name)
            if Path(row['file_path']).suffix.lower()=='.m4a':
                st.audio(Path(row['file_path']).read_bytes(),format='audio/mp4')
            else:
                st.audio(row['file_path'])
            st.write(row['prefix']+row['target']+row['suffix'] if row['sample_type']=='normal' else '自然事件：'+row['natural_event'])
            st.dataframe(pd.DataFrame(rows)[['file_name','sample_type','speaker_id','environment','duration']],width='stretch')
