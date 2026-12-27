"""P/T/S 语义剪接、采样级真实标签、独立审核与正式集导出。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import soundfile as sf
from .utils import dump_json,load_json,fingerprint
from .real_data import file_sha,read_csv_safe,REVIEW_STATES
from .grouped_dataset import create_split_plan,apply_split
from .forced_alignment import read_alignments

METHODS={'M1':'M1_replace','M2':'M2_insert','M3':'M3_delete','M4':'M4_switch_start','M5':'M5_switch_end'}

def _alignment_map(records,paths):
    current={r['file_name']:r for r in records}
    usable={}
    issues=[]
    for a in read_alignments(paths):
        r=current.get(a['file_name'])
        if not r or r['sample_type']!='normal' or a['alignment_status']!='success':
            continue
        if a.get('review_status') in ('对齐错误','需要重新生成'):
            issues.append(f'{a["file_name"]} 已被人工标记为对齐错误，暂不参与生成')
            continue
        if a.get('decoded_sha256')!=r['decoded_sha256'] or a.get('transcript_sha256')!=fingerprint([r['prefix'],r['target'],r['suffix']]):
            issues.append(f'{a["file_name"]} 对齐缓存与当前解码/文稿不一致')
            continue
        usable[r['file_name']]=(r,a)
    return usable,issues

def preview_plans(records,paths,methods=None,speakers=None,topics=None,include_nondefault=False):
    methods=methods or list(METHODS)
    if any(m not in METHODS for m in methods):
        raise ValueError('只支持 M1–M5')
    plan=create_split_plan(records,paths)
    aligned,issues=_alignment_map(records,paths)
    pairs={}
    for name,(r,a) in aligned.items():
        if speakers and r['speaker_id'] not in speakers:
            continue
        if topics and r['topic_id'] not in topics:
            continue
        pairs.setdefault(r['group_id'],{})[r['environment']]=(r,a)
    output=[]
    for group,pair in sorted(pairs.items()):
        if set(pair)!={'A','B'}:
            issues.append(f'{group} 缺少可用的 A/B 真实对齐结果')
            continue
        for method in methods:
            speaker,topic=group.split('-')
            default_m1=speaker=='1' or (speaker=='2' and topic in ('1','2','3'))
            default_m3=speaker=='2' and topic in ('4','5')
            if not include_nondefault and ((method=='M1' and not default_m1) or (method=='M3' and not default_m3)):
                continue
            for base in ('A','B'):
                other='B' if base=='A' else 'A'
                variants= ['before','after'] if method=='M2' else ['default']
                for variant in variants:
                    rules={
                        'M1':[(base,'P'),(other,'T'),(base,'S')],
                        'M2':[(base,'P'),(other,'T'),(base,'T'),(base,'S')] if variant=='before' else [(base,'P'),(base,'T'),(other,'T'),(base,'S')],
                        'M3':[(base,'P'),(base,'S')],
                        'M4':[(base,'P'),(other,'T'),(other,'S')],
                        'M5':[(base,'P'),(base,'T'),(other,'S')]}
                    segments=[]
                    for environment,part in rules[method]:
                        r,a=pair[environment]
                        start,end={'P':(0,a['target_start_sample']),'T':(a['target_start_sample'],a['target_end_sample']),
                                   'S':(a['target_end_sample'],r['decoded_samples'])}[part]
                        if not 0<=start<end<=r['decoded_samples']:
                            raise ValueError(f'{r["file_name"]} {part} 区间为空或越界，请复核对齐')
                        segments.append(dict(file_name=r['file_name'],source_sha256=r['source_sha256'],decoded_sha256=r['decoded_sha256'],
                                             decoded_path=r['decoded_path'],start_sample=int(start),end_sample=int(end),
                                             part=part,environment=environment,text=r[{'P':'prefix','T':'target','S':'suffix'}[part]]))
                    # ID 基于实际片段而非选项名，防止相同组合通过改名重复生成。
                    audio_id='sp_'+fingerprint([{k:s[k] for k in ('source_sha256','decoded_sha256','start_sample','end_sample')} for s in segments])[:24]
                    row=dict(audio_id=audio_id,speaker_id=speaker,topic_id=topic,group_id=group,
                             splice_method=method,splice_direction=f'{base}_base_{variant}',
                             rule=' + '.join(f'{part}_{env}' for env,part in rules[method]),segments=segments,
                             generated_transcript=''.join(s['text'] for s in segments),
                             original_transcript={env:pair[env][0]['prefix']+pair[env][0]['target']+pair[env][0]['suffix'] for env in ('A','B')},
                             source_names=sorted({s['file_name'] for s in segments}),
                             review_status='待审核',split=plan['fixed'][pair[base][0]['file_name']])
                    output.append(row)
    unique={r['audio_id']:r for r in output}
    rows=list(unique.values())
    dump_json(paths.labels/'composition_plans.json',dict(plans=rows,issues=issues))
    pd.DataFrame([{k:v for k,v in r.items() if k!='segments'} for r in rows]).to_csv(paths.labels/'composition_plans.csv',index=False,encoding='utf-8-sig')
    return rows,issues

def compose_pcm(segments):
    pieces=[]
    splice_samples=[]
    offset=0
    previous=None
    provenance=[]
    for s in segments:
        data,sr=sf.read(s['decoded_path'],dtype='int16')
        info=sf.info(s['decoded_path'])
        if sr!=16000 or info.channels!=1 or info.subtype!='PCM_16':
            raise ValueError('剪接来源必须为统一解码的 16kHz 单声道 PCM16')
        if file_sha(s['decoded_path'])!=s['decoded_sha256']:
            raise ValueError('解码来源内容已改变，请重新对齐/生成')
        begin,end=int(s['start_sample']),int(s['end_sample'])
        if not 0<=begin<end<=len(data):
            raise ValueError('剪接片段区间不合法')
        continuous=previous is not None and previous['source_sha256']==s['source_sha256'] and previous['decoded_sha256']==s['decoded_sha256'] and previous['end_sample']==begin
        if previous is not None and not continuous:
            splice_samples.append(offset)
        pieces.append(data[begin:end])
        provenance.append(dict(s,output_start_sample=offset,output_end_sample=offset+end-begin))
        offset+=end-begin
        previous=s
    if not pieces:
        raise ValueError('组合为空')
    return np.concatenate(pieces),splice_samples,provenance

def read_generated(paths):
    p=paths.labels/'generated_labels.json'
    return load_json(p)['records'] if p.exists() else []

def write_generated(paths,rows):
    dump_json(paths.labels/'generated_labels.json',dict(records=rows,notes='候选样本；只有独立审核通过的派生样本可正式导出'))
    flat=[]
    for r in rows:
        flat.append({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    pd.DataFrame(flat).to_csv(paths.labels/'generated_labels.csv',index=False,encoding='utf-8-sig')

def original_labels(records,split_plan):
    rows=[]
    for r in records:
        natural=r['sample_type']=='natural_events'
        transcript='' if natural else r['prefix']+r['target']+r['suffix']
        rows.append(dict(audio_id='raw_'+r['source_sha256'][:24],file_name=Path(r['decoded_path']).name,
                         file_path=r['decoded_path'],speaker_id=r['speaker_id'],topic_id=r['topic_id'],
                         environment=r['environment'],device_id='unknown',source_files=[r['source_sha256']],
                         source_names=[r['file_name']],source_paths=[r['file_path']],source_speakers=[],
                         group_id=r['group_id'],grouping_policy='natural_record' if natural else 'speaker_topic',
                         splice_method='original',splice_type='natural' if natural else 'normal',splice_direction='',segment_sequence=[],
                         duration=r['decoded_duration'],is_spliced=False,splice_count=0,splice_samples=[],splice_times=[],
                         original_transcript=transcript,generated_transcript=transcript,review_status='原始连续录音',
                         natural_event=r['natural_event'] if natural else 'none',synthetic=False,
                         split=split_plan['fixed'][r['file_name']],decoded_sha256=r['decoded_sha256']))
    return rows

def generate_candidates(plans,records,paths):
    split_plan=create_split_plan(records,paths)  # 生成任何派生音频前冻结分组。
    existing=read_generated(paths)
    indexed={r['audio_id']:r for r in existing}
    digests={r.get('pcm_sha256'):r['audio_id'] for r in existing if r.get('pcm_sha256')}
    count={m:0 for m in METHODS}
    duplicates=[]
    current_sources={r['source_sha256']:r for r in records if r['sample_type']=='normal'}
    for p in plans:
        for s in p['segments']:
            if s['source_sha256'] not in current_sources:
                raise ValueError('禁止使用自然事件或清单外来源剪接')
            source=current_sources[s['source_sha256']]
            if source['speaker_id']!=p['speaker_id'] or source['topic_id']!=p['topic_id']:
                raise ValueError('禁止跨说话人或跨主题剪接')
        y,points,sequence=compose_pcm(p['segments'])
        import hashlib
        digest=hashlib.sha256(y.astype('<i2').tobytes()).hexdigest()
        if p['audio_id'] in indexed:
            if indexed[p['audio_id']].get('pcm_sha256')!=digest:
                raise ValueError('相同组合 ID 的音频已变化，请核查来源')
            continue
        if digest in digests:
            duplicates.append(dict(audio_id=p['audio_id'],same_as=digests[digest]))
            continue
        output=paths.output/'processed'/'spliced'/METHODS[p['splice_method']]/f'{p["audio_id"]}.wav'
        output.parent.mkdir(parents=True,exist_ok=True)
        if output.exists():
            actual,_=sf.read(output,dtype='int16')
            if not np.array_equal(actual,y):
                raise ValueError('输出路径已有不同音频，拒绝覆盖')
        else:
            sf.write(output,y,16000,subtype='PCM_16')
        saved,_=sf.read(output,dtype='int16')
        if not np.array_equal(saved,y):
            raise ValueError('PCM 保存后采样点发生变化')
        label=dict(audio_id=p['audio_id'],file_name=output.name,file_path=str(output.resolve()),
                   speaker_id=p['speaker_id'],topic_id=p['topic_id'],environment='mixed',device_id='unknown',
                   source_files=sorted({s['source_sha256'] for s in sequence}),source_names=p['source_names'],
                   source_paths=sorted({current_sources[s['source_sha256']]['file_path'] for s in sequence}),
                   source_speakers=[],group_id=p['group_id'],grouping_policy='speaker_topic',
                   splice_method=p['splice_method'],splice_type=p['splice_method'],splice_direction=p['splice_direction'],
                   rule=p['rule'],segment_sequence=sequence,duration=len(saved)/16000,
                   is_spliced=bool(points),splice_count=len(points),splice_samples=points,
                   splice_times=[i/16000 for i in points],original_transcript=p['original_transcript'],
                   generated_transcript=p['generated_transcript'],review_status='待审核',
                   natural_event='none',synthetic=False,artificial_splice=True,split=p['split'],
                   pcm_sha256=digest,audio_sha256=file_sha(output))
        if not points:
            raise ValueError('组合没有实际接缝，不能作为剪接正样本')
        indexed[p['audio_id']]=label
        digests[digest]=p['audio_id']
        count[p['splice_method']]+=1
    # 保存原始负样本与全部候选；正式实验由 export_reviewed 明确过滤。
    originals=original_labels(records,split_plan)
    generated=[r for r in indexed.values() if r['is_spliced']]
    rows=originals+generated
    write_generated(paths,rows)
    return dict(created=count,duplicates=duplicates,records=rows)

def read_reviews(paths):
    path=paths.labels/'review_results.csv'
    return read_csv_safe(path)[0].to_dict('records') if path.exists() else []

def bulk_accept_samples(paths,note,expected_count=None):
    """记录用户抽听后的整体采纳决定，不宣称每条经过独立人工回听。"""
    from datetime import datetime,timezone
    candidates=[r for r in effective_labels(paths) if r['is_spliced']]
    if expected_count is not None and len(candidates)!=expected_count:
        raise ValueError(f'候选数量已变化：预期 {expected_count}，实际 {len(candidates)}')
    if any(r['review_status']=='需要重新生成' for r in candidates):
        raise ValueError('部分来源或切句边界已改变，请重新生成这些音频后再批量确认')
    if not note.strip():
        raise ValueError('请记录批量采纳的依据')
    for name in ('review_results.csv','generated_labels.json','generated_labels.csv'):
        source=paths.labels/name
        if source.exists():
            destination=paths.labels/'archive'/f'{source.stem}_{file_sha(source)[:16]}{source.suffix}'
            destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():
                destination.write_bytes(source.read_bytes())
    reviews={r['audio_id']:r for r in read_reviews(paths)}
    stamp=datetime.now(timezone.utc).isoformat()
    for r in candidates:
        reviews[r['audio_id']]=dict(audio_id=r['audio_id'],status='审核通过',note=note,
                                    semantics_confirmed=False,review_basis='user_bulk_acceptance_after_spot_check',
                                    review_scope='用户抽听后决定整体采纳；未宣称逐条独立复核',
                                    audio_sha256=file_sha(r['file_path']),composition_sha256=fingerprint(r['generated_transcript']),
                                    reviewed_at=stamp)
    pd.DataFrame(list(reviews.values())).to_csv(paths.labels/'review_results.csv',index=False,encoding='utf-8-sig')
    rows=read_generated(paths)
    for r in rows:
        if r['is_spliced']:
            r.update(review_status='审核通过',review_basis='user_bulk_acceptance_after_spot_check')
    write_generated(paths,rows)
    return dict(accepted=len(candidates),basis='user_bulk_acceptance_after_spot_check')

def review_sample(paths,audio_id,status,note='',semantics_confirmed=False):
    if status not in REVIEW_STATES:
        raise ValueError('未知审核状态')
    row=next((r for r in read_generated(paths) if r['audio_id']==audio_id and r['is_spliced']),None)
    if row is None:
        raise ValueError('找不到生成候选样本')
    if status=='审核通过' and not semantics_confirmed:
        raise ValueError('审核通过前需确认已核对组合文稿和音频；不得依检测结果挑选样本')
    from datetime import datetime,timezone
    review=dict(audio_id=audio_id,status=status,note=note,semantics_confirmed=bool(semantics_confirmed),
                audio_sha256=file_sha(row['file_path']),composition_sha256=fingerprint(row['generated_transcript']),
                reviewed_at=datetime.now(timezone.utc).isoformat())
    reviews={r['audio_id']:r for r in read_reviews(paths)}
    reviews[audio_id]=review
    pd.DataFrame(list(reviews.values())).to_csv(paths.labels/'review_results.csv',index=False,encoding='utf-8-sig')
    return review

def effective_labels(paths):
    reviews={r['audio_id']:r for r in read_reviews(paths)}
    alignments={r['file_name']:r for r in read_alignments(paths)}
    output=[]
    for r in read_generated(paths):
        review=reviews.get(r['audio_id'])
        status=r['review_status']
        if review and review.get('audio_sha256')==file_sha(r['file_path']) and review.get('composition_sha256')==fingerprint(r['generated_transcript']):
            status=review['status']
        if r['is_spliced']:
            for segment in r['segment_sequence']:
                a=alignments.get(segment['file_name'])
                if not a or a['alignment_status']!='success' or a['review_status'] in ('对齐错误','需要重新生成'):
                    status='需要重新生成'
                    break
                expected={'P':(0,a['target_start_sample']),'T':(a['target_start_sample'],a['target_end_sample']),
                          'S':(a['target_end_sample'],a['decoded_samples'])}[segment['part']]
                if expected!=(segment['start_sample'],segment['end_sample']) or a['decoded_sha256']!=segment['decoded_sha256']:
                    status='需要重新生成'
                    break
        output.append(dict(r,review_status=status))
    return output

def export_reviewed(paths,fold=None,manifest_path=None):
    from .dataset_builder import assert_no_leakage
    from config import LABELS
    plan=load_json(paths.labels/'split_plan.json')
    decoded=load_json(paths.cache/'decoded_manifest.json')
    if decoded['ground_truth_sha256']!=file_sha(paths.ground_truth):
        raise ValueError('原始文稿已改变，请重新扫描、解码、对齐并审核；旧审核不可复用')
    for r in decoded['records']:
        if file_sha(r['file_path'])!=r['source_sha256'] or file_sha(r['decoded_path'])!=r['decoded_sha256']:
            raise ValueError('原始或解码来源已改变，请重新建立当前实验资料')
    rows=[r for r in effective_labels(paths) if not r['is_spliced'] or r['review_status']=='审核通过']
    if not rows:
        raise ValueError('尚无标签，请先解码并生成候选标签')
    rows=apply_split(rows,plan,fold)
    assert_no_leakage(rows)
    manifest=dict(records=rows,synthetic_only=False,grouping_policy='speaker_topic',
                  split_mode='fixed' if fold is None else f'GroupKFold:{fold}',
                  review_gate=True,source_signature=plan['source_signature'],
                  note='仅音频声学特征进入检测；人工生成不等于 synthetic 模拟信号；两说话人受控实验不声称说话人泛化')
    output=Path(manifest_path or (LABELS if paths.output.resolve()==LABELS.parent.parent.resolve() else paths.labels/'dataset.json'))
    dump_json(output,manifest)
    return manifest
