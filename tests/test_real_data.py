"""真实数据验收；无模型生成的真结果时明确跳过，绝不替换为模拟时间戳。"""
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from src.real_data import real_paths,audit_dataset,verify_originals,read_csv_safe,RealPaths,file_sha
from src.audio_decode import decode_record,valid_pcm
from src.forced_alignment import normalize_transcript,read_alignments,partition_pcm,validate_timestamps
from src.semantic_splicing import (preview_plans,compose_pcm,read_generated,generate_candidates,
                                   review_sample,export_reviewed,effective_labels)
from src.grouped_dataset import create_split_plan,apply_split
from src.data_checks import assert_no_leakage
from src.utils import load_json

@pytest.fixture(scope='module')
def real_corpus():
    paths=real_paths()
    if not paths.ground_truth.exists():
        pytest.skip('未提供真实数据，不使用模拟资料替代真实验收')
    report=audit_dataset(paths,save=False)
    decoded_path=paths.cache/'decoded_manifest.json'
    if not decoded_path.exists():
        pytest.skip('请先运行真实解码')
    decoded=load_json(decoded_path)['records']
    return paths,report,decoded

def test_real_inventory_and_unchanged_sources(real_corpus):
    paths,report,records=real_corpus
    assert report['ready']
    assert (report['actual_audio_count'],report['normal_count'],report['natural_count'],report['matched_count'])==(40,20,20,40)
    assert len(records)==40
    assert verify_originals(report)
    initial=load_json(paths.cache/'decoded_manifest.json')
    assert report['ground_truth_sha256']==initial['ground_truth_sha256']

def test_all_real_m4a_pcm_and_cache(real_corpus):
    paths,_,records=real_corpus
    for r in records:
        assert valid_pcm(r['decoded_path'])
        info=sf.info(r['decoded_path'])
        assert info.frames==r['decoded_samples']
        cached=decode_record(r,paths)
        assert cached['decode_cached'] is True
        assert cached['decoded_sha256']==r['decoded_sha256']

def test_csv_common_encodings_and_no_null_text(tmp_path):
    for encoding in ('utf-8','utf-8-sig','gb18030'):
        p=tmp_path/f'{encoding}.csv'
        p.write_bytes('file_name,prefix,target,suffix\n样本.m4a,,同一句话。,\n'.encode(encoding))
        frame,_=read_csv_safe(p)
        assert frame.iloc[0]['prefix']==''
        assert frame.iloc[0]['target']=='同一句话。'

def test_repeated_text_uses_position_mapping():
    n=normalize_transcript('同一句话。前面。','同一句话。','后面同一句话。')
    begin,end=n['target_token_start'],n['target_token_end']
    assert ''.join(n['tokens'][begin:end])=='同一句话'
    assert n['character_mapping'][begin]['original_start']==len('同一句话。前面。')
    assert {m['part'] for m in n['character_mapping'][begin:end]}=={'T'}

def test_numeric_normalization_maps_original_span():
    pytest.importorskip('cn2an')
    n=normalize_transcript('前','12.5%。','后')
    assert ''.join(n['tokens'][n['target_token_start']:n['target_token_end']])=='百分之十二点五'
    assert all(x['original_start']==1 and x['original_end']==6 for x in n['character_mapping'][1:-1])

def test_missing_timestamps_are_never_estimated():
    normalized=normalize_transcript('前','目标','后')
    with pytest.raises(ValueError,match='拒绝估算'):
        validate_timestamps({'text':'前目标后','timestamp':[]},normalized,10)

def _actual_alignments(paths):
    alignments=read_alignments(paths)
    if not alignments:
        pytest.skip('尚无真实模型对齐结果，不使用占位时间戳')
    return alignments

def test_real_alignment_and_exact_pts_reconstruction(real_corpus):
    paths,_,records=real_corpus
    alignments=_actual_alignments(paths)
    assert len(alignments)==20
    assert all(r['alignment_status']=='success' for r in alignments), [(r['file_name'],r.get('error')) for r in alignments if r['alignment_status']!='success']
    for r in alignments:
        data,sr=sf.read(r['decoded_path'],dtype='int16')
        p,t,s=partition_pcm(data,r['target_start_sample'],r['target_end_sample'])
        assert np.array_equal(np.concatenate([p,t,s]),data)
        assert len(t)>0
        assert r['target_start']==r['target_start_sample']/16000
        assert r['target_end']==r['target_end_sample']/16000
        cache=list((paths.cache/'alignment').glob(f'{r["file_name"]}.{r["alignment_key"]}.json'))
        assert len(cache)==1
        raw=load_json(cache[0])
        assert raw['model_output']['timestamp']

def test_real_methods_and_exact_join_labels(real_corpus):
    paths,_,records=real_corpus
    _actual_alignments(paths)
    plans,issues=preview_plans(records,paths)
    assert not issues,issues
    counts={m:sum(p['splice_method']==m for p in plans) for m in ('M1','M2','M3','M4','M5')}
    assert counts=={'M1':16,'M2':40,'M3':4,'M4':20,'M5':20}
    for plan in plans:
        y,points,sequence=compose_pcm(plan['segments'])
        expected=2 if plan['splice_method'] in ('M1','M2') else 1
        assert len(points)==expected
        assert all(0<sample<len(y) for sample in points)
        assert len(y)==sum(s['end_sample']-s['start_sample'] for s in plan['segments'])
        assert sequence[-1]['output_end_sample']==len(y)
        assert {s['file_name'].split('-')[0] for s in sequence}=={plan['speaker_id']}
        assert {s['file_name'].split('-')[1] for s in sequence}=={plan['topic_id']}
        expected_points=[]
        for a,b in zip(sequence,sequence[1:]):
            if a['file_name']!=b['file_name'] or a['end_sample']!=b['start_sample']:
                expected_points.append(a['output_end_sample'])
        assert points==expected_points

def test_fixed_and_all_folds_no_source_leakage(real_corpus):
    paths,_,records=real_corpus
    plan=create_split_plan(records,paths)
    assert len(plan['folds'])==5
    from src.semantic_splicing import original_labels
    rows=read_generated(paths) or original_labels(records,plan)
    for fold in [None,*range(5)]:
        split_rows=apply_split(rows,plan,fold)
        assert_no_leakage(split_rows)
        groups={}
        for r in split_rows:
            if r['grouping_policy']=='speaker_topic':
                groups.setdefault(r['group_id'],set()).add(r['split'])
        assert all(len(s)==1 for s in groups.values())
        events={}
        for r in split_rows:
            if r['natural_event']!='none':
                events.setdefault(r['natural_event'],set()).add(r['split'])
        assert all(roles=={'train','val','test'} for roles in events.values())

def test_real_natural_events_are_only_negatives(real_corpus):
    paths,_,records=real_corpus
    natural={r['source_sha256'] for r in records if r['sample_type']=='natural_events'}
    for row in read_generated(paths):
        if row['is_spliced']:
            assert not natural.intersection(row['source_files'])
        elif row['natural_event']!='none':
            assert row['splice_count']==0 and row['splice_times']==[] and row['splice_samples']==[]

def test_unreviewed_never_enters_formal_experiment(real_corpus,tmp_path):
    paths,_,_=real_corpus
    if not read_generated(paths):
        pytest.skip('尚未生成实际候选')
    manifest=export_reviewed(paths,manifest_path=tmp_path/'formal.json')
    assert all(not r['is_spliced'] or r['review_status']=='审核通过' for r in manifest['records'])
    candidate=next((r for r in effective_labels(paths) if r['is_spliced']),None)
    if candidate:
        with pytest.raises(ValueError,match='需确认'):
            review_sample(paths,candidate['audio_id'],'审核通过',semantics_confirmed=False)

def test_direct_m4a_read_is_real_and_cached(real_corpus):
    from src.preprocessing import load_audio
    paths,_,records=real_corpus
    row=next(r for r in records if r['file_name']=='1-1-A.m4a')
    source_hash=file_sha(row['file_path'])
    a=load_audio(row['file_path'])
    b=load_audio(row['file_path'])
    decoded,_=sf.read(row['decoded_path'],dtype='float32')
    assert a.original_sr==48000 and a.sr==16000
    assert np.array_equal(a.samples,b.samples)
    assert np.array_equal(a.samples,decoded)
    assert file_sha(row['file_path'])==source_hash

def test_existing_real_models_inference_without_training(real_corpus):
    import joblib
    from config import MODELS
    from src.preprocessing import load_audio
    from src.detectors import detect
    paths,_,records=real_corpus
    if not all((MODELS/f'{a}.joblib').exists() for a in 'DE'):
        pytest.skip('没有现成模型；测试不会自动训练')
    bundles={a:joblib.load(MODELS/f'{a}.joblib') for a in 'DE'}
    assert bundles['D']['params']==bundles['E']['params']
    assert np.allclose(bundles['D']['scaler'].mean_,bundles['E']['scaler'].mean_)
    audio=load_audio(records[0]['decoded_path'])
    for a in 'DE':
        result=detect(audio,a)
        assert len(result.times)==len(result.scores)>0
