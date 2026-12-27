from io import BytesIO
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from config import DetectionConfig
from src.preprocessing import Audio,load_audio,wav_bytes
from src.feature_extraction import extract_features
from src.multiscale import difference_features
from src.detectors import detect,ModelUnavailable
from src.detectors.core import suppress_peaks
from src.dataset_builder import create_demo,scan_sources,build_dataset,assign_splits,assert_no_leakage,splice_samples,TYPES
from src.train import train_model,candidate_labels
from src.evaluate import match_points,evaluate_dataset,export_evaluation

@pytest.mark.parametrize('extension',['wav','flac'])
def test_read_preserves_level_and_resample(tmp_path,extension):
    y=np.ones((48000,2),dtype=np.float32)*.123
    p=tmp_path/f'stereo.{extension}'
    sf.write(p,y,48000,subtype='FLOAT' if extension=='wav' else 'PCM_24')
    a=load_audio(p)
    assert a.sr==16000 and a.original_sr==48000
    assert abs(a.duration-1)<1/16000
    assert np.allclose(a.samples[20:-20],.123,atol=1e-4)
    buff=BytesIO(wav_bytes(a))
    assert np.array_equal(load_audio(buff).samples,load_audio(buff).samples)
    with pytest.raises(ValueError):
        load_audio(BytesIO(b'not audio'))
    empty=tmp_path/'empty.wav'
    sf.write(empty,[],16000)
    with pytest.raises(ValueError):
        load_audio(empty)

@pytest.mark.parametrize('n',[1,10,399,400,16000,48000])
def test_finite_silence_and_short(n):
    a=Audio(np.zeros(n,dtype=np.float32))
    f=extract_features(a)
    assert f.values.shape[1]==41
    assert np.isfinite(f.values).all()
    assert np.all(f.times<=a.duration)
    for method in 'ABC':
        r=detect(a,method,features=f)
        assert r.points==[]
        assert np.isfinite(r.scores).all()

def test_frame_and_candidate_alignment():
    a=Audio(np.random.default_rng(4).normal(0,.1,32000).astype('float32'))
    f=extract_features(a)
    assert f.times[0]==.0125
    assert np.isclose(f.times[1]-f.times[0],.01)
    times,x,names=difference_features(f,a.duration)
    assert all(np.isclose(times/.05,np.round(times/.05)))
    assert x.shape==(len(times),3*(2*41+2))
    assert len(names)==x.shape[1]

def test_missing_model(tmp_path):
    for a in 'DE':
        with pytest.raises(ModelUnavailable,match='尚未训练'):
            detect(Audio(np.zeros(16000)),a,model_path=tmp_path/f'{a}.joblib')

def test_nms_and_labels():
    assert suppress_peaks(np.array([.1,.2,.3,1.]),np.array([2.,4.,3.,5.]),1.,.3)==[1,3]
    y=candidate_labels(np.array([.5,.8,.9,1.,1.1,1.2,1.5]),[1.])
    assert y.tolist()==[0,-1,1,1,1,-1,0]

def test_matching_maximum_cardinality_and_duplicates():
    m=match_points([1.,1.3],[1.19,1.45],.2)
    assert m['tp']==2
    m=match_points([1.],[.99,1.01,3.],.2)
    assert (m['tp'],m['fp'],m['fn'])==(1,2,0)
    assert match_points([],[],.2)['tp']==0
    assert match_points([1.],[1.2],.2)['tp']==1

@pytest.mark.parametrize('kind',TYPES)
def test_splice_labels_sample_exact(kind):
    a=np.arange(64000,dtype=float)
    b=-np.arange(64000,dtype=float)-10
    y,points,intervals=splice_samples(a,b,kind,np.random.default_rng(42))
    assert all(0<t<len(y)/16000 for t in points)
    if kind!='crossfade':
        # 在顺序递增序列上，所有且仅有不连续样本处应为真实拼接标签。
        jumps=np.where(np.abs(np.diff(y))!=1)[0]+1
        assert set(jumps)==set(round(t*16000) for t in points)
    else:
        assert np.isclose(points[0],sum(intervals[0])/2,rtol=0,atol=1e-12)

@pytest.fixture(scope='module')
def corpus(tmp_path_factory):
    root=tmp_path_factory.mktemp('corpus')
    sources=create_demo(root/'raw',speakers=9)
    records,errors=scan_sources(sources)
    assert not errors
    manifest=build_dataset(records,count=36,labels_path=root/'labels.json',output_dir=root/'processed')
    return root,manifest,records

def test_splits_reproducible_and_no_leakage(corpus):
    root,m,records=corpus
    assert_no_leakage(m['records'])
    assert assign_splits(records)==assign_splits(records)
    assert set(r['split'] for r in m['records'])=={'train','val','test'}
    assert set(r['splice_type'] for r in m['records'])>=set(TYPES)
    copied=dict(records[0],file_path='renamed.wav',speaker_id='other')
    split=assign_splits(records+[copied])
    assert split[0]['split']==split[-1]['split']
    for row in m['records']:
        info=sf.info(row['file_path'])
        assert info.subtype=='FLOAT' and info.samplerate==16000
        assert abs(info.duration-row['duration'])<1e-9
    bad=[dict(m['records'][0]),dict(m['records'][0],split='test' if m['records'][0]['split']!='test' else 'train')]
    with pytest.raises(ValueError,match='泄漏'):
        assert_no_leakage(bad)

def test_generation_reproducibility(corpus):
    root,m,records=corpus
    again=build_dataset(records,count=36,labels_path=root/'again.json',output_dir=root/'again')
    for a,b in zip(m['records'],again['records']):
        assert a['splice_times']==b['splice_times']
        assert a['source_files']==b['source_files']
        assert a['split']==b['split']
        assert np.array_equal(load_audio(a['file_path']).samples,load_audio(b['file_path']).samples)

def test_training_reload_five_methods_evaluation(corpus):
    import joblib
    root,m,_=corpus
    bundles={}
    for a in 'DE':
        bundles[a]=train_model(m,a,n_estimators=20,output_path=root/'models'/f'{a}.joblib')
        loaded=joblib.load(root/'models'/f'{a}.joblib')
        assert loaded['class_counts']['splice']>0
    assert bundles['E']['train_audio_count']>bundles['D']['train_audio_count']
    assert np.allclose(bundles['D']['scaler'].mean_,bundles['E']['scaler'].mean_)
    audio=load_audio(m['records'][0]['file_path'])
    for a in 'ABCDE':
        r=detect(audio,a,model_path=root/'models'/f'{a}.joblib')
        assert len(r.times)==len(r.scores)>0
    with pytest.raises(ModelUnavailable,match='配置不一致'):
        detect(audio,'D',DetectionConfig(step=.1),model_path=root/'models'/'D.joblib')
    report=evaluate_dataset(m,list('ABCDE'),model_dir=root/'models')
    assert len(report['summary'])==5
    for r in report['summary']:
        assert 0<=r['f1']<=1
        assert r['audio_tn']+r['audio_fp']+r['audio_fn']+r['audio_tp']==r['audio_count']
    export_evaluation(report,root/'results')
    assert (root/'results'/'evaluation.json').exists()
