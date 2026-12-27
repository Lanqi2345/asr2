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
from src.train import candidate_labels
from src.evaluate import match_points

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

