from io import BytesIO
import numpy as np
import pytest
import soundfile as sf
from src.preprocessing import Audio
from src.audio_editor import edit_audio,save_edit

@pytest.fixture
def source_audio():
    return Audio(np.arange(32000,dtype=np.float32)/100000),Audio(-np.arange(16000,dtype=np.float32)/100000)

@pytest.mark.parametrize('operation,length,new_points',[
    ('trim',8000,[]),('delete',24000,[8000]),('concat',20800,[8000]),
    ('replace',36800,[8000,20800]),('insert',44800,[16000,28800])])
def test_edit_operations_sample_counts_and_joins(source_audio,operation,length,new_points):
    base,donor=source_audio
    result=edit_audio(base,operation,.5,1.,donor,.1,.9,position=1.,base_truth=[],donor_truth=[])
    assert len(result.audio.samples)==length
    assert result.metadata['new_splice_samples']==new_points
    assert result.metadata['splice_times']==[p/16000 for p in new_points]
    info=sf.info(BytesIO(result.wav))
    assert info.subtype=='PCM_16' and info.samplerate==16000

def test_edit_keeps_existing_ground_truth_and_unknown_status(source_audio):
    base,donor=source_audio
    result=edit_audio(base,'replace',.5,1.,donor,.1,.9,base_truth=[.5,1.5],donor_truth=[.25])
    assert np.allclose(result.metadata['splice_times'],[.5,.65,1.3,1.8])
    unknown=edit_audio(base,'concat',0.,base.duration,donor,base_truth=None,donor_truth=[])
    assert unknown.metadata['splice_times'] is None
    assert unknown.metadata['truth_complete'] is False
    assert unknown.metadata['new_splice_times']==[2.]

def test_clip_preserves_samples_and_original(source_audio,tmp_path):
    base,_=source_audio
    before=base.samples.copy()
    result=edit_audio(base,'trim',.25,1.,base_truth=[.5])
    assert np.allclose(result.audio.samples,base.samples[4000:16000],atol=1/32768)
    assert result.metadata['splice_times']==[.25]
    path=save_edit(result,tmp_path)
    assert path.exists() and path.with_suffix('.json').exists()
    assert save_edit(result,tmp_path)==path
    assert np.array_equal(before,base.samples)

def test_invalid_edit_ranges(source_audio):
    base,_=source_audio
    with pytest.raises(ValueError):
        edit_audio(base,'delete',0.,base.duration)
    with pytest.raises(ValueError):
        edit_audio(base,'trim',1.,.5)
    with pytest.raises(ValueError):
        edit_audio(base,'replace',.5,1.)
