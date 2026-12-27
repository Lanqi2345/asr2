"""展示用音频编辑：按真实采样点截取/删除/替换/插入/拼接，不改变增益。"""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import hashlib
import numpy as np
import soundfile as sf
from config import RESULTS
from .preprocessing import Audio,load_audio
from .utils import dump_json,fingerprint

OPERATIONS={'trim':'截取片段','delete':'删除片段','concat':'拼接两段音频','replace':'替换片段','insert':'插入片段'}

@dataclass
class EditedAudio:
    audio: Audio
    wav: bytes
    metadata: dict

def _span(audio,start,end):
    if not np.isfinite([start,end]).all() or not 0<=start<end<=audio.duration+1e-9:
        raise ValueError('时间范围需满足 0 ≤ 开始 < 结束 ≤ 音频时长')
    a,b=round(start*audio.sr),min(len(audio.samples),round(end*audio.sr))
    if a>=b:
        raise ValueError('所选片段不足一个采样点')
    return a,b

def edit_audio(base,operation,start=0.,end=None,donor=None,donor_start=0.,donor_end=None,
               position=None,base_truth=None,donor_truth=None):
    if operation not in OPERATIONS:
        raise ValueError('未知剪辑操作')
    sr=base.sr
    end=base.duration if end is None else end
    a,b=_span(base,start,end)
    sources={'base':(base,base_truth)}
    spans=[]
    if operation in ('concat','replace','insert'):
        if donor is None or donor.sr!=sr:
            raise ValueError('需要与主音频采样率一致的第二段音频')
        c,d=_span(donor,donor_start,donor.duration if donor_end is None else donor_end)
        sources['donor']=(donor,donor_truth)
    n=len(base.samples)
    if operation=='trim':
        spans=[('base',a,b)]
    elif operation=='delete':
        spans=[('base',0,a),('base',b,n)]
    elif operation=='concat':
        spans=[('base',a,b),('donor',c,d)]
    elif operation=='replace':
        spans=[('base',0,a),('donor',c,d),('base',b,n)]
    else:
        at=base.duration/2 if position is None else position
        if not np.isfinite(at) or not 0<=at<=base.duration:
            raise ValueError('插入位置不在音频范围内')
        point=round(at*sr)
        spans=[('base',0,point),('donor',c,d),('base',point,n)]
    spans=[(key,left,right) for key,left,right in spans if right>left]
    if not spans:
        raise ValueError('操作后音频为空，请保留至少一个片段')
    identities={key:hashlib.sha256(audio.samples.astype('<f4').tobytes()).hexdigest() for key,(audio,_) in sources.items()}
    chunks,segments,joins,truth=[],[],[],set()
    known=True
    offset=0
    previous=None
    for key,left,right in spans:
        audio,source_truth=sources[key]
        chunk=audio.samples[left:right]
        if not np.isfinite(chunk).all():
            raise ValueError('音频含非有限值')
        segment=dict(source=key,source_id=identities[key],start_sample=left,end_sample=right,
                     output_start_sample=offset,output_end_sample=offset+len(chunk))
        continuous=previous is not None and previous['source_id']==segment['source_id'] and previous['end_sample']==left
        if previous is not None and not continuous:
            joins.append(offset)
        if source_truth is None:
            known=False
        else:
            for time in source_truth:
                sample=round(float(time)*sr)
                if left<=sample<right:
                    truth.add(offset+sample-left)
        chunks.append(chunk)
        segments.append(segment)
        offset+=len(chunk)
        previous=segment
    y=np.concatenate(chunks)
    if np.abs(y).max(initial=0)>1:
        raise ValueError('音频幅度超过 PCM16 可保存范围；请提供未削波的音频，程序不会自动归一化')
    buff=BytesIO()
    sf.write(buff,y,sr,format='WAV',subtype='PCM_16')
    data=buff.getvalue()
    output=load_audio(BytesIO(data),target_sr=sr)
    truth.update(joins)
    points=sorted(s for s in truth if 0<s<len(y)) if known else None
    metadata=dict(operation=operation,operation_name=OPERATIONS[operation],edited=True,
                  sample_rate=sr,sample_count=len(y),duration=len(y)/sr,segments=segments,
                  new_splice_samples=joins,new_splice_times=[s/sr for s in joins],
                  splice_samples=points,splice_times=None if points is None else [s/sr for s in points],
                  truth_complete=known,format='PCM_16',
                  note='新接缝由采样点计算；未知来源已有剪接不被当作完整真实标签')
    metadata['audio_id']='edit_'+fingerprint(dict(wav_sha256=hashlib.sha256(data).hexdigest(),metadata=metadata))[:24]
    return EditedAudio(output,data,metadata)

def save_edit(result,directory=None):
    directory=Path(directory or RESULTS/'edited_audio')
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'{result.metadata["audio_id"]}.wav'
    if path.exists() and path.read_bytes()!=result.wav:
        raise ValueError('输出文件已存在且内容不同，拒绝覆盖')
    if not path.exists():
        path.write_bytes(result.wav)
    dump_json(path.with_suffix('.json'),result.metadata)
    return path
