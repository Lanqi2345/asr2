"""已知文稿的本地强制对齐；不进行识别纠错，不合成或推测时间戳。"""
from pathlib import Path
import os
import math
import re
import unicodedata
import numpy as np
import pandas as pd
import soundfile as sf
from config import MODELS,ROOT
from .utils import dump_json,load_json,fingerprint
from .real_data import file_sha,read_csv_safe

NORMALIZATION_VERSION='nfkc-cn-mapped-v2-direct-text'
ALIGNMENT_MODEL=MODELS/'alignment'/'fa-zh'

def normalize_transcript(prefix,target,suffix):
    """逐段偏移定位重复句；每个规范化 token 保存原始字符跨度。"""
    original=prefix+target+suffix
    tokens,mapping=[],[]
    target_begin=target_end=None
    offset=0
    for part,text in (('P',prefix),('T',target),('S',suffix)):
        if part=='T':
            target_begin=len(tokens)
        i=0
        while i<len(text):
            ch=unicodedata.normalize('NFKC',text[i])
            number=re.match(r'\d+(?:\.\d+)?%?',unicodedata.normalize('NFKC',text[i:])) if ch.isdigit() and ch.isascii() else None
            if number:
                value=number.group()
                try:
                    import cn2an
                except ImportError as exc:
                    raise ValueError('数字规范化需要 cn2an，请安装 requirements-alignment.txt') from exc
                expanded=cn2an.an2cn(value.rstrip('%'),'low')
                if value.endswith('%'):
                    expanded='百分之'+expanded
                consumed=len(value)
            else:
                expanded=ch
                consumed=1
            for letter in expanded:
                if letter.isspace() or unicodedata.category(letter)[0] in ('P','Z','C','S'):
                    continue
                tokens.append(letter.lower())
                mapping.append(dict(original_start=offset+i,original_end=offset+i+consumed,part=part))
            i+=consumed
        if part=='T':
            target_end=len(tokens)
        offset+=len(text)
    if target_begin==target_end:
        raise ValueError('目标语句规范化后为空')
    return dict(original_text=original,tokens=tokens,normalized_text=''.join(tokens),
                model_text=' '.join(tokens),character_mapping=mapping,
                target_token_start=target_begin,target_token_end=target_end,
                normalization_version=NORMALIZATION_VERSION)

def validate_timestamps(result,normalized,duration):
    timestamps=result.get('timestamp')
    if not isinstance(timestamps,list) or len(timestamps)!=len(normalized['tokens']):
        raise ValueError(f'模型时间戳数 {len(timestamps) if isinstance(timestamps,list) else "无"} 与规范化 token 数 {len(normalized["tokens"])} 不一致，拒绝估算边界')
    returned=''.join(str(result.get('text','')).split()).lower()
    if returned and returned!=normalized['normalized_text']:
        raise ValueError('对齐模型返回文字与已知文稿 token 顺序不一致，拒绝模糊匹配')
    times=np.asarray(timestamps,dtype=float)
    if times.shape!=(len(timestamps),2) or not np.isfinite(times).all():
        raise ValueError('模型输出的时间戳无效')
    if (times[:,0]<0).any() or (times[:,1]<times[:,0]).any() or (np.diff(times[:,0])<0).any() or (np.diff(times[:,1])<0).any():
        raise ValueError('模型时间戳存在负数或逆序')
    # 特征模型可能在最后一帧多出 <30 ms；只允许帧级微小越界，最终按采样长度截断。
    if times.max()>duration*1000+30:
        raise ValueError('模型时间戳超过音频真实时长')
    return times

class FunASRAligner:
    method='FunASR/fa-zh/MonotonicAligner/cpu'

    def __init__(self,model_dir=None):
        os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.cache'/'numba'))
        os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache'/'matplotlib'))
        os.environ.setdefault('HF_HOME',str(ROOT/'data'/'cache'/'huggingface'))
        self.model_dir=Path(model_dir or ALIGNMENT_MODEL)
        for name in ('model.pt','config.yaml','tokens.json','am.mvn'):
            if not (self.model_dir/name).is_file():
                raise ValueError(f'对齐模型缺少 {name}。请先运行 python scripts/download_alignment_model.py')
        try:
            import torch
            from funasr import AutoModel
        except ImportError as exc:
            raise ValueError('中文对齐依赖尚未安装，请在 audio-splicing Conda 环境安装匹配的 CPU torch/torchaudio 与 requirements-alignment.txt') from exc
        torch.set_num_threads(4)
        self.signature=fingerprint({name:file_sha(self.model_dir/name) for name in ('model.pt','config.yaml','tokens.json','am.mvn')})
        self.model=AutoModel(model=str(self.model_dir.resolve()),device='cpu',disable_update=True,
                             trust_remote_code=False,disable_pbar=True)

    def infer(self,wav_path,text_path):
        # AutoModel 将 .txt 路径当作 key/text 清单，可能剥掉首 token。
        # 直接传入已知全文，避免该歧义，也避免 Windows 默认文本编码。
        text=Path(text_path).read_text(encoding='utf-8')
        output=self.model.generate(input=(str(wav_path),text),data_type=('sound','text'),batch_size=1)
        if not output or not isinstance(output[0],dict):
            raise ValueError('强制对齐模型没有返回有效结果')
        return output[0]

def read_alignments(paths):
    path=paths.labels/'alignment_results.csv'
    if not path.exists():
        return []
    frame,_=read_csv_safe(path)
    rows=frame.to_dict('records')
    for r in rows:
        for key in ('target_start_sample','target_end_sample','decoded_samples'):
            r[key]=int(r[key]) if r.get(key) else None
        for key in ('duration','target_start','target_end'):
            r[key]=float(r[key]) if r.get(key) else None
    return rows

def write_alignments(paths,rows):
    paths.prepare()
    frame=pd.DataFrame(sorted(rows,key=lambda r:r['file_name']))
    tmp=paths.labels/'alignment_results.tmp.csv'
    frame.to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(paths.labels/'alignment_results.csv')

def align_record(record,paths,aligner,force=False):
    if record['sample_type']!='normal':
        raise ValueError('自然突变负样本不参与强制对齐')
    norm=normalize_transcript(record['prefix'],record['target'],record['suffix'])
    decoded_path=Path(record['decoded_path'])
    info=sf.info(decoded_path)
    key=fingerprint(dict(decoded_sha256=file_sha(decoded_path),normalized=norm,model_signature=aligner.signature))
    cache_file=paths.cache/'alignment'/f'{record["file_name"]}.{key}.json'
    if cache_file.exists() and not force:
        cached=load_json(cache_file)
        cached['alignment_cached']=True
        return cached
    text_path=paths.cache/'alignment'/'transcripts'/f'{key}.txt'
    text_path.parent.mkdir(parents=True,exist_ok=True)
    text_path.write_text(norm['model_text'],encoding='utf-8')
    result=aligner.infer(decoded_path,text_path)
    dump_json(paths.cache/'alignment'/'raw'/f'{record["file_name"]}.{key}.json',dict(normalization=norm,model_output=result))
    times=validate_timestamps(result,norm,info.duration)
    start=int(round(times[norm['target_token_start'],0]*16))
    end=int(round(times[norm['target_token_end']-1,1]*16))
    start,end=max(0,start),min(info.frames,end)
    if not 0<=start<end<=info.frames:
        raise ValueError('目标语句边界不合法')
    row=dict(file_name=record['file_name'],speaker_id=record['speaker_id'],topic_id=record['topic_id'],
             environment=record['environment'],duration=info.duration,decoded_samples=info.frames,
             prefix_text=record['prefix'],target_text=record['target'],suffix_text=record['suffix'],
             target_start=start/16000,target_end=end/16000,target_start_sample=start,target_end_sample=end,
             alignment_status='success',alignment_method=aligner.method,review_status='待审核',
             decoded_path=str(decoded_path),decoded_sha256=file_sha(decoded_path),
             transcript_sha256=fingerprint([record['prefix'],record['target'],record['suffix']]),
             alignment_key=key,model_signature=aligner.signature,error='',alignment_cached=False)
    dump_json(cache_file,dict(row,normalization=norm,model_output=result))
    # CSV 只存区间；详细 token/映射/模型原始输出保留在内容寻址缓存中。
    return row

def batch_align(records,paths,names=None,force=False,progress=None,aligner=None):
    selected=[r for r in records if r['sample_type']=='normal' and (names is None or r['file_name'] in names)]
    existing={r['file_name']:r for r in read_alignments(paths)}
    if not selected:
        raise ValueError('没有可对齐的正常录音，请先解码')
    backend=aligner or FunASRAligner()
    output=[]
    for i,r in enumerate(selected):
        try:
            row=align_record(r,paths,backend,force)
            row={k:v for k,v in row.items() if k not in ('normalization','model_output')}
            old=existing.get(r['file_name'])
            if not force and old and old.get('alignment_key')==row['alignment_key'] and old.get('alignment_status')=='success':
                # 人工微调优先于未变来源/文稿的自动缓存。
                row=old
        except Exception as exc:
            row=dict(file_name=r['file_name'],speaker_id=r['speaker_id'],topic_id=r['topic_id'],
                     environment=r['environment'],duration=r['decoded_duration'],decoded_samples=r['decoded_samples'],
                     prefix_text=r['prefix'],target_text=r['target'],suffix_text=r['suffix'],
                     target_start='',target_end='',target_start_sample='',target_end_sample='',
                     alignment_status='failed',alignment_method=backend.method,review_status='待审核',
                     decoded_path=r['decoded_path'],decoded_sha256=r['decoded_sha256'],
                     transcript_sha256=fingerprint([r['prefix'],r['target'],r['suffix']]),error=f'{type(exc).__name__}: {exc}')
        existing[r['file_name']]=row
        output.append(row)
        write_alignments(paths,list(existing.values()))
        if progress:
            progress((i+1)/len(selected))
    return output

def partition_pcm(samples,start,end):
    start,end=int(start),int(end)
    if not 0<=start<end<=len(samples):
        raise ValueError('边界必须满足 0 ≤ start < end ≤ 音频采样点数')
    return samples[:start],samples[start:end],samples[end:]

def review_alignment(paths,file_name,start_sample,end_sample,status='审核通过',note=''):
    rows=read_alignments(paths)
    row=next((r for r in rows if r['file_name']==file_name),None)
    if row is None or row['alignment_status']!='success':
        raise ValueError('只能微调已真实运行成功的对齐结果')
    data,sr=sf.read(row['decoded_path'],dtype='int16')
    p,t,s=partition_pcm(data,start_sample,end_sample)
    assert np.array_equal(np.concatenate([p,t,s]),data)
    row.update(target_start_sample=int(start_sample),target_end_sample=int(end_sample),
               target_start=int(start_sample)/sr,target_end=int(end_sample)/sr,review_status=status,
               alignment_adjustment='manual',review_note=note)
    write_alignments(paths,rows)
    return row
