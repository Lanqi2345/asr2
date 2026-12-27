"""统一解码；源文件只读，缓存与输出绝不位于源文件位置。"""
from pathlib import Path
from functools import lru_cache
import os
import json
import shutil
import subprocess
import uuid
import numpy as np
import soundfile as sf
from .utils import dump_json,load_json

PIPELINE='ffmpeg-pcm16-mono-16k-v1'

@lru_cache(maxsize=2)
def locate_ffmpeg(tool='ffmpeg'):
    configured=os.environ.get('FFMPEG_BINARY')
    candidates=[configured if tool=='ffmpeg' else str(Path(configured).with_name('ffprobe.exe')) if configured else None,
                shutil.which(tool),str(Path('D:/ffmpeg/bin')/(tool+'.exe'))]
    for value in candidates:
        if value and Path(value).is_file():
            return str(Path(value).resolve())
    raise ValueError(f'找不到 {tool}，请将 FFmpeg bin 加入 PATH，或设置 FFMPEG_BINARY 为 ffmpeg.exe 完整路径')

def run_media(args):
    result=subprocess.run(args,capture_output=True,timeout=180,encoding='utf-8',errors='replace')
    if result.returncode:
        raise ValueError(result.stderr[-2000:] or 'FFmpeg/FFprobe 处理失败')
    return result.stdout

def probe_audio(path):
    try:
        out=run_media([locate_ffmpeg('ffprobe'),'-v','error','-select_streams','a:0',
                       '-show_entries','format=duration:stream=sample_rate,channels','-of','json',str(Path(path).resolve())])
        info=json.loads(out)
        stream=info['streams'][0]
        duration=float(info['format']['duration'])
        if not np.isfinite(duration) or duration<=0:
            raise ValueError('音频时长无效')
        return dict(duration=duration,original_sr=int(stream['sample_rate']),original_channels=int(stream['channels']))
    except (KeyError,IndexError,json.JSONDecodeError,subprocess.TimeoutExpired) as exc:
        raise ValueError(f'音频探测失败：{exc}') from exc

def valid_pcm(path):
    try:
        info=sf.info(path)
        if info.samplerate!=16000 or info.channels!=1 or info.subtype!='PCM_16' or info.frames<=0:
            return False
        data,_=sf.read(path,dtype='float32')
        return bool(np.isfinite(data).all())
    except (OSError,RuntimeError):
        return False

def decode_record(record,paths,force=False):
    from .real_data import file_sha
    paths.prepare()
    source=Path(record['file_path']).resolve()
    sha=file_sha(source)
    category='normal' if record['sample_type']=='normal' else 'natural_events'
    destination=paths.output/'processed'/'decoded'/category/(source.stem+'.wav')
    destination.parent.mkdir(parents=True,exist_ok=True)
    if source==destination.resolve():
        raise ValueError('禁止覆盖原始录音')
    cache_path=paths.cache/'decode'/f'{source.name}.json'
    if not force and destination.exists() and cache_path.exists():
        cached=load_json(cache_path)
        if cached.get('source_sha256')==sha and cached.get('pipeline')==PIPELINE and valid_pcm(destination) and file_sha(destination)==cached.get('decoded_sha256'):
            return dict(record,**{k:cached[k] for k in ('decoded_path','decoded_sha256','decoded_samples','decoded_duration')},decode_cached=True)
    temporary=destination.with_name(destination.stem+'.'+uuid.uuid4().hex+'.tmp.wav')
    try:
        run_media([locate_ffmpeg(),'-nostdin','-hide_banner','-loglevel','error','-y','-i',str(source),
                   '-map','0:a:0','-vn','-map_metadata','-1','-ar','16000','-ac','1','-c:a','pcm_s16le',str(temporary)])
        if not valid_pcm(temporary):
            raise ValueError('解码后的音频不是有效 16 kHz 单声道 PCM16')
        info=sf.info(temporary)
        expected=record.get('duration') or probe_audio(source)['duration']
        if abs(info.duration-float(expected))>max(.25,float(expected)*.01):
            raise ValueError(f'解码时长异常：原始 {expected}s / 解码 {info.duration}s')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    cached=dict(source_sha256=sha,pipeline=PIPELINE,decoded_path=str(destination.resolve()),
                decoded_sha256=file_sha(destination),decoded_samples=info.frames,decoded_duration=info.duration)
    dump_json(cache_path,cached)
    return dict(record,**{k:cached[k] for k in ('decoded_path','decoded_sha256','decoded_samples','decoded_duration')},decode_cached=False)

def decode_dataset(report,paths,progress=None):
    records,errors=[],[]
    for i,r in enumerate(report['records']):
        try:
            records.append(decode_record(r,paths))
        except (ValueError,OSError,subprocess.TimeoutExpired) as exc:
            errors.append({'file_name':r['file_name'],'error':str(exc)})
        if progress:
            progress((i+1)/len(report['records']))
    payload=dict(records=records,errors=errors,ground_truth_sha256=report['ground_truth_sha256'])
    dump_json(paths.cache/'decoded_manifest.json',payload)
    return payload

def decode_for_playback(source):
    """上传/检测 M4A 的本地缓存；不会修改或移动来源。"""
    from config import DATA
    from .real_data import file_sha
    import hashlib
    cache=DATA/'cache'/'playback'
    cache.mkdir(parents=True,exist_ok=True)
    if isinstance(source,(str,Path)):
        original=Path(source).resolve()
        digest=file_sha(original)
    else:
        source.seek(0)
        content=source.read()
        digest=hashlib.sha256(content).hexdigest()
        original=cache/f'{digest}.m4a'
        if not original.exists():
            original.write_bytes(content)
    destination=cache/f'{digest}.wav'
    manifest=cache/f'{digest}.json'
    if destination.exists() and manifest.exists():
        meta=load_json(manifest)
        if valid_pcm(destination) and file_sha(destination)==meta['decoded_sha256']:
            return destination,meta['original_sr']
    info=probe_audio(original)
    temporary=cache/f'{digest}.{uuid.uuid4().hex}.tmp.wav'
    try:
        run_media([locate_ffmpeg(),'-nostdin','-hide_banner','-loglevel','error','-y','-i',str(original),
                   '-map','0:a:0','-vn','-map_metadata','-1','-ar','16000','-ac','1','-c:a','pcm_s16le',str(temporary)])
        if not valid_pcm(temporary):
            raise ValueError('M4A 未能解码为有效音频')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    dump_json(manifest,dict(original_sr=info['original_sr'],decoded_sha256=file_sha(destination)))
    return destination,info['original_sr']
