"""先来源分组划分，再在各集合内操作；所有保存样本统一 FLOAT WAV。"""
from pathlib import Path
import hashlib
import uuid
import numpy as np
import pandas as pd
import soundfile as sf
from config import DATA, LABELS, prepare_dirs
from .preprocessing import load_audio
from .utils import dump_json

TYPES = ['cross_environment','cross_device','delete','insert','reorder','crossfade']
EVENTS = ['door','cough','desk','air_conditioner','environment_switch','speaker_switch',
          'microphone_move','volume_jump','pause']

def scan_sources(root=None):
    root = Path(root or DATA/'raw').resolve()
    meta_file = root/'metadata.csv'
    metadata = pd.read_csv(meta_file,keep_default_na=False).set_index('relative_path').to_dict('index') if meta_file.exists() else {}
    records, errors = [], []
    for path in sorted(root.rglob('*')):
        if path.suffix.lower() not in ('.wav','.flac','.mp3'):
            continue
        rel = path.relative_to(root).as_posix()
        m = metadata.get(rel,{})
        event = str(m.get('natural_event','none'))
        if rel.startswith('natural_events/') and event in ('none',''):
            event = 'unspecified'
        try:
            a = load_audio(path)
            # 内容散列覆盖改名、容器变化及同采样内容的副本。
            content = hashlib.sha256(a.samples.astype('<f4').tobytes()).hexdigest()
            records.append(dict(source_id=content,file_path=str(path),relative_path=rel,
                                duration=a.duration,speaker_id=str(m.get('speaker_id','')),
                                environment=str(m.get('environment','unknown')),
                                device_id=str(m.get('device_id','unknown')),
                                natural_event=event,
                                is_natural=event not in ('none',''),
                                synthetic=str(m.get('synthetic','false')).lower()=='true'))
        except ValueError as exc:
            errors.append({'file':rel,'error':str(exc)})
    return records, errors

def assign_splits(records, seed=42):
    # 并查集：同一说话人和重复内容都必须在同一组。
    parent = list(range(len(records)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    seen = {}
    for i,r in enumerate(records):
        keys = [('source',r['source_id'])]
        if r['speaker_id']:
            keys.append(('speaker',r['speaker_id']))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    groups = sorted({find(i) for i in range(len(records))})
    if len(groups)<3:
        raise ValueError('至少需要 3 个独立来源组（建议 ≥20 位说话人），不能复制同一录音凑集合')
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_test = max(1,round(len(groups)*.15))
    n_val = max(1,round(len(groups)*.15))
    mapping = {g: ('test' if i<n_test else 'val' if i<n_test+n_val else 'train') for i,g in enumerate(groups)}
    return [dict(r,split=mapping[find(i)]) for i,r in enumerate(records)]

def splice_samples(a, b, kind, rng, sr=16000):
    """返回真实采样坐标边界；交叉淡化边界定义为重叠区中心。"""
    if min(len(a),len(b)) < int(2.5*sr):
        raise ValueError('合成来源音频至少 2.5 秒')
    cut = int(rng.uniform(.3,.7)*len(a))
    other = int(rng.uniform(.3,.7)*len(b))
    if kind in ('cross_environment','cross_device'):
        return np.concatenate([a[:cut],b[other:]]), [cut/sr], []
    if kind=='delete':
        end = min(len(a)-int(.4*sr),cut+int(rng.uniform(.2,.7)*sr))
        return np.concatenate([a[:cut],a[end:]]), [cut/sr], []
    if kind=='insert':
        segment = b[other:other+int(rng.uniform(.4,1.)*sr)]
        return np.concatenate([a[:cut],segment,a[cut:]]), [cut/sr,(cut+len(segment))/sr], []
    if kind=='reorder':
        x=int(rng.uniform(.2,.4)*len(a))
        y=int(rng.uniform(.6,.8)*len(a))
        # A|B|C -> A|C|B，三段顺序均发生改变的接缝均标注。
        return np.concatenate([a[:x],a[y:],a[x:y]]), [x/sr,(x+len(a)-y)/sr], []
    if kind=='crossfade':
        left,right = a[:cut],b[other:]
        n = min(int(rng.uniform(.01,.05)*sr),len(left),len(right))
        alpha = np.linspace(0,1,n)
        out = np.concatenate([left[:-n],left[-n:]*(1-alpha)+right[:n]*alpha,right[n:]])
        return out,[(len(left)-n/2)/sr],[[float((len(left)-n)/sr),float(len(left)/sr)]]
    raise ValueError('未知剪接类型')

def assert_no_leakage(rows):
    seen, speakers, groups = {}, {}, {}
    for r in rows:
        for s in r['source_files']:
            if s in seen and seen[s]!=r['split']:
                raise ValueError('发现原始来源泄漏')
            seen[s]=r['split']
        if r.get('grouping_policy')=='speaker_topic':
            group=r.get('group_id')
            if not group:
                raise ValueError('缺少说话人-主题联合分组')
            if group in groups and groups[group]!=r['split']:
                raise ValueError('发现说话人-主题联合组泄漏')
            groups[group]=r['split']
            continue
        if r.get('grouping_policy')=='natural_record':
            continue
        for s in r.get('source_speakers',[]):
            if s and s in speakers and speakers[s]!=r['split']:
                raise ValueError('发现说话人泄漏')
            if s:
                speakers[s]=r['split']

def build_dataset(records, count=60, types=None, seed=42, labels_path=None, output_dir=None):
    prepare_dirs()
    if count<0:
        raise ValueError('样本数不能为负')
    types = list(types or TYPES)
    if any(t not in TYPES for t in types):
        raise ValueError('未知剪接类型')
    sources = assign_splits(records,seed)
    rng = np.random.default_rng(seed)
    run_id = uuid.uuid4().hex[:10]
    output = Path(output_dir or DATA/'processed'/run_id).resolve()
    output.mkdir(parents=True,exist_ok=True)
    cache = {r['file_path']:load_audio(r['file_path']).samples for r in sources}
    rows, warnings = [], []
    def save(y, origins, kind, split, points=None, intervals=None):
        audio_id = f'{run_id}_{len(rows):05d}'
        path = output/f'{audio_id}.wav'
        sf.write(path,y,16000,subtype='FLOAT')
        base=origins[0]
        rows.append(dict(audio_id=audio_id,file_path=str(path),duration=len(y)/16000,
                         is_spliced=bool(points),splice_times=points or [],splice_type=kind,
                         source_files=sorted({r['source_id'] for r in origins}),
                         source_paths=[r['file_path'] for r in origins],
                         source_speakers=sorted({r['speaker_id'] for r in origins}),
                         speaker_id=base['speaker_id'],environment=base['environment'],device_id=base['device_id'],
                         natural_event=base['natural_event'] if kind=='natural' else 'none',
                         split=split,synthetic=any(r['synthetic'] for r in origins),
                         transition_intervals=intervals or []))
    for r in sources:
        save(cache[r['file_path']],[r],'natural' if r['is_natural'] else 'normal',r['split'])
    # 数量按来源组比例分给各集合；小数据至少各生成一条。
    allocation = [int(count*.7),int(count*.15)]
    allocation += [count-sum(allocation)]
    for split,n in zip(('train','val','test'),allocation):
        pool = [r for r in sources if r['split']==split and not r['is_natural'] and r['duration']>=2.5]
        if not pool:
            warnings.append(f'{split} 缺少可剪接的正常来源，跳过 {n} 条')
            continue
        for i in range(n):
            kind=types[i%len(types)]
            candidates=[]
            for a in pool:
                for b in pool:
                    if kind=='cross_environment' and (a['environment']=='unknown' or b['environment']=='unknown' or a['environment']==b['environment']):
                        continue
                    if kind=='cross_device' and (a['device_id']=='unknown' or b['device_id']=='unknown' or a['device_id']==b['device_id']):
                        continue
                    if kind in ('insert','crossfade') and a['source_id']==b['source_id']:
                        continue
                    candidates.append((a,b))
            if not candidates:
                warnings.append(f'{split}/{kind} 没有符合来源条件的配对，未伪造该类型')
                continue
            a,b=candidates[int(rng.integers(len(candidates)))]
            origins=[a] if kind in ('delete','reorder') else [a,b]
            y,points,intervals=splice_samples(cache[a['file_path']],cache[b['file_path']],kind,rng)
            save(y,origins,kind,split,points,intervals)
    assert_no_leakage(rows)
    manifest=dict(seed=seed,split_ratio=[.7,.15,.15],sources=sources,records=rows,
                  warnings=sorted(set(warnings)),synthetic_only=all(r['synthetic'] for r in sources),
                  note='模拟数据仅用于软件测试；交叉淡化标签为重叠区中心')
    dump_json(labels_path or LABELS,manifest)
    return manifest

def create_demo(root=None, seed=42, speakers=12):
    """非音乐的语音样式调幅噪声/谐波测试信号，无真实语音或实验效力。"""
    from scipy.signal import lfilter
    root=Path(root or DATA/'demo'/'sources')
    rng=np.random.default_rng(seed)
    metadata=[]
    for i in range(speakers):
        for variant in range(3):
            sr=16000
            t=np.arange(sr*6)/sr
            carrier=sum(np.sin(2*np.pi*(100+7*i)*k*t+rng.uniform(0,6.28))/k for k in range(1,6))
            envelope=np.maximum(0,np.sin(2*np.pi*(1.2+.1*i)*t))**2
            noise=lfilter([1.],[1.,-.2-.2*variant],rng.normal(size=len(t)))
            y=.12*carrier*envelope + (.008+.003*variant)*noise
            natural=variant==2
            event=EVENTS[i%len(EVENTS)] if natural else 'none'
            if natural:
                center=rng.uniform(2,4)
                if event in ('door','cough','desk','microphone_move'):
                    y+=.12*rng.normal(size=len(t))*np.exp(-((t-center)/.06)**2)
                elif event in ('air_conditioner','environment_switch'):
                    y+=.02*noise/(1+np.exp(-np.clip((t-center)*50,-50,50)))
                elif event in ('speaker_switch','volume_jump'):
                    y*=1+.6/(1+np.exp(-np.clip((t-center)*50,-50,50)))
                else:
                    y*=1-.95*np.exp(-((t-center)/.3)**4)
            rel=f'{"natural_events" if natural else "normal"}/speaker_{i:02d}_{variant}.wav'
            path=root/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            sf.write(path,y,sr,subtype='FLOAT')
            metadata.append(dict(relative_path=rel,speaker_id=f'demo_{i:02d}',environment=f'room_{variant}',
                                 device_id=f'device_{variant}',natural_event=event,synthetic='true'))
    pd.DataFrame(metadata).to_csv(root/'metadata.csv',index=False,encoding='utf-8-sig')
    return root
