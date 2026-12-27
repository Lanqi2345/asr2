"""人工核对文稿只读适配、真实录音清单与完整性核验。"""
from dataclasses import dataclass
from pathlib import Path
from io import StringIO
import hashlib
import re
import pandas as pd
from config import DATA, RESULTS
from .utils import dump_json

NORMAL_RE = re.compile(r'^(\d+)-(\d+)-([AB])\.(m4a|wav|flac|mp3)$',re.I)
EVENT_RE = re.compile(r'^(\d+)-N([1-5])-(\d+)\.(m4a|wav|flac|mp3)$',re.I)
EVENT_NAMES = {'1':'移动桌子','2':'咳嗽','3':'放下书本','4':'手机位置移动','5':'音量突然变化'}
REVIEW_STATES = ['待审核','审核通过','语义不连贯','存在明显断字','对齐错误','需要重新生成','排除样本']

@dataclass(frozen=True)
class RealPaths:
    raw: Path
    ground_truth: Path
    output: Path = DATA

    @property
    def labels(self):
        return self.output/'labels'

    @property
    def cache(self):
        return self.output/'cache'

    def prepare(self):
        for p in (self.labels,self.cache,self.output/'processed'/'decoded',self.output/'processed'/'spliced'):
            p.mkdir(parents=True,exist_ok=True)

def real_paths():
    for base in (DATA, DATA/'data'):
        if (base/'labels'/'ground_truth.csv').is_file():
            return RealPaths(base/'raw',base/'labels'/'ground_truth.csv')
    return RealPaths(DATA/'raw',DATA/'labels'/'ground_truth.csv')

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def read_csv_safe(path):
    raw=Path(path).read_bytes()
    for encoding in ('utf-8-sig','gb18030'):
        try:
            text=raw.decode(encoding)
            frame=pd.read_csv(StringIO(text),dtype=str,keep_default_na=False)
            frame.columns=[c.strip().lstrip('\ufeff') for c in frame.columns]
            return frame,encoding
        except UnicodeDecodeError:
            continue
    raise ValueError('CSV 不是可识别的 UTF-8/UTF-8-SIG/GB18030 编码')

def parse_name(name):
    m=NORMAL_RE.fullmatch(name)
    if m:
        speaker,topic,environment,_=m.groups()
        return dict(speaker_id=speaker,topic_id=topic,environment=environment.upper(),sample_type='normal',
                    natural_event='none',take_id='',group_id=f'{speaker}-{topic}')
    m=EVENT_RE.fullmatch(name)
    if m:
        speaker,event,take,_=m.groups()
        return dict(speaker_id=speaker,topic_id='',environment='',sample_type='natural_events',
                    natural_event=EVENT_NAMES[event],event_id=f'N{event}',take_id=take,
                    group_id=f'event:{speaker}:N{event}:{take}')
    raise ValueError('文件名不符合 speaker-topic-A/B 或 speaker-N事件-take 规则')

def audit_dataset(paths=None, probe=True, save=True):
    from .audio_decode import probe_audio
    paths=paths or real_paths()
    table,encoding=read_csv_safe(paths.ground_truth)
    required={'file_name','speaker_id','topic_id','environment','prefix','target','suffix','sample_type'}
    missing=required-set(table.columns)
    if missing:
        raise ValueError('Ground Truth 缺少字段：'+', '.join(sorted(missing)))
    duplicate_records=table.loc[table['file_name'].duplicated(False),'file_name'].tolist()
    audio_files=sorted(p for p in paths.raw.rglob('*') if p.is_file() and p.suffix.lower() in ('.m4a','.wav','.flac','.mp3'))
    by_name={}
    for p in audio_files:
        by_name.setdefault(p.name,[]).append(p)
    duplicates=[{'file_name':n,'paths':[str(p) for p in ps]} for n,ps in by_name.items() if len(ps)>1]
    missing_files=sorted(set(table['file_name'])-set(by_name))
    missing_transcripts=sorted(set(by_name)-set(table['file_name']))
    errors=[]
    rows=[]
    for p in audio_files:
        matches=table[table['file_name']==p.name]
        try:
            parsed=parse_name(p.name)
            if len(matches)!=1:
                raise ValueError(f'文稿记录数量为 {len(matches)}，应为 1')
            row=matches.iloc[0].to_dict()
            for field in ('speaker_id','topic_id','environment','sample_type'):
                actual=row[field].strip()
                expected=parsed[field]
                if field=='environment':
                    actual={'校园':'A','校园环境':'A','自习室':'B','自习室环境':'B'}.get(actual,actual)
                if actual != expected:
                    raise ValueError(f'{field} 与文件名不一致：CSV={actual!r}, 文件名={expected!r}')
            category='normal' if parsed['sample_type']=='normal' else 'natural_events'
            if p.parent.name!=category:
                raise ValueError(f'录音应在 {category} 目录')
            if row.get('is_spliced','0').strip() not in ('','0','0.0','False','false') or row.get('splice_times','[]').strip() not in ('','[]'):
                raise ValueError('原始连续录音标签必须为 is_spliced=0、splice_times=[]')
            if category=='normal' and not row['target'].strip():
                raise ValueError('正常录音缺少 target 文稿')
            if category=='natural_events' and row.get('natural_event','').strip() not in ('',parsed['natural_event']):
                raise ValueError('自然事件类型与文件名不一致')
            claimed=row.get('file_path','').replace('\\','/')
            if claimed and Path(claimed).name!=p.name:
                raise ValueError('file_path 与 file_name 不一致')
            record=dict(row,**{k:v for k,v in parsed.items() if k not in row})
            record.update(parsed)
            record.update(file_path=str(p.resolve()),source_sha256=file_sha(p),format=p.suffix.lower()[1:])
            if probe:
                record.update(probe_audio(p))
            rows.append(record)
        except (ValueError,OSError) as exc:
            errors.append({'file_name':p.name,'error':str(exc)})
    normal=[r for r in rows if r['sample_type']=='normal']
    groups={r['group_id'] for r in normal}
    missing_pairs=[g for g in sorted(groups) if {r['environment'] for r in normal if r['group_id']==g}!={'A','B'}]
    report=dict(raw_root=str(paths.raw.resolve()),ground_truth_path=str(paths.ground_truth.resolve()),
                ground_truth_sha256=file_sha(paths.ground_truth),encoding=encoding,columns=table.columns.tolist(),
                actual_audio_count=len(audio_files),normal_count=sum(bool(NORMAL_RE.fullmatch(p.name)) for p in audio_files),
                natural_count=sum(bool(EVENT_RE.fullmatch(p.name)) for p in audio_files),matched_count=len(rows),
                transcript_count=len(table),missing_files=missing_files,missing_transcripts=missing_transcripts,
                duplicate_records=duplicate_records,duplicate_audio=duplicates,errors=errors,missing_ab_pairs=missing_pairs,
                records=rows)
    report['ready']=not any(report[k] for k in ('missing_files','missing_transcripts','duplicate_records','duplicate_audio','errors','missing_ab_pairs'))
    if save:
        paths.prepare()
        dump_json(paths.cache/'integrity_report.json',report)
    return report

def verify_originals(report):
    changes=[]
    for r in report['records']:
        if not Path(r['file_path']).is_file() or file_sha(r['file_path'])!=r['source_sha256']:
            changes.append(r['file_name'])
    if file_sha(report['ground_truth_path'])!=report['ground_truth_sha256']:
        changes.append('ground_truth.csv')
    if changes:
        raise ValueError('原始资料发生变化：'+', '.join(changes))
    return True
