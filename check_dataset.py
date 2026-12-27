"""第一步：只读检查原始录音与人工文稿的对应关系。使用 Python 标准库。"""
import csv
import io
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
GROUND_TRUTH = ROOT / 'data' / 'labels' / 'ground_truth.csv'
AUDIO_EXTENSIONS = {'.m4a', '.wav', '.flac', '.mp3'}
NORMAL_NAME = re.compile(r'^(\d+)-([1-5])-([AB])\.(m4a|wav|flac|mp3)$', re.I)
EVENT_NAME = re.compile(r'^(\d+)-N([1-5])-(\d+)\.(m4a|wav|flac|mp3)$', re.I)
EVENTS = {'1': '移动桌子', '2': '咳嗽', '3': '放下书本', '4': '手机位置移动', '5': '音量突然变化'}


def read_ground_truth(path):
    content = path.read_bytes()
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('CSV 无法按 UTF-8、UTF-8-SIG 或 GB18030 读取')
    reader = csv.DictReader(io.StringIO(text, newline=''))
    if not reader.fieldnames:
        raise ValueError('CSV 没有表头')
    reader.fieldnames = [field.strip() for field in reader.fieldnames]
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError('CSV 表头包含重复字段')
    required = {'file_name', 'speaker_id', 'topic_id', 'environment', 'prefix', 'target', 'suffix', 'sample_type'}
    missing = required - set(reader.fieldnames)
    if missing:
        raise ValueError('CSV 缺少字段：' + '、'.join(sorted(missing)))
    records = []
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'CSV 第 {reader.line_num} 行的列数与表头不一致')
        records.append({key: value.strip() for key, value in row.items()})
    return records, encoding


def find_ffprobe():
    for candidate in (shutil.which('ffprobe'), 'D:/ffmpeg/bin/ffprobe.exe'):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def check_media(path, ffprobe):
    result = subprocess.run(
        [ffprobe, '-v', 'error', '-select_streams', 'a:0',
         '-show_entries', 'format=duration:stream=sample_rate,channels', '-of', 'json', str(path)],
        capture_output=True, encoding='utf-8', errors='replace', timeout=20,
    )
    if result.returncode:
        raise ValueError('无法读取音频媒体信息：' + result.stderr.strip()[-300:])
    try:
        info = json.loads(result.stdout)
        stream = info['streams'][0]
        duration = float(info['format']['duration'])
        if not math.isfinite(duration) or duration <= 0 or int(stream['sample_rate']) <= 0 or int(stream['channels']) <= 0:
            raise ValueError('音频时长、采样率或声道数无效')
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('缺少有效音频流或时长信息') from exc


def check_dataset():
    if not RAW.is_dir():
        raise ValueError(f'找不到原始录音文件夹：{RAW}')
    if not GROUND_TRUTH.is_file():
        raise ValueError(f'找不到人工文稿表：{GROUND_TRUTH}')
    records, encoding = read_ground_truth(GROUND_TRUTH)
    audio_files = sorted(path for path in RAW.rglob('*') if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS)
    files_by_name = defaultdict(list)
    rows_by_name = defaultdict(list)
    for path in audio_files:
        files_by_name[path.name].append(path)
    for row in records:
        rows_by_name[row['file_name']].append(row)

    errors = []
    if not audio_files:
        errors.append('原始文件夹中没有找到音频')
    if not records:
        errors.append('CSV 中没有数据记录')
    for name in sorted(rows_by_name.keys() - files_by_name.keys()):
        errors.append(f'缺失音频：{name or "CSV 中的空文件名"}')
    for name in sorted(files_by_name.keys() - rows_by_name.keys()):
        errors.append(f'缺失文稿记录：{name}')
    for name, rows in rows_by_name.items():
        if len(rows) > 1:
            errors.append(f'CSV 重复记录：{name}，共 {len(rows)} 条')
    for name, paths in files_by_name.items():
        if len(paths) > 1:
            errors.append(f'重复音频文件名：{name}，位置为 ' + '、'.join(str(p.relative_to(RAW)) for p in paths))

    groups = defaultdict(set)
    matched = 0
    ffprobe = find_ffprobe()
    media_ok = 0
    for path in audio_files:
        normal = NORMAL_NAME.fullmatch(path.name)
        event = EVENT_NAME.fullmatch(path.name)
        if normal:
            speaker, topic, environment, _ = normal.groups()
            environment = environment.upper()
            expected = dict(speaker_id=speaker, topic_id=topic, environment=environment, sample_type='normal')
            groups[f'{speaker}-{topic}'].add(environment)
        elif event:
            speaker, event_id, take, _ = event.groups()
            expected = dict(speaker_id=speaker, topic_id='', environment='', sample_type='natural_events')
        else:
            errors.append(f'文件命名异常：{path.name}')
            continue
        category = path.relative_to(RAW).parts[0]
        if category != expected['sample_type']:
            errors.append(f'{path.name}：应放在 {expected["sample_type"]} 文件夹')
        rows = rows_by_name.get(path.name, [])
        if len(rows) == 1 and len(files_by_name[path.name]) == 1:
            matched += 1
            row = rows[0]
            for field, value in expected.items():
                actual = row[field]
                if field == 'environment':
                    actual = {'校园': 'A', '校园环境': 'A', '自习室': 'B', '自习室环境': 'B'}.get(actual, actual)
                if actual != value:
                    errors.append(f'{path.name}：{field} 不一致，文稿表={actual!r}，文件名={value!r}')
            if normal and not row['target']:
                errors.append(f'{path.name}：目标语句 target 为空')
            if event and row.get('natural_event', '') not in ('', EVENTS[event_id]):
                errors.append(f'{path.name}：自然事件名称与编号 N{event_id} 不一致')
            if event and row.get('take_id', '') not in ('', take):
                errors.append(f'{path.name}：录制次数 take_id 与文件名不一致')
            if row.get('is_spliced', '0') not in ('', '0', '0.0', 'False', 'false') or row.get('splice_times', '[]') not in ('', '[]'):
                errors.append(f'{path.name}：原始录音应标为未剪接、空剪接点')
            declared = row.get('file_path', '').replace('\\', '/')
            if declared and declared.rsplit('/', 1)[-1] != path.name:
                errors.append(f'{path.name}：CSV 的 file_path 文件名不一致')
        if ffprobe:
            try:
                check_media(path, ffprobe)
                media_ok += 1
            except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                errors.append(f'{path.name}：{exc}')
    for group, environments in sorted(groups.items()):
        missing = {'A', 'B'} - environments
        if missing:
            errors.append(f'主题 {group} 缺少环境录音：' + '、'.join(sorted(missing)))

    counts = Counter(path.relative_to(RAW).parts[0] for path in audio_files)
    print('第一步：检查原始录音与文稿')
    print(f'CSV 编码：{encoding}')
    print(f'实际音频：{len(audio_files)} 条')
    print(f'正常录音：{counts["normal"]} 条')
    print(f'自然突变录音：{counts["natural_events"]} 条')
    print(f'CSV 记录：{len(records)} 条')
    print(f'文件名一一匹配：{matched} 条')
    if ffprobe:
        print(f'媒体信息可读取：{media_ok}/{len(audio_files)} 条（仅探测，未解码）')
    else:
        print('未找到 FFprobe：未执行音频媒体检查，当前仅核对文件与文稿。')
    if errors:
        print(f'\n发现 {len(errors)} 个问题：')
        for index, error in enumerate(errors, 1):
            print(f'{index}. {error}')
        return 1
    print('\n文件与文稿对应检查通过。' if not ffprobe else '\n文件、文稿对应和媒体信息检查通过。')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(check_dataset())
    except (ValueError, OSError, csv.Error) as error:
        print(f'检查无法完成：{error}', file=sys.stderr)
        sys.exit(1)
