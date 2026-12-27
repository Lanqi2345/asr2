"""来源隔离检查，支持当前 speaker-topic 联合组策略。"""
def assert_no_leakage(rows):
    seen,speakers,groups={},{},{}
    for r in rows:
        for source in r['source_files']:
            if source in seen and seen[source]!=r['split']:
                raise ValueError('发现原始来源泄漏')
            seen[source]=r['split']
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
        for speaker in r.get('source_speakers',[]):
            if speaker and speaker in speakers and speakers[speaker]!=r['split']:
                raise ValueError('发现说话人泄漏')
            if speaker:
                speakers[speaker]=r['split']
