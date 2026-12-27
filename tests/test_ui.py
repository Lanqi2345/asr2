from pathlib import Path
from streamlit.testing.v1 import AppTest
import subprocess
import socket
import sys
import time
import urllib.request

def test_all_pages_render():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=40).run()
    assert not app.exception
    for page in ('算法对比','数据集管理','模型训练','实验评估','音频检测'):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f'{page}: {app.exception}'

def test_real_composition_preview_button():
    import pytest
    from src.real_data import real_paths
    paths=real_paths()
    if not (paths.labels/'alignment_results.csv').exists():
        pytest.skip('真实对齐未完成，不能用模拟时间戳运行该控件验收')
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=90).run()
    app.sidebar.radio[0].set_value('数据集管理').run()
    next(r for r in app.radio if r.key=='dataset_task').set_value('更多工具').run()
    next(b for b in app.button if b.key=='semantic_preview').click().run()
    assert not app.exception
    assert not app.error
    assert any(b.key=='semantic_batch' for b in app.button)

def test_compact_review_save_and_advance_without_touching_real_reviews(tmp_path,monkeypatch):
    import pytest
    import shutil
    from src.real_data import real_paths,RealPaths,file_sha
    from src.semantic_splicing import read_reviews,effective_labels
    import views.real_dataset as workspace
    actual=real_paths()
    if not (actual.labels/'generated_labels.json').exists():
        pytest.skip('需要已有的真实候选')
    original_review=actual.labels/'review_results.csv'
    original_sha=file_sha(original_review) if original_review.exists() else None
    isolated=RealPaths(actual.raw,actual.ground_truth,tmp_path/'data')
    isolated.prepare()
    for name in ('generated_labels.json','alignment_results.csv','split_plan.json'):
        shutil.copy2(actual.labels/name,isolated.labels/name)
    shutil.copy2(actual.cache/'decoded_manifest.json',isolated.cache/'decoded_manifest.json')
    if (actual.cache/'integrity_report.json').exists():
        shutil.copy2(actual.cache/'integrity_report.json',isolated.cache/'integrity_report.json')
    monkeypatch.setattr(workspace,'real_paths',lambda:isolated)
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=90).run()
    assert not app.exception
    assert not app.tabs
    assert not any(s.label=='语义剪接方式' for s in app.multiselect)
    assert not any(s.label=='检测步长 / 秒' for s in app.selectbox)
    candidate=lambda:next(s for s in app.selectbox if s.key=='quality_candidate')
    first=candidate().value
    next(s for s in app.selectbox if s.key=='quality_verdict_'+first).set_value('审核通过')
    next(b for b in app.button if b.key=='quality_save').click().run()
    assert candidate().value==first
    assert app.warning
    assert not read_reviews(isolated)
    next(c for c in app.checkbox if c.key=='quality_confirm_'+first).check()
    next(b for b in app.button if b.key=='quality_save').click().run()
    assert not app.exception
    assert candidate().value!=first
    assert read_reviews(isolated)[0]['status']=='审核通过'
    second=candidate().value
    next(b for b in app.button if b.key=='quality_skip').click().run()
    assert not app.exception
    assert candidate().value!=second
    assert len(read_reviews(isolated))==1
    next(r for r in app.radio if r.key=='quality_filter').set_value('已通过').run()
    assert candidate().value==first
    next(r for r in app.radio if r.key=='dataset_task').set_value('检查切句').run()
    assert not app.exception
    assert any(r.label=='试听部分' for r in app.radio)
    assert not any(b.key=='quality_save' for b in app.button)
    next(r for r in app.radio if r.key=='dataset_task').set_value('准备数据').run()
    assert not app.exception
    assert any(b.key=='decode_real' for b in app.button)
    assert (file_sha(original_review) if original_review.exists() else None)==original_sha

def test_server_http_health():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    root=Path(__file__).resolve().parents[1]
    log=(root/'results'/'streamlit-smoke.log').open('w',encoding='utf-8')
    process=subprocess.Popen([sys.executable,'-m','streamlit','run',str(root/'app.py'),
                              '--server.headless','true','--server.address','127.0.0.1',
                              '--server.port',str(port)],cwd=root,stdout=log,stderr=log)
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline=time.monotonic()+25
        response=None
        while time.monotonic()<deadline and process.poll() is None:
            try:
                response=opener.open(f'http://127.0.0.1:{port}/_stcore/health',timeout=1).read().decode()
                break
            except OSError:
                time.sleep(.2)
        assert response=='ok'
    finally:
        process.terminate()
        process.wait(timeout=10)
        log.close()
