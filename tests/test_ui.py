from pathlib import Path
import subprocess
import socket
import sys
import time
import urllib.request
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]

def _app():
    return AppTest.from_file(str(ROOT/'app.py'),default_timeout=90).run()

def _clean(app):
    assert not app.exception,str(app.exception)
    assert not app.error,str(app.error)

def test_three_presentation_pages_only():
    app=_app()
    _clean(app)
    assert app.sidebar.radio[0].options==['音频检测','算法对比','音频剪辑']
    assert app.sidebar.radio[0].value=='音频检测'
    for page in ('算法对比','音频剪辑','音频检测'):
        app.sidebar.radio[0].set_value(page).run()
        _clean(app)
        assert not any(s.label in ('审核结论','决策树数量','演示类型训练集') for s in app.selectbox)
        assert not any(b.label in ('检查并准备录音','保存并审核下一条','开始训练并保存') for b in app.button)

def test_edit_download_then_detect_and_compare():
    app=_app()
    app.sidebar.radio[0].set_value('音频剪辑').run()
    _clean(app)
    next(s for s in app.slider if s.label=='主音频时间范围').set_value((.25,1.25)).run()
    next(b for b in app.button if b.key=='editor_generate').click().run()
    _clean(app)
    result=app.session_state['edited_result']
    assert result.audio.duration==1.
    assert any(b.label=='下载 WAV' for b in app.get('download_button'))
    next(b for b in app.button if b.key=='editor_detect').click().run()
    _clean(app)
    assert app.sidebar.radio[0].value=='音频检测'
    assert next(r for r in app.radio if r.key=='detection_source').value=='刚生成的音频'
    next(s for s in app.selectbox if s.label=='检测算法').set_value('C').run()
    next(b for b in app.button if b.label=='开始检测').click().run()
    _clean(app)
    assert len(app.metric)==4
    app.sidebar.radio[0].set_value('算法对比').run()
    next(r for r in app.radio if r.key=='compare_source').set_value('刚生成的音频').run()
    next(s for s in app.multiselect if s.label=='对比方法').set_value(['A','B','C']).run()
    next(b for b in app.button if b.label=='运行算法对比').click().run()
    _clean(app)
    assert len(app.dataframe[0].value)==3

def test_server_http_health():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    with (ROOT/'results'/'streamlit-smoke.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen([sys.executable,'-m','streamlit','run',str(ROOT/'app.py'),
                                  '--server.headless','true','--server.address','127.0.0.1','--server.port',str(port)],
                                 cwd=ROOT,stdout=log,stderr=log)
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
