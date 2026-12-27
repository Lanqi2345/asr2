"""只验证三个展示页面与已有模型推理；不训练，不批量评估。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
from config import MODELS
from src.real_data import real_paths,file_sha

def clean(app):
    assert not app.exception,str(app.exception)
    assert not app.error,str(app.error)

def main():
    root=Path(__file__).resolve().parents[1]
    paths=real_paths()
    protected=[paths.ground_truth,paths.labels/'review_results.csv',MODELS/'D.joblib',MODELS/'E.joblib']
    before={str(p):file_sha(p) for p in protected if p.exists()}
    app=AppTest.from_file(str(root/'app.py'),default_timeout=120).run()
    clean(app)
    assert app.sidebar.radio[0].options==['音频检测','算法对比','音频剪辑']
    for algorithm in 'ABCDE':
        next(s for s in app.selectbox if s.label=='检测算法').set_value(algorithm).run()
        next(b for b in app.button if b.label=='开始检测').click().run()
        clean(app)
        assert len(app.metric)==4
        print('Existing-model inference:',algorithm,'OK',flush=True)
    app.sidebar.radio[0].set_value('算法对比').run()
    next(b for b in app.button if b.label=='运行算法对比').click().run()
    clean(app)
    assert len(app.dataframe[0].value)==5
    print('Five-algorithm single-audio comparison: OK',flush=True)
    app.sidebar.radio[0].set_value('音频剪辑').run()
    next(s for s in app.slider if s.label=='主音频时间范围').set_value((.25,1.25)).run()
    next(b for b in app.button if b.key=='editor_generate').click().run()
    clean(app)
    assert app.session_state['edited_result'].audio.duration==1.
    next(b for b in app.button if b.key=='editor_detect').click().run()
    clean(app)
    assert next(r for r in app.radio if r.key=='detection_source').value=='刚生成的音频'
    next(b for b in app.button if b.label=='开始检测').click().run()
    clean(app)
    assert before=={str(p):file_sha(p) for p in protected if p.exists()}
    print('Edit → download/detection; existing model and source hashes unchanged: OK',flush=True)

if __name__=='__main__':
    main()
