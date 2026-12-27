"""真实数据控件验收；只保存待审核状态，不代替人工审核。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
from src.real_data import real_paths,file_sha
from src.semantic_splicing import read_generated,effective_labels

def check(app):
    assert not app.exception,str(app.exception)
    assert not app.error,str(app.error)

def button(app,key=None,label=None):
    return next(b for b in app.button if b.key==key) if key else next(b for b in app.button if b.label==label)

def main():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=120).run()
    app.sidebar.radio[0].set_value('数据集管理').run()
    check(app)
    assert not app.tabs
    task=lambda:next(r for r in app.radio if r.key=='dataset_task')
    assert task().value=='审核样本'
    paths=real_paths()
    review_path=paths.labels/'review_results.csv'
    review_sha=file_sha(review_path) if review_path.exists() else None
    first=next(s for s in app.selectbox if s.key=='quality_candidate').value
    button(app,key='quality_skip').click().run()
    check(app)
    assert next(s for s in app.selectbox if s.key=='quality_candidate').value!=first
    task().set_value('检查切句').run()
    check(app)
    assert any(r.label=='试听部分' for r in app.radio)
    print('Focused review, skip/next navigation and phrase playback: OK',flush=True)
    task().set_value('准备数据').run()
    button(app,key='real_scan').click().run()
    check(app)
    button(app,key='decode_real').click().run()
    check(app)
    print('Preparation and cached M4A decode buttons: OK',flush=True)
    task().set_value('更多工具').run()
    next(s for s in app.multiselect if s.label=='语义剪接方式').set_value(['M1','M2','M3','M4','M5']).run()
    button(app,key='semantic_preview').click().run()
    check(app)
    before=len(read_generated(paths))
    button(app,key='semantic_single').click().run()
    check(app)
    button(app,key='semantic_batch').click().run()
    check(app)
    assert len(read_generated(paths))==before
    print('Composition previews, single/batch generation and duplicate suppression: OK',flush=True)
    next(s for s in app.selectbox if s.key=='dataset_tool').set_value('统计与导出').run()
    check(app)
    assert any(b.label=='导出审核通过的正式数据集' for b in app.button)
    next(s for s in app.selectbox if s.key=='dataset_tool').set_value('交叉验证').run()
    check(app)
    assert any(b.key=='run_group_cv' for b in app.button)
    assert (file_sha(review_path) if review_path.exists() else None)==review_sha
    print('Export and experiment tools are separate; real review records unchanged: OK',flush=True)
    app.sidebar.radio[0].set_value('音频检测').run()
    check(app)
    button(app,label='开始检测').click().run()
    check(app)
    assert len(app.metric)==4
    print('Existing C detector on a real continuous recording: OK',flush=True)

if __name__=='__main__':
    main()
