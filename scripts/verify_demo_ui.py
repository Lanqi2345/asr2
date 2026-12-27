"""先运行 cli.py demo --full，再执行本脚本核验真实控件交互。"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from streamlit.testing.v1 import AppTest
from config import LABELS,MODELS

def assert_clean(app):
    assert not app.exception, str(app.exception)
    assert not app.error, str(app.error)

def main():
    assert LABELS.exists() and all((MODELS/f'{a}.joblib').exists() for a in 'DE'), '请先执行 python cli.py demo --full'
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
    app.sidebar.radio[0].set_value('音频检测').run()
    assert_clean(app)
    for a in 'ABCDE':
        next(s for s in app.selectbox if s.label=='检测算法').set_value(a).run()
        next(b for b in app.button if b.label=='开始检测').click().run()
        assert_clean(app)
        assert len(app.metric)==4
        print(f'Detection {a}: OK',flush=True)
    app.sidebar.radio[0].set_value('算法对比').run()
    app.multiselect[0].set_value(list('ABCDE')).run()
    next(b for b in app.button if b.label=='运行算法对比').click().run()
    assert_clean(app)
    assert len(app.dataframe[0].value)==5
    print('Five-method comparison with labels: OK',flush=True)
    app.sidebar.radio[0].set_value('实验评估').run()
    app.multiselect[0].set_value(list('ABCDE')).run()
    next(c for c in app.checkbox if '冻结参数' in c.label).set_value(True).run()
    next(b for b in app.button if b.label=='开始独立评估').click().run()
    assert_clean(app)
    assert len(app.dataframe[0].value)==5
    print('Independent evaluation, charts, confusion matrices and exports: OK',flush=True)

if __name__=='__main__':
    main()
