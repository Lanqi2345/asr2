"""听迹 · single-recording audio inspection."""
import base64
from html import escape
from io import BytesIO
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import streamlit as st

from audio_io import ROOT, read_audio, read_split
from ui_detectors import POOL, UNIFIED, WBD, run, version

st.set_page_config(page_title="听迹 · 音频篡改检测", page_icon="🎧", layout="wide")
HERE = Path(__file__).parent
st.html("<style>" + (HERE / "app.css").read_text(encoding="utf-8") + "</style>")
player = st.components.v2.component(
    "tingji_player",
    js=(HERE / "player.js").read_text(encoding="utf-8"),
    css=(HERE / "player.css").read_text(encoding="utf-8"),
)
state = st.session_state


def decode(source, token):
    if isinstance(source, Path):
        y, rate, channel = read_audio(source)
    else:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / ("input" + Path(source.name).suffix.lower())
            path.write_bytes(source.getbuffer())
            y, rate, channel = read_audio(path)
    if not np.isfinite(y).all() or np.std(y) < 1e-7:
        raise ValueError("这段录音没有可分析的有效声音。")
    # Playback is a mono preview of the same channel used by both detectors.
    divisor = gcd(rate, 16000)
    preview = y if rate == 16000 else resample_poly(y, 16000 // divisor, rate // divisor)
    buf = BytesIO()
    sf.write(buf, preview, 16000, format="WAV", subtype="PCM_16")
    return dict(token=token, name=source.name, y=y, rate=rate, channel=channel,
                wav=base64.b64encode(buf.getbuffer()).decode("ascii"), results={})


@st.fragment(run_every=.8)
def monitor():
    job = state.get("pending")
    if job is None:
        return
    future, method, files, started, token = job
    if not future.done():
        elapsed = int(monotonic() - started)
        st.info(f"{method} 正在分析录音 · {elapsed} 秒　首次加载模型可能需要一些时间。", icon="⏳")
        return
    state.pop("pending")
    if state.get("track", {}).get("token") != token:
        st.rerun()
    try:
        state.track["results"][method] = (files, future.result())
    except Exception as exc:
        state.failure = str(exc) or type(exc).__name__
    st.rerun()


busy = "pending" in state
st.html("""
<div class="mast">
  <div class="wordmark"><svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true">
    <rect width="36" height="36" rx="11" fill="#08685e"/>
    <path d="M8 16v4m5-10v16m5-20v24m5-17v10m5-8v6" fill="none" stroke="#c5f8df"
          stroke-width="2.6" stroke-linecap="round"/></svg>听迹</div>
  <span class="privacy">本地分析</span>
</div>
<div class="intro"><h1>音频篡改检测</h1><p>检查录音中的可疑剪接，定位并复听异常片段。</p></div>
""")

samples = ROOT / "results/splits_v1"
examples = {}
if (samples / "test.csv").is_file():
    examples = {r["sample_id"]: ROOT / r["file_path"] for r in read_split(samples, "test")
                if (ROOT / r["file_path"]).is_file() and (ROOT / r["file_path"]).resolve().is_relative_to(ROOT)}
with st.container(border=True, key="desk"):
    left, right = st.columns([1.28, 1], gap="large")
    with left:
        mode = st.segmented_control("录音来源", ["示例录音", "上传音频"], default="示例录音",
                                    required=True, disabled=busy, key="origin") if examples else "上传音频"
        token = source = None
        if mode == "上传音频":
            source = st.file_uploader("选择音频", type=["wav","mp3","m4a","flac","ogg","aac","opus","wma"],
                                      label_visibility="collapsed", disabled=busy, key="upload")
            if source is not None:
                token = ("upload", source.file_id)
        else:
            sid = st.selectbox("示例录音", sorted(examples, key=lambda k: (k != "1-2-M1", k)),
                               label_visibility="collapsed", format_func=lambda k: examples[k].name,
                               disabled=busy, key="example")
            source = examples[sid]
            token = (sid, source.stat().st_mtime_ns, source.stat().st_size)
        if source is None:
            state.pop("track", None)
        elif state.get("track", {}).get("token") != token:
            state.pop("track", None)
            try:
                state.track = decode(source, token)
            except Exception as exc:
                st.error(f"无法读取录音，请检查格式或尝试 WAV 文件。{exc}")
        track = state.get("track")
        if track:
            st.caption(f"{len(track['y'])/track['rate']:.2f} 秒　 ·　 {track['rate']/1000:g} kHz　 ·　 声道 {track['channel']+1}")
    with right:
        method = st.segmented_control("检测方法", [UNIFIED, WBD], default=UNIFIED,
                                      required=True, width="stretch", key="method_choice", disabled=busy)
        st.caption("综合波形、混响与语音变化，复核剪接痕迹。" if method == UNIFIED
                   else "逐帧查找语音边界，突发声响也可能触发提示。")
        files = None
        try:
            files = version(method)
        except OSError as exc:
            st.error(f"找不到模型文件 {exc.filename}")
        result = None
        if track and files:
            previous = track["results"].get(method)
            if previous and previous[0] == files:
                result = previous[1]
        invalid = False
        if track:
            minimum = 2 if method == UNIFIED else .08
            invalid = len(track["y"]) < minimum * track["rate"] or (method == UNIFIED and track["rate"] < 8000)
            if invalid:
                st.warning(f"{method} 需要至少 {minimum} 秒的录音" + ("，采样率至少 8 kHz。" if method == UNIFIED else "。"))
        if st.button("检测中…" if busy else "重新检测" if result else "开始检测",
                     type="primary", icon=":material/graphic_eq:", width="stretch",
                     disabled=busy or not track or not files or invalid):
            track["results"].pop(method, None)
            state.pending = (POOL.submit(run, method, files, track["y"], track["rate"]),
                             method, files, monotonic(), track["token"])
            st.rerun()

if busy:
    monitor()
if "failure" in state:
    st.error("检测未完成，" + state.pop("failure"))
if track:
    points = result["points"] if result else []
    with st.container(border=True, key="listening"):
        if result:
            title = f"发现 {len(points)} 处可疑位置" if points else "未发现达到阈值的剪接痕迹"
            hint = method + "　·　" + result["description"]
        else:
            title, hint = "录音预览", "点击波形可跳转播放位置"
        tag = "flag" if points else "clear" if result else "idle"
        st.html(f'<div class="outcome {tag}"><div><strong>{title}</strong><p>{hint}</p></div>'
                f'<span>{escape(track["name"])}</span></div>')
        player(data=dict(wav=track["wav"], marks=points), key="listen", width="stretch")
        if result:
            st.caption("检测结果仅用于辅助复核。自然声响可能触发报警，未报警也不能排除编辑。")
