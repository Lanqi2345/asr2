"""听迹 · single-recording audio inspection."""
import hashlib
import json
from uuid import uuid4
from html import escape
from io import BytesIO
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import streamlit as st
from streamlit import runtime

st.set_page_config(page_title="听迹 · 音频篡改检测", page_icon="🎧", layout="wide")
HERE = Path(__file__).parent
st.html("<style>" + (HERE / "app.css").read_text(encoding="utf-8") + "</style>")
state = st.session_state
startup = st.empty()
if "desk_ready" not in state:
    startup.info("正在准备音频播放器和示例录音…", icon="🎧")

import numpy as np
import soundfile as sf
from audio_io import ROOT, read_audio, read_split
from ui_detectors import POOL, UNIFIED, WBD, run, version

player = st.components.v2.component(
    "tingji_player",
    js=(HERE / "player.js").read_text(encoding="utf-8"),
    css=(HERE / "player.css").read_text(encoding="utf-8"),
)


def decode(source, token, row):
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
    preview = y
    if rate != 16000:
        from scipy.signal import resample_poly
        divisor = gcd(rate, 16000)
        preview = resample_poly(y, 16000 // divisor, rate // divisor)
    buf = BytesIO()
    sf.write(buf, preview, 16000, format="WAV", subtype="PCM_16")
    truth = None
    if row and rate == int(row["sample_rate"]):
        pcm = np.rint(y * 32768).astype("<i2").tobytes()
        if hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"]:
            truth = [int(i) / rate for i in json.loads(row["splice_samples"])]
    return dict(token=token, uid=uuid4().hex, truth=truth, name=source.name, y=y, rate=rate, channel=channel,
                preview=buf.getvalue(), results={})


def open_track(source, token, row):
    # Only keep small built-in examples in this session. Uploaded audio is never pooled.
    if row is None:
        return decode(source, token, row)
    recent = state.setdefault("recent_examples", {})
    track = recent.pop(token, None)
    if track is None:
        track = decode(source, token, row)
    recent[token] = track
    while len(recent) > 3 or sum(t["y"].nbytes + len(t["preview"]) for t in recent.values()) > 32 * 1024**2:
        recent.pop(next(iter(recent)))
    return track


def submit(method, uid):
    track = state.get("track")
    if not track or track["uid"] != uid or "pending" in state:
        return
    try:
        files = version(method)
    except OSError as exc:
        state.failure = f"找不到模型文件 {exc.filename}"
        return
    track["results"].pop(method, None)
    future = POOL.submit(run, method, files, track["y"], track["rate"])
    state.pending = (future, method, files, monotonic(), uid)


@st.fragment(run_every=.8)
def monitor():
    job = state.get("pending")
    if job is None:
        return
    future, method, files, started, uid = job
    if not future.done():
        elapsed = int(monotonic() - started)
        st.info(f"{method} 正在分析录音 · {elapsed} 秒　首次加载模型可能需要一些时间。", icon="⏳")
        return
    state.pop("pending")
    if state.get("track", {}).get("uid") != uid:
        st.rerun()
    try:
        state.track["results"][method] = (files, future.result())
    except Exception as exc:
        state.failure = str(exc) or type(exc).__name__
    st.rerun()


st.html("""
<div class="mast">
  <h1 class="wordmark">
    <span class="sound-icon" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>
    <span class="brand">听迹</span>音频篡改检测
  </h1>
  <span class="privacy">本地分析</span>
</div>
""")

@st.cache_data(show_spinner=False)
def load_examples(directory, modified):
    return {r["sample_id"]: r for r in read_split(directory, "test")
            if (ROOT / r["file_path"]).is_file() and (ROOT / r["file_path"]).resolve().is_relative_to(ROOT)}


samples = ROOT / "results/splits_v1"
manifest = samples / "test.csv"
examples = load_examples(samples, manifest.stat().st_mtime_ns) if manifest.is_file() else {}
state.desk_ready = True
startup.empty()


@st.fragment
def desk():
    busy = "pending" in state
    with st.container(border=True, key="desk"):
        left, right = st.columns([1.28, 1], gap="large")
        with left:
            mode = st.segmented_control("录音来源", ["示例录音", "上传音频"], default="示例录音",
                                        required=True, disabled=busy, key="origin") if examples else "上传音频"
            token = source = row = None
            if mode == "上传音频":
                source = st.file_uploader("选择音频", type=["wav","mp3","m4a","flac","ogg","aac","opus","wma"],
                                          label_visibility="collapsed", disabled=busy, key="upload")
                if source is not None:
                    token = ("upload", source.file_id)
            else:
                sid = st.selectbox("示例录音", sorted(examples, key=lambda k: (k != "1-2-M1", k)),
                                   label_visibility="collapsed", format_func=lambda k: examples[k]["file_name"],
                                   disabled=busy, key="example")
                row = examples[sid]
                source = ROOT / row["file_path"]
                if source.is_file():
                    info = source.stat()
                    token = (sid, source, info.st_mtime_ns, info.st_size, row["pcm_sha256"], row["splice_samples"])
                else:
                    source = None
                    st.error("示例文件已移除，请更换录音。")
            if source is None:
                state.pop("track", None)
            elif state.get("track", {}).get("token") != token or "preview" not in state.track:
                state.pop("track", None)
                loading = st.empty()
                try:
                    if token not in state.get("recent_examples", {}):
                        loading.info("正在读取录音并准备波形…", icon="🎧")
                    state.track = open_track(source, token, row)
                except Exception as exc:
                    st.error(f"无法读取录音，请检查格式或尝试 WAV 文件。{exc}")
                finally:
                    loading.empty()
            track = state.get("track")
            if track:
                if row and track["truth"] is None:
                    st.warning("录音与清单不一致，已隐藏真实位置。")
        with right:
            method = st.segmented_control("检测方法", [UNIFIED, WBD], default=UNIFIED,
                                          required=True, width="stretch", key="method_choice", disabled=busy)
            result = None
            if track:
                previous = track["results"].get(method)
                if previous:
                    try:
                        if previous[0] == version(method):
                            result = previous[1]
                    except OSError:
                        track["results"].pop(method, None)
            invalid = False
            if track:
                minimum = 2 if method == UNIFIED else .08
                invalid = len(track["y"]) < minimum * track["rate"] or (method == UNIFIED and track["rate"] < 8000)
                if invalid:
                    st.warning(f"{method} 需要至少 {minimum} 秒的录音" + ("，采样率至少 8 kHz。" if method == UNIFIED else "。"))
            st.button("检测中…" if busy else "重新检测" if result else "开始检测",
                      type="primary", icon=":material/graphic_eq:", width="stretch",
                      disabled=busy or not track or invalid,
                      on_click=submit, args=(method, track["uid"] if track else None))

    with st.container(key="analysis_status"):
        if busy:
            monitor()
        if "failure" in state:
            st.error("检测未完成，" + state.pop("failure"))
    if track:
        points = result["points"] if result else []
        with st.container(border=True, key="listening"):
            if result:
                title = f"发现 {len(points)} 处可疑位置" if points else "未发现达到阈值的剪接痕迹"
                hint = result.get("description", "") if method == WBD else ""
            else:
                title, hint = "录音预览", ""
            tag = "flag" if points else "clear" if result else "idle"
            detail = f"<p>{escape(hint)}</p>" if hint else ""
            st.html(f'<div class="outcome {tag}"><div><strong>{title}</strong>{detail}</div>'
                    f'<span>{escape(track["name"])}</span></div>')
            # Register on every full rerun so Streamlit retains the same local media URL.
            url = runtime.get_instance().media_file_mgr.add(track["preview"], "audio/wav", "tingji.preview")
            base = st.get_option("server.baseUrlPath").strip("/")
            if base:
                url = "/" + base + "/" + url.lstrip("/")
            player(data=dict(uid=track["uid"], url=url, marks=points, truth=track["truth"]),
                   key="listen_" + track["uid"], width="stretch")


desk()
