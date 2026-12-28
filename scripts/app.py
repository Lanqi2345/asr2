"""Local Streamlit interface. Launch with python -m streamlit run scripts/app.py."""
import csv
import hashlib
from html import escape
import io
from importlib.util import find_spec
from inspect import signature
from time import monotonic
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from detection_metrics import match_points, summarize
from features_hi import MODELS
from run_g import ROOT, read_audio
from ui_charts import ranking, spectrum, timeline, waveform
from ui_detectors import (NAMES, G_SCANS, UNIFIED, assets, fingerprint, native_settings,
                          unified_model)
from ui_jobs import DetectionJob


RESULTS = ROOT / "results"
LABELS = {
    "highpass_ratio": "高频断裂响应", "lpc_ratio": "双向 LPC 残差比",
    "jump_ratio": "采样点跳变比", "multiscale_isolation": "多尺度孤立度",
    "burst": "瞬态聚集程度", "gain_change_db": "两侧能量差 (dB)",
    "energy_fraction": "八阶差分能量集中度", "c50_change_db": "C50 变化 (dB)",
    "wavlm_novelty": "WavLM 语音特征变化",
}
TEST = RESULTS / "splits_v1/test.csv"
PLOT = {"displaylogo": False, "scrollZoom": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
st.set_page_config(page_title="听迹 · 数字音频篡改检测", page_icon="🎙️", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1240px;padding-top:3.7rem;padding-bottom:3rem}
.brand {display:flex;align-items:center;gap:12px;min-height:44px}
.brand strong {font-size:24px;letter-spacing:3px;white-space:nowrap}
.brand span {font-size:14px;opacity:.72;border-left:1px solid #91a4bb75;padding-left:14px}
[data-testid="stMetric"] {border:1px solid #91a4bb44;border-radius:12px;padding:10px 14px}
[data-testid="stMetricValue"] {font-size:1.45rem;font-weight:600;font-variant-numeric:tabular-nums}
[data-testid="stMain"] h3 {font-size:1.14rem;letter-spacing:.025em;padding:0}
[data-testid="stMain"] h4 {font-size:1rem;padding:0}
.st-key-navigation [role="radiogroup"] {gap:4px;justify-content:flex-end;flex-wrap:wrap}
.st-key-navigation [role="radiogroup"] label {margin:0;padding:9px 15px;border-radius:9px}
.st-key-navigation [role="radiogroup"] label>div:first-child {position:absolute;opacity:0;width:1px}
.st-key-navigation label:has(input:checked) {background:#00796f;color:white}
.st-key-navigation label:focus-within {outline:2px solid #55afa7}
.st-key-navigation label:hover {box-shadow:inset 0 0 0 1px #00796f77}
.st-key-settings [data-testid="stVerticalBlock"] {gap:.75rem}
.st-key-settings h3 {margin-bottom:3px}
div.stButton button[kind="primary"] {background:#00796f;border-color:#00796f;min-height:44px}
div.stButton button[kind="primary"]:hover {background:#006259}
.audio-head {display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.audio-head b {font-size:17px;overflow-wrap:anywhere}
.audio-head span,.verdict small {font-size:13px;opacity:.8;font-variant-numeric:tabular-nums}
.verdict {border-radius:10px;padding:13px 17px;display:flex;align-items:center;gap:10px;
          flex-wrap:wrap;justify-content:space-between;background:#00867d12;border-left:4px solid #00867d}
.verdict.alert {background:#df702012;border-color:#d47229}
.verdict b {font-size:18px;font-weight:600}
.st-key-main_controls [data-testid="stVerticalBlock"] {gap:.6rem}
.st-key-main_controls [role="radiogroup"] {min-height:40px}
.st-key-main_controls button[kind="primary"] {min-height:40px}
.st-key-main_controls [data-testid="stFileUploaderDropzone"] {padding:.45rem .7rem}
.st-key-main_controls [data-testid="stFileUploaderDropzoneInstructions"] small {display:none}
.st-key-main_controls [data-testid="stFileUploaderDropzoneInstructions"] span {font-size:.82rem}
.st-key-main_overview [data-testid="stVerticalBlock"] {gap:.7rem}
.st-key-review_times [role="radiogroup"] {gap:6px;flex-wrap:wrap}
.st-key-review_times [role="radiogroup"] label {
  position:relative;margin:0;padding:5px 11px;border:1px solid #91a4bb55;
  border-radius:8px;font-variant-numeric:tabular-nums;cursor:pointer}
.st-key-review_times [role="radiogroup"] label p {font-size:14px}
.st-key-review_times [role="radiogroup"] label>div:first-child,
:is(.st-key-review_modes,.st-key-review_modes_chart) [role="radiogroup"] label>div:first-child {
  position:absolute;opacity:0;width:1px}
.st-key-review_times label:has(input:checked) {background:#00867d14;border-color:#00867d88;font-weight:600}
.st-key-review_times label:hover {border-color:#00867d}
:is(.st-key-review_modes,.st-key-review_modes_chart) [role="radiogroup"] {gap:16px;min-height:38px}
:is(.st-key-review_modes,.st-key-review_modes_chart) [role="radiogroup"] label {
  position:relative;margin:0;padding:5px 0;opacity:.68;border-bottom:2px solid transparent}
:is(.st-key-review_modes,.st-key-review_modes_chart) label:has(input:checked) {opacity:1;border-bottom-color:#00867d}
:is(.st-key-review_modes,.st-key-review_modes_chart) label:focus-within,.st-key-review_times label:focus-within {
  outline:2px solid #55afa7;outline-offset:2px}
.main-status {display:flex;align-items:center;gap:16px;padding:14px 18px;background:#14877710;
              border:1px solid #13897542;border-radius:12px;margin-bottom:3px}
.main-status.flag {background:#e3891610;border-color:#d2782240}
.main-status .count {display:grid;place-items:center;min-width:48px;height:48px;padding:0 9px;
                     background:#08786e;color:white;border-radius:12px;font-size:23px;font-weight:650}
.main-status.flag .count {background:#b95a15}
.main-status b {font-size:18px;letter-spacing:.01em}
.main-status small {display:block;font-size:13px;opacity:.82;margin-top:2px}
.main-status .method {margin-left:auto;font-size:13px;opacity:.8;white-space:nowrap}
.empty-audio {text-align:center;padding:48px 15px;background:#00867d08;border-radius:12px}
.empty-audio p {opacity:.75;font-size:14px;margin:8px auto}
@media(max-width:700px){.main-status .method{display:none}.main-status{gap:10px;padding:12px}}
@media(max-width:700px){.st-key-navigation [role="radiogroup"] {justify-content:flex-start}
.st-key-navigation [role="radiogroup"] label {padding:7px 10px}.block-container{padding-top:3.1rem}}
</style>
""", unsafe_allow_html=True)
BRAND = """
<div class="brand"><svg width="42" height="42" viewBox="0 0 42 42">
<rect width="42" height="42" rx="12" fill="#00796f"/>
<path d="M8 19v5m5-10v14m5-20v26m6-20v14m5-17v20m5-13v6"
 stroke="white" stroke-width="2.6" stroke-linecap="round"/></svg>
<strong>听迹</strong><span>数字音频篡改检测与辅助分析</span></div>
"""


def wav_bytes(y, rate):
    buf = io.BytesIO()
    sf.write(buf, y, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def clip_bytes(state, start, end):
    clips = state.setdefault("clips", {})
    key = (start, end)
    if key not in clips:
        if len(clips) >= 6:
            clips.pop(next(iter(clips)))
        clips[key] = wav_bytes(state["y"][start:end], state["rate"])
    return clips[key]


LAZY_PANELS = "on_change" in signature(st.expander).parameters


def details(label, key):
    if not LAZY_PANELS:
        return st.expander(label)
    panel = st.expander(label, key=key, on_change="rerun")
    return panel if panel.open else None


def chart(fig, key):
    st.plotly_chart(fig, key=key, width="stretch", config=PLOT)


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


@st.cache_data(max_entries=2, show_spinner=False)
def example_rows(version):
    with TEST.open(encoding="utf-8-sig", newline="") as f:
        return {r["sample_id"]: r for r in csv.DictReader(f)}


def split_rows():
    if not TEST.is_file():
        return {}
    return example_rows(TEST.stat().st_mtime_ns)


def discard_recording():
    previous = st.session_state.pop("recording", None)
    if previous and "job" in previous:
        previous["job"].cancel()


@st.fragment(run_every=1.0)
def monitor(key):
    state = st.session_state.get("recording")
    if not state or state["key"] != key or "job" not in state:
        return
    job = state["job"]
    if job.future.done():
        job.finish(state["runs"], state["errors"])
        del state["job"]
        st.rerun()
    completed, message = job.progress
    elapsed = int(monotonic() - job.started)
    st.progress(completed / len(job.schemes), text=f"{message} · 已等待 {elapsed} 秒")


def remember_upload():
    upload = st.session_state.get("audio_upload")
    if upload is None:
        st.session_state.pop("saved_upload", None)
        discard_recording()
    else:
        data = upload.getvalue()
        st.session_state.saved_upload = (upload.name, data, hashlib.sha256(data).hexdigest())


def source(compact=False):
    rows = split_rows()
    options = ["示例录音", "上传音频"] if rows else ["上传音频"]
    picker, field = st.columns([1.05, 1.55], vertical_alignment="center") if compact else (st, st)
    mode = picker.radio("音频来源", options, horizontal=True, label_visibility="collapsed", key="source_mode")
    if mode == "上传音频":
        upload = field.file_uploader("选择本地录音", type=["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "wma"],
                                     label_visibility="collapsed" if compact else "visible",
                                     key="audio_upload", on_change=remember_upload)
        if upload is None and "saved_upload" not in st.session_state:
            st.caption("支持 WAV、MP3、M4A、FLAC 等格式。")
            return None
        if upload is None:
            st.caption("已保留上次上传的录音，可重新上传替换。")
            if st.button("移除已保留的录音"):
                del st.session_state.saved_upload
                discard_recording()
                st.rerun()
        elif "saved_upload" not in st.session_state:
            remember_upload()
        saved = st.session_state.saved_upload
        if len(saved) == 2:  # Session opened before digest caching.
            saved = (*saved, hashlib.sha256(saved[1]).hexdigest())
            st.session_state.saved_upload = saved
        return saved[0], saved[1], None, saved[2]
    labels = {"normal": "正常", "natural_events": "自然突变", "spliced": "人工剪接"}
    ids = sorted(rows, key=lambda sid: (sid != "1-2-M1", sid))
    sid = field.selectbox("从测试集选择录音", ids, key="example_id", label_visibility="collapsed",
                       format_func=lambda k: f"{k}  ·  {labels.get(rows[k]['sample_type'], '其他')}  {rows[k].get('natural_event', '')}")
    row = rows[sid]
    path = (ROOT / row["file_path"]).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        st.error("示例录音路径无效，请切换到上传音频。")
        st.stop()
    stat = path.stat()
    version = (str(path), stat.st_mtime_ns, stat.st_size)
    state = st.session_state.get("recording", {})
    if state.get("example_version") == version:
        return path.name, None, row, state["key"]
    data = path.read_bytes()
    row = dict(row, example_version=version)
    return path.name, data, row, hashlib.sha256(data).hexdigest()


def reasons(point):
    terms = point.get("contributions", {})
    return "、".join(LABELS[k] for k in sorted(terms, key=terms.get, reverse=True)[:3]
                    if terms[k] > 0 and point[k] is not None)


def evidence(p, threshold, bias, main=False):
    terms = p["contributions"]
    if main:
        explanations = {
            "highpass_ratio": "高频变化与阶跃断裂形状的匹配程度",
            "lpc_ratio": "从两侧预测接缝处波形时的相对误差",
            "jump_ratio": "相邻采样点的跳变与周围变化的比值",
            "multiscale_isolation": "这次跳变在前后多个时间范围内的突出程度",
            "burst": "附近连续出现强烈跳变的程度",
            "gain_change_db": "前后各 25 毫秒音频的平均能量差",
            "energy_fraction": "集中在边界上的高阶差分能量占比",
            "c50_change_db": "两侧语音清晰度的变化，可能受房间混响影响",
            "wavlm_novelty": "前后语音特征的差异，也可能来自正常发音变化",
        }
        status = "达到报警阈值" if p["score"] >= threshold else "低于报警阈值"
        st.markdown(f"#### {p['time_s']:.4f} 秒 · {status}")
        keys = [k for k in sorted(terms, key=terms.get, reverse=True) if terms[k] > 0 and p[k] is not None][:2]
        if keys:
            for col, k in zip(st.columns(len(keys)), keys):
                col.markdown(f"**{LABELS[k]}**　{p[k]:.3f}")
                col.caption(explanations[k])
        st.caption("以上为主要加分项，仅用于辅助判断。" if keys else "该位置没有提高评分的特征。")
    else:
        st.markdown("#### 模型判断依据")
        st.write(f"主要正向贡献为{reasons(p) or '无'}。")
        st.caption(f"得分 {p['score']:.3f}　·　阈值 {threshold:.3f}　·　差值 {p['score']-threshold:+.3f}")
    if p["c50_change_db"] is None:
        st.caption("此处的有效语音上下文不足，C50 缺失，未参与评分。")
    panel = details("查看 9 项特征的原始值与评分贡献", "evidence_details")
    if panel is not None:
        with panel:
            if main:
                st.caption(f"得分 {p['score']:.3f}　·　阈值 {threshold:.3f}　·　差值 {p['score']-threshold:+.3f}")
            rows = [{"声学特征": LABELS[k], "原始值": "缺失" if p[k] is None else f"{p[k]:.4f}",
                     "评分贡献": f"{v:+.4f}", "影响": "未参与" if p[k] is None else
                     "提高" if v > 0 else "降低" if v < 0 else "中性"}
                    for k, v in sorted(terms.items(), key=lambda kv: -abs(kv[1]))]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(f"模型基准分 {bias:.4f} 加上各项贡献得到最终得分。贡献反映模型判断，不能证明编辑原因。")


@st.fragment
def main_overview(y, rate, result, raw, focus, truth, show, counts, run_key, manual):
    hits = result["peaks"]
    threshold = result["threshold"]
    total = len(hits)
    title = "发现可疑剪接位置" if total else "未发现明显剪接痕迹"
    detail = ("自然声响也可能触发提示。请结合标记两侧的声音判断。" if total else
              "没有候选达到报警阈值。平滑剪接仍可能漏检。")
    method = f"{focus}　·　{raw['rate']:,} Hz" + ("　·　手动阈值" if manual else "")
    st.markdown(f'<div class="main-status {"flag" if total else ""}">'
                f'<div class="count">{total}</div><div><b>{title}</b><small>{detail}</small></div>'
                f'<div class="method">{method}</div></div>', unsafe_allow_html=True)
    view_col, legend = st.columns([1, 1], vertical_alignment="center")
    view = view_col.radio("整段视图", ["录音波形", "时频谱", "候选评分"], horizontal=True,
                          key="overview_view_" + run_key, label_visibility="collapsed")
    if show:
        legend.caption(f"标注对照 ±50 ms　·　命中 {counts['命中']}　误报 {counts['误报']}　漏检 {counts['漏检']}")
    else:
        legend.caption("拖动选区可放大，双击图表复位。")
    times = sorted(result["predicted_times"])
    if view == "时频谱":
        chart(spectrum(y, rate, 0, hits=times, truth=truth), "full_spec_" + run_key)
        st.caption("青色实线为报警位置。长录音按时间抽帧显示。")
    else:
        scored = view == "候选评分"
        fig = waveform(y, rate, times, truth, raw["candidates"] if scored else None, threshold)
        if hits:
            # The same chronological numbers are used on the plot and in the player.
            amplitude = max(float(np.max(np.abs(y))), .0001)
            fig.add_scatter(x=times, y=[amplitude * 1.18] * len(times), row=1, col=1,
                            mode="markers+text" if total <= 24 else "markers",
                            text=[str(i+1) for i in range(total)], textposition="middle center",
                            textfont=dict(color="white", size=11), marker=dict(color="#BE502E",
                            size=21 if total <= 24 else 8), hovertemplate="位置 %{text} · %{x:.5f} 秒<extra></extra>")
            fig.update_yaxes(range=[-1.15*amplitude, 1.45*amplitude], row=1, col=1)
        chart(fig, "wave_" + run_key)
        if scored:
            highest = max((p["score"] for p in raw["candidates"]), default=None)
            top = f"{highest:.4f}" if highest is not None else "—"
            st.caption(f"最高分 {top} · 阈值 {threshold:.4f} · 灰点低于阈值，得分不代表概率。")


@st.fragment
def review(state, hits, truth, run_key, raw, threshold):
    y, rate = state["y"], state["rate"]
    candidates = raw["candidates"]
    main = run_key.startswith("single_")
    st.subheader("试听与判定依据" if main else "局部复核")
    widget_key = "point_" + run_key
    predicted = {p["time_s"] for p in hits}
    numbers = {t: i for i, t in enumerate(sorted(predicted), 1)}
    lookup = {p["time_s"]: p for p in candidates}
    left, right = st.columns([1, 2.1], gap="medium")
    with left:
        modes = []
        if hits or truth:
            modes.append("报警与标注" if truth else "报警点")
        if candidates:
            modes.append("全部候选")
        modes.append("自由试听")
        mode_bar = st.container(key="review_modes") if main else st
        mode = mode_bar.radio("复核范围", modes, horizontal=True, key="scope_" + run_key,
                              label_visibility="collapsed") if len(modes) > 1 else modes[0]
        choices = sorted((set(lookup) if mode == "全部候选" else predicted).union(truth))
        def label(t):
            kind = "报警点" if t in predicted else "候选点"
            if t in truth:
                kind = "报警与标注重合" if t in predicted else "标注点"
            prefix = f"{numbers[t]:02d}　" if main and t in predicted else ""
            return f"{prefix}{t:.5f} 秒  ·  {kind}"
        if mode == "自由试听":
            point = st.slider("试听位置（秒）", .001, (len(y)-1)/rate,
                              len(y)/(2*rate), step=.001, format="%.3f", key="listen_" + run_key)
        else:
            if st.session_state.get(widget_key) not in choices:
                preferred = (min(hits, key=lambda p: p["time_s"]) if main and hits else
                             max(hits or candidates, key=lambda p: p["score"], default=None))
                st.session_state[widget_key] = (preferred["time_s"] if preferred and
                                                preferred["time_s"] in choices else choices[0])
            if main and mode == "报警点" and 1 <= len(choices) <= 4:
                with st.container(key="review_times"):
                    point = st.radio("复听位置", choices, horizontal=True, key=widget_key,
                                     format_func=lambda t: f"{numbers[t]:02d} · {t:.3f} 秒",
                                     label_visibility="collapsed")
            else:
                point = st.selectbox("复核位置", choices, format_func=label, key=widget_key,
                                     label_visibility="collapsed")
            if point not in predicted and point not in truth:
                st.caption("此候选未达到阈值，仅供复听。")
        seconds = st.select_slider("两侧试听范围（秒）", [.25, .5, 1., 2., 3.], value=1.,
                                   key="seconds_" + run_key)
        index = min(len(y)-1, max(1, round(point * rate)))
        start, end = max(0, index - round(seconds * rate)), min(len(y), index + round(seconds * rate))
        st.audio(clip_bytes(state, start, end), format="audio/wav")
        st.caption(f"{start/rate:.3f} – {end/rate:.3f} 秒 · 原音频采样点 {index:,}")
        panel = details("分开试听两侧", "sides_" + run_key)
        if panel is not None:
            with panel:
                st.caption("前段")
                st.audio(clip_bytes(state, start, index), format="audio/wav")
                st.caption("后段")
                st.audio(clip_bytes(state, index, end), format="audio/wav")
    with right:
        views, scale = st.columns([2, 1])
        view_bar = views.container(key="review_modes_chart") if main else views
        view = view_bar.radio("局部视图", ["接缝波形", "局部频谱"], horizontal=True,
                              key="detail_view_" + run_key, label_visibility="collapsed")
        if view == "接缝波形":
            width_ms = scale.selectbox("波形两侧范围", [2, 5, 10, 25, 50, 100], index=2,
                                       format_func=lambda v: f"± {v} ms", key="width_" + run_key,
                                       label_visibility="collapsed")
            ms = round(width_ms * .001 * rate)
            lo, hi = max(0, index - ms), min(len(y), index + ms)
            detail = waveform(y[lo:hi], rate, predicted, truth, offset=lo)
            if point not in predicted and point not in truth:
                detail.add_vline(x=point, line_color="#67778E", line_dash="dot")
            chart(detail, "detail_" + run_key)
        else:
            chart(spectrum(y[start:end], rate, start, point), "spectrum_" + run_key)
    if hits:
        table_key = f"jump_{run_key}_{threshold}"
        def jump():
            selected = st.session_state[table_key]["selection"]["rows"]
            if selected:
                st.session_state[widget_key] = hits[selected[0]]["time_s"]
                st.session_state["scope_" + run_key] = modes[0]
        panel = details(f"全部报警位置 · {len(hits)} 处", "alerts_" + run_key)
        if panel is not None:
            with panel:
                st.caption("选中一行切换复听位置。采样编号以分析采样率计算。")
                entries = [{"位置（秒）": p["time_s"], "分析采样点": p.get("sample"),
                            "得分": round(p["score"], 4), "高出阈值": round(p["score"]-threshold, 4),
                            **({"主要正向贡献": reasons(p) or "—"} if "contributions" in p else {})}
                           for p in hits]
                st.dataframe(pd.DataFrame(entries), key=table_key, on_select=jump, selection_mode="single-row",
                             hide_index=True, width="stretch", height=min(245, 40+36*len(entries)))
    if point in lookup:
        p = lookup[point]
        if "contributions" in p:
            evidence(p, threshold, raw["bias"], main=main)
            return
        fields = {"score": "异常分数", "highpass_ratio": "高频断裂比", "lpc_ratio": "双向 LPC 残差比",
                  "multiscale_isolation": "多尺度孤立度", "jump_ratio": "波形跳变比",
                  "difference_ratio": "高阶差分比", "energy_fraction": "局部能量占比",
                  "novelty": "声学特征差异", "snr_change_db": "信噪比变化 (dB)",
                  "c50_change_db": "C50 变化 (dB)"}
        if "review_region_s" in p:
            lo, hi = p["review_region_s"]
            st.caption(f"建议复核 {lo:.2f}～{hi:.2f} 秒 · 区间为试听参考范围。")
        if "joint_score" in p:
            fields = {"g4_score": "G4 原始分数", "multiscale_isolation": "多尺度孤立度",
                      "energy_fraction": "G5 能量占比", "joint_score": "联合分数"}
            if not p["residual_match"]:
                st.caption("附近没有独立的 G5 残差候选，本处仅使用 G4。")
        metrics([(title, f"{p[k]:.4f}") for k, title in fields.items() if p.get(k) is not None][:4])


def display_results(state, selected, truth, show, compare, overview):
    overrides = state["overrides"] if compare else state["single_overrides"]
    y, rate, key = state["y"], state["rate"], state["key"]
    results, summary = {}, []
    tolerance = .05
    if compare and show:
        tolerance = st.select_slider("匹配容差（毫秒）", [20, 50, 100, 200, 500, 1000],
                                     value=500 if any(s in MODELS for s in selected) else 50) / 1000
    for scheme in selected:
        raw = state["runs"][scheme]
        threshold = overrides.get(scheme, raw["threshold"])
        hits = [dict(p) for p in raw["candidates"] if p["score"] >= threshold]
        times = [p["time_s"] for p in hits]
        results[scheme] = dict(threshold=threshold, predicted_times=times, peaks=hits)
        item = {"方案": scheme, "方法": NAMES[scheme], "整段判断": "建议复核" if hits else "未检出",
                "疑似点数": len(times),
                "阈值": f"{threshold:.7g}", "参数": "手动" if scheme in overrides else raw["origin"],
                "预测位置（秒）": "、".join(f"{t:.5f}" for t in times[:6]) + (" …" if len(times) > 6 else "") or "未检出"}
        if show:
            matches = match_points(truth, times, tolerance)
            item.update({"命中": len(matches), "误报": len(times)-len(matches), "漏检": len(truth)-len(matches)})
        summary.append(item)
    if compare:
        if "J" in results:
            from features_j import nearest
            for s, radius in (("H", .25), ("I", .5)):
                if s in results:
                    lookup = nearest(state["runs"][s]["candidates"], radius)
                    for p in results["J"]["peaks"]:
                        q = lookup(p["time_s"])
                        p.setdefault("context", {})[s] = q["score"] if q else None
        with overview:
            chart(timeline(y, rate, results, truth), "timeline_" + key)
            st.caption("每行对应一种方案，红线标出报警位置。各方案的得分不能直接比较。")
        st.subheader("方案对比结果")
        table = pd.DataFrame(summary)
        st.dataframe(table.drop(columns=["参数", "阈值"]), hide_index=True, width="stretch")
        if show:
            st.caption(f"蓝色为标注位置，按 ±{tolerance*1000:g} ms 一对一匹配。")
        with st.expander("各方案的判定阈值"):
            st.dataframe(table[["方案", "方法", "阈值", "参数"]], hide_index=True, width="stretch")
        if st.session_state.get("focus") not in results:
            st.session_state.focus = next(iter(results))
        focus = st.selectbox("逐项复核", list(results), key="focus", format_func=lambda s: f"{s} · {NAMES[s]}")
    else:
        focus = selected[0]
    raw, result = state["runs"][focus], results[focus]
    threshold = result["threshold"]
    run_key = ("compare_" if compare else "single_") + focus + key
    if compare:
        st.caption(f"{len(result['peaks'])} 处报警　·　分析采样率 {raw['rate']:,} Hz　·　"
                   f"最小间隔 {1000*raw['merge_s']:g} ms　·　当前阈值 {threshold:.4f}")
        with st.expander("调整当前方案的阈值"):
            controls, info = st.columns([1, 2])
            with controls.form("adjust_" + run_key):
                value = st.number_input("检测阈值", min_value=None if focus == UNIFIED else 0.,
                                        value=float(threshold), step=.01, format="%.8f",
                                        key=f"adjust_value_{run_key}_{threshold}")
                if st.form_submit_button("应用阈值"):
                    if value is None or not np.isfinite(value):
                        st.error("请输入有限数值。")
                    elif round(value, 8) != round(threshold, 8):
                        # Preserve the calibrated float when the displayed value is unchanged.
                        overrides[focus] = value
                        st.rerun()
            if focus in overrides and controls.button("恢复原阈值", key="reset_" + run_key):
                del overrides[focus]
                st.rerun()
            info.caption(f"{raw['origin']}阈值 {raw['threshold']:.7g}。仅对当前录音的方案对比生效。")
        if focus in MODELS:
            st.info("H 标记语音特征变化，I 标记声学环境变化。正常发音、移动或噪声也可能触发提示。"
                    "竖线表示可疑区域中心，分数不是篡改概率。")
        if focus == "J":
            with st.expander("J 的判定依据与相邻候选"):
                st.caption("J 默认判定线为 1，表示达到 G4 或联合判据。分数可以超过 1。H、I 仅作复核参考。")
                if result["peaks"]:
                    st.dataframe(pd.DataFrame([{"位置（秒）": p["time_s"],
                        "主要依据": "G4" if p["branch"] == "step" else "联合复核",
                        **{f"{s} 附近候选分数": v for s, v in p.get("context", {}).items()}}
                        for p in result["peaks"]]), hide_index=True, width="stretch")
        chart(waveform(y, rate, result["predicted_times"], truth, raw["candidates"], threshold,
                       curve=raw.get("curve")), "wave_" + run_key)
    else:
        with overview:
            main_overview(y, rate, result, raw, focus, truth, show, summary[0], run_key, focus in overrides)
    with st.container(border=True):
        review(state, result["peaks"], truth, run_key, raw, threshold)
    if not compare and focus == UNIFIED:
        panel = details("环境变化提示 · 候选位置的 C50", "c50_" + run_key)
        if panel is not None:
            with panel:
                st.caption(f"C50 有效候选 {raw['c50_available_count']} / {len(raw['candidates'])}。"
                           "按变化量降序排列，缺失项已略过。环境变化仅供复核。")
                contexts = [{"时间（秒）": p["time_s"], "C50 变化 (dB)": p["c50_change_db"],
                             "达到检测阈值": "是" if p["score"] >= threshold else "否"}
                            for p in raw["candidates"] if p["c50_change_db"] is not None]
                if contexts:
                    st.dataframe(pd.DataFrame(contexts).sort_values("C50 变化 (dB)", ascending=False),
                                 hide_index=True, width="stretch")
                else:
                    st.caption("当前没有可用的 C50 估计。")
    elif not compare and focus == "G4":
        hints = raw["environment_hints"]
        panel = details(f"环境变化提示 · {len(hints)} 处", "environment_" + run_key)
        if panel is not None:
            with panel:
                st.caption("环境变化可能来自背景噪声或自然声响，不计入剪接点。")
                if hints:
                    st.dataframe(pd.DataFrame(hints).rename(columns=dict(
                        time_s="时间（秒）", sample="采样点", score="变化分数", window_ms="窗口（毫秒）")),
                        hide_index=True, width="stretch")


def detector(compare=False):
    if compare:
        controls, workspace = st.columns([1, 2.15], gap="medium")
        left = controls.container(border=True, key="settings")
        right = workspace.container(border=True)
    else:
        left = st.container(border=True, key="main_controls")
        right = st.container(border=True, key="main_overview")
    with left:
        if compare:
            st.subheader("选择录音")
            selection = source()
        else:
            audio_col, method_col, options_col, action_col = st.columns(
                [4.4, 1.85, 1.05, 1.35], gap="small", vertical_alignment="center")
            with audio_col:
                selection = source(compact=True)
        if selection is None:
            with right:
                if compare:
                    st.subheader("等待上传")
                    st.write("选择录音后，可先试听并查看波形，再开始检测。")
                else:
                    st.markdown('<div class="empty-audio"><b>选择一段录音开始检测</b>'
                                '<p>上传后可查看整段波形、试听音频，并检查可疑剪接位置。</p>'
                                '<p>Unified V2 需要至少 2 秒有效音频。</p></div>', unsafe_allow_html=True)
            return
        name, data, row, key = selection
        model, problem = None, ""
        try:
            needed = ("torch", "transformers", "pyannote", "brouhaha", "sklearn")
            absent = [p for p in needed if find_spec(p) is None]
            if absent:
                problem = "缺少 " + "、".join(absent) + "，请切换到 asr2-hi 环境。"
            else:
                version = fingerprint(UNIFIED)
                if st.session_state.get("model_version") != version:
                    st.session_state.model_info = unified_model()
                    st.session_state.model_version = version
                model, digest = st.session_state.model_info
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            problem = str(exc)
        if problem:
            st.warning(f"Unified V2 暂不可用 · {problem}")
        if compare:
            available = []
            for s in NAMES:
                if s == UNIFIED:
                    if model:
                        available.append(s)
                elif s in MODELS:
                    packages = ("torch", "transformers") if s == "H" else ("torch", "pyannote", "brouhaha")
                    if all(find_spec(pkg) is not None for pkg in packages):
                        available.append(s)
                elif s in G_SCANS or all(p.is_file() for p in assets(s)):
                    available.append(s)
            missing = [s for s in NAMES if s not in available]
            if missing:
                st.warning("缺少依赖或模型，暂不可用：" + "、".join(missing))
            st.subheader("选择方案")
            def choose_schemes(values):
                st.session_state["schemes"] = list(values)
            if "schemes" not in st.session_state:
                choose_schemes([s for s in (UNIFIED, "J", "G4") if s in available])
            elif any(s not in available for s in st.session_state["schemes"]):
                choose_schemes([s for s in st.session_state["schemes"] if s in available])
            selected = st.multiselect("检测方案", available, key="schemes",
                                      label_visibility="collapsed", placeholder="选择要比较的方案",
                                      format_func=lambda s: s)
            all_col, clear_col = st.columns(2)
            all_col.button("全选", on_click=choose_schemes, args=(available,), width="stretch")
            clear_col.button("清空", on_click=choose_schemes, args=([],), width="stretch")
            with st.expander("方法与运行要求"):
                for s in available:
                    st.markdown(f"**{s}**　{NAMES[s]}")
                st.caption("G 系列和 J 保留原采样率，其余方案使用 16 kHz 副本。H、I 和 Unified V2 "
                           "首次使用可能下载权重。Brouhaha 需要 Hugging Face 登录和授权。")
        else:
            options = ([UNIFIED] if model else []) + (["J"] if all(p.is_file() for p in assets("J")) else []) + ["G4"]
            primary = method_col.selectbox("检测方法", options, key="primary", label_visibility="collapsed",
                                   format_func=lambda s: {UNIFIED: "Unified V2 · 综合检测",
                                                          "J": "J · 联合复核", "G4": "G4 · 波形检测"}[s])
            selected = [primary]
            if primary == UNIFIED:
                default = model["threshold"]
            elif primary == "J":
                default = 1.
            else:
                default, _, _ = native_settings("G4")
            previous = st.session_state.get("recording", {})
            saved = previous.get("single_overrides", {}) if previous.get("key") == key else {}
            control = primary + key + (digest if primary == UNIFIED else "")
            manual_key, threshold_key = "manual_" + control, "threshold_" + control
            with options_col.popover("设置", width="stretch"):
                st.markdown("#### 检测设置")
                show = row is not None and st.toggle("显示真实标注", key="show_truth",
                                                     help="仅供示例对照，标注不参与检测。")
                st.caption(NAMES[primary] + (" · 16 kHz，至少 2 秒有效录音" if primary == UNIFIED else " · 原采样率"))
                if manual_key not in st.session_state:
                    st.session_state[manual_key] = primary in saved and previous.get("control") == control
                manual = st.toggle("手动调整阈值", key=manual_key,
                                   help="降低阈值会显示更多候选点。关闭后恢复模型阈值。")
                threshold = default
                if manual:
                    if threshold_key not in st.session_state:
                        st.session_state[threshold_key] = float(saved.get(primary, default))
                    threshold = st.number_input("检测阈值", min_value=None if primary == UNIFIED else 0.,
                                                max_value=1. if primary == "G4" else None,
                                                step=.01, format="%.8f", key=threshold_key)
                    if threshold is None or not np.isfinite(threshold):
                        st.error("请输入有效的检测阈值。")
                        st.stop()
                st.caption(f"默认阈值 {default:.5f} · 分数不代表概率")
        if compare:
            show = row is not None and st.toggle("显示真实标注", key="show_truth",
                                                 help="仅供示例对照，标注不参与检测。")
            go = st.button(f"对比所选方案（{len(selected)}）", type="primary", width="stretch", disabled=not selected)
        else:
            go = action_col.button("开始检测", type="primary", width="stretch")
    with right:
        state = st.session_state.get("recording")
        if state is None or state["key"] != key:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / ("input" + Path(name).suffix.lower())
                path.write_bytes(data)
                try:
                    y, rate, channel = read_audio(path)
                except FileNotFoundError:
                    st.error("当前环境找不到 FFmpeg，请安装 FFmpeg 或上传 PCM WAV 文件。")
                    return
            if len(y) < rate / 2 or not 8000 <= rate <= 192000 or not np.isfinite(y).all():
                st.error("请使用至少 0.5 秒、采样率为 8–192 kHz 的有效录音。")
                return
            discard_recording()
            state = dict(key=key, y=y, rate=rate, channel=channel, wav=wav_bytes(y, rate))
            st.session_state.recording = state
        y, rate = state["y"], state["rate"]
        header = (f'<div class="audio-head"><b>{escape(name)}</b><span>{len(y)/rate:.2f} 秒　·　'
                  f'{rate:,} Hz　·　第 {state["channel"]+1} 声道</span></div>')
        if compare:
            st.markdown(header, unsafe_allow_html=True)
        else:
            metadata, player = st.columns([1.1, 1], vertical_alignment="center")
            metadata.markdown(header, unsafe_allow_html=True)
        if row is not None:
            if "example_version" in row:
                state["example_version"] = row["example_version"]
            if "pcm_hash" not in state:
                pcm = np.rint(y * 32768).astype("<i2").tobytes()
                state["pcm_hash"] = hashlib.sha256(pcm).hexdigest()
            if rate != 16000 or state["pcm_hash"] != row["pcm_sha256"]:
                st.warning("示例音频与测试清单不一致，已关闭真实位置对照。")
                show = False
        if compare:
            st.audio(state["wav"], format="audio/wav")
        else:
            player.audio(state["wav"], format="audio/wav")
        runs = state.setdefault("runs", {})
        errors = state.setdefault("errors", {})
        overrides = state.setdefault("overrides", {})
        single_overrides = state.setdefault("single_overrides", {})
        for s in selected:
            if s in runs and runs[s]["version"] != fingerprint(s):
                del runs[s]
                overrides.pop(s, None)
                single_overrides.pop(s, None)
        if not compare:
            state["control"] = control
            if manual:
                single_overrides[primary] = threshold
            else:
                single_overrides.pop(primary, None)
            if go:
                state["single_requested"] = primary
        if "job" in state and state["job"].future.done():
            state.pop("job").finish(runs, errors)
        pending = [s for s in selected if s not in runs]
        if pending and go and "job" not in state:
            for s in pending:
                errors.pop(s, None)
            state["job"] = DetectionJob(y, rate, pending, runs)
        if "job" in state:
            if go and set(pending).difference(state["job"].schemes):
                st.caption("已有检测在后台执行，完成后可再检测新选择的方案。")
            monitor(key)
        ready = [s for s in selected if s in runs]
        for s in selected:
            if s in errors:
                st.error(f"{s} 检测失败 · {errors[s]}。修复后点击检测按钮重试。")
                if s == UNIFIED:
                    st.caption("请检查录音时长、模型缓存和 Brouhaha 授权。也可手动选择 J 或 G4。")
        waiting = [s for s in selected if s not in runs and s not in errors]
        if waiting and compare and ready and "job" not in state:
            st.caption("尚未完成：" + "、".join(waiting) + "。点击检测按钮后只计算缺少的方案。")
        truth = json.loads(row["splice_times"]) if show else []
        if not ready or (not compare and state.get("single_requested") != primary):
            if not compare and "job" not in state:
                st.caption("录音预览　·　尚未完成检测" if errors.get(primary) else "录音预览　·　点击「开始检测」查看可疑位置")
            chart(waveform(y, rate, [], truth), "preview_" + key)
            if compare and "job" not in state:
                st.caption("选择一种或多种方案，点击检测按钮查看结果。")
            return
    display_results(state, ready, truth, show, compare, right)


@st.cache_data(max_entries=100, show_spinner=False)
def read_experiment(path, tolerance, reference, version):
    records = json.loads(path.read_text(encoding="utf-8-sig"))["records"]
    if not isinstance(records, list) or not records:
        raise ValueError("没有有效的测试记录")
    actual = {}
    complete = 0
    for record in records:
        sid = record["sample_id"]
        if not isinstance(sid, str) or not sid or sid in actual:
            raise ValueError("样本编号缺失或重复")
        duration = record["duration_s"]
        truth, pred = record["truth_times"], record["predicted_times"]
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"{sid} 的录音时长无效")
        for times in (truth, pred):
            if not isinstance(times, list) or not all(0 <= t <= duration for t in times):
                raise ValueError(f"{sid} 的时间点无效")
        actual[sid] = truth
        record["matches"] = match_points(truth, pred, tolerance)
        complete += int(bool(truth) and len(truth) == len(pred) == len(record["matches"]))
    if reference is not None and actual != reference:
        raise ValueError("测试样本或标注与参考清单不一致")
    tp = sum(bool(r["truth_times"]) and bool(r["predicted_times"]) for r in records)
    actual_count = sum(bool(r["truth_times"]) for r in records)
    positive_count = sum(bool(r["predicted_times"]) for r in records)
    return actual, dict(complete=complete, file_f1=2*tp/max(1, actual_count+positive_count),
                        file_recall=tp/max(1, actual_count), **summarize(records))


def keep_tolerance():
    if st.session_state.tolerance_ms is None:
        st.session_state.tolerance_ms = st.session_state.get("last_tolerance", 50)


def comparison():
    selector, measure = st.columns([2, 1], gap="medium")
    if st.session_state.get("tolerance_ms") is None:
        st.session_state.tolerance_ms = st.session_state.get("last_tolerance", 50)
    tol = selector.segmented_control("匹配容差（毫秒）", [20, 50, 100, 200, 500, 1000],
                                     selection_mode="single", key="tolerance_ms", on_change=keep_tolerance)
    tol = tol or st.session_state.get("last_tolerance", 50)
    st.session_state.last_tolerance = tol
    rows, missing = [], []
    expected = split_rows()
    reference = {k: json.loads(v["splice_times"]) for k, v in expected.items()} or None
    for scheme in NAMES:
        if scheme == UNIFIED:
            continue  # Development folds are displayed separately below.
        folder = "detection" if scheme in ("A", "B", "C", "D", "E") else scheme.lower()
        path = RESULTS / f"{folder}_test_v1" / f"{scheme}_test.json"
        if not path.is_file():
            missing.append(scheme)
            continue
        try:
            actual, summary = read_experiment(path, tol / 1000, reference, path.stat().st_mtime_ns)
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            st.warning(f"已跳过 {path.name} · {exc}")
            continue
        if reference is None:
            reference = actual
        rows.append(dict(scheme=scheme, **summary))
    if missing:
        st.caption("暂无测试结果的方案：" + "、".join(missing))
    if not rows:
        st.info("尚无可比较的测试结果。")
        return
    n = sum(bool(v) for v in reference.values())
    st.caption(f"{len(rows)} 种方案 · {len(reference)} 条录音 · {sum(map(len, reference.values()))} 个真实剪接点。按保存的预测重新匹配，阈值保持不变。")
    labels = {"整段 F1": "file_f1", "整段召回率": "file_recall", "整段准确率": "file_accuracy",
              "定位 F1": "point_f1", "精确率": "point_precision", "召回率": "point_recall"}
    metric = labels[measure.selectbox("排序指标", list(labels), key="rank_metric")]
    with st.container(border=True):
        chart(ranking(rows, metric), "ranking")
    def percent(x):
        return "—" if x is None else f"{x:.2%}"
    table = pd.DataFrame([{"方案": r["scheme"], "整段 F1": percent(r["file_f1"]),
                           "整段召回率": percent(r["file_recall"]),
                           "命中": r["point_tp"], "误报": r["point_fp"], "漏检": r["point_fn"],
                           "精确率": percent(r["point_precision"]), "召回率": percent(r["point_recall"]),
                           "F1": percent(r["point_f1"]), "完整定位": f"{r['complete']}/{n}",
                           "MAE (ms)": "—" if r["matched_point_mae_s"] is None else f"{r['matched_point_mae_s']*1000:.2f}",
                           "整段准确率": percent(r["file_accuracy"]), "整段误报率": percent(r["negative_file_fpr"])}
                          for r in rows])
    st.subheader("指标明细")
    kind = st.radio("统计层级", ["整段录音", "剪接位置"], horizontal=True, label_visibility="collapsed")
    if kind == "整段录音":
        table = table[["方案", "整段准确率", "整段召回率", "整段 F1", "整段误报率"]]
    else:
        table = table[["方案", "命中", "误报", "漏检", "精确率", "召回率", "F1", "完整定位", "MAE (ms)"]]
        st.caption("完整定位要求所有接缝均命中且无额外预测。MAE 只统计已命中的位置。")
    st.dataframe(table, hide_index=True, width="stretch", height=395)


def development():
    path = RESULTS / "unified_v2/summary.csv"
    if not path.is_file():
        st.info("尚未找到 unified_v2/summary.csv。")
        return
    frame = pd.read_csv(path, dtype={"speaker": str})
    names = {"J": "J · 固定基线", "wave": "波形", "wave_c50": "波形 + C50",
             "unified": "Unified V2"}
    st.caption("按说话人留出评估 · 匹配容差 ±50 ms · J 使用固定参数，主页面使用全部开发录音重新拟合的模型。")
    group = st.radio("查看分组", list(frame["speaker"].unique()), horizontal=True,
                     format_func=lambda x: "全部说话人" if x == "all" else f"说话人 {x}")
    part = frame[frame["speaker"] == group].set_index("variant")
    if not part.index.is_unique or not set(names).issubset(part.index):
        st.warning("当前分组的实验记录不完整或存在重复。")
        return
    u = part.loc["unified"]
    metrics([("录音 F1", f"{u.f1:.1%}"), ("正常录音误报率", f"{u.fpr:.1%}"),
             ("位置命中录音", f"{int(u.supported_files)} / {int(u.tp+u.fn)}"),
             ("仅异位报警", f"{int(u.wrong_location_only)} 条")])
    left, right = st.columns([1.45, 1])
    with left.container(border=True):
        options = {"录音 F1": "f1", "平衡准确率": "balanced_accuracy", "定位 F1": "point_f1"}
        metric = options[st.radio("对比指标", list(options), horizontal=True)]
        fig = ranking([{"scheme": label, metric: part.loc[k, metric]} for k, label in names.items()], metric)
        chart(fig.update_layout(height=212), "dev_ranking")
    with right.container(border=True):
        st.markdown("#### Unified V2 录音混淆矩阵")
        st.table(pd.DataFrame({"实际类别": ["剪接录音", "原始录音"],
                               "报警": [int(u.tp), int(u.fp)], "未报警": [int(u.fn), int(u.tn)]}).set_index("实际类别"))
        st.caption(f"普通原录音误报 {int(u.normal_fp)} 条，含自然突变的原录音误报 {int(u.natural_fp)} 条。")
    table = part.loc[list(names)].rename(index=names)
    columns = {"accuracy": "准确率", "precision": "精确率", "recall": "召回率", "f1": "录音 F1",
               "fpr": "误报率", "supported_files": "位置命中录音", "wrong_location_only": "仅异位报警",
               "point_tp": "命中点", "point_fp": "误报点", "point_fn": "漏检点", "point_f1": "定位 F1"}
    table = table[list(columns)].copy()
    for k in ("accuracy", "precision", "recall", "f1", "fpr", "point_f1"):
        table[k] = table[k].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
    st.subheader("特征组合对比")
    kind = st.radio("统计层级", ["整段录音", "剪接位置"], horizontal=True, label_visibility="collapsed",
                    key="dev_level")
    if kind == "整段录音":
        table = table[["accuracy", "precision", "recall", "f1", "fpr"]]
    else:
        table = table[["supported_files", "wrong_location_only", "point_tp", "point_fp", "point_fn", "point_f1"]]
        st.caption("仅异位报警指剪接录音有报警，但所有报警均未命中。")
    st.dataframe(table.rename(columns=columns).rename_axis("特征组合"), width="stretch")
    stats = RESULTS / "feature_analysis_v1/feature_stats.csv"
    if stats.is_file():
        panel = details("特征有效性 · J 候选点分析", "feature_details")
        if panel is not None:
            with panel:
                st.caption("使用全部 54 条开发录音的旧候选缓存。AUC 反映原始特征的排序方向，"
                           "低于 0.5 可能表示反向关系。H、I 仅统计存在邻近峰的位置。")
                f = pd.read_csv(stats)
                f = f[f["scope"] == "all"].copy()
                labels = {**LABELS, "H_score": "附近 WavLM 峰值", "I_c50_change_db": "附近 C50 变化",
                          "energy_fraction": "G5 匹配峰能量占比"}
                f = f[f["feature"].isin(labels)]
                f["feature"] = f["feature"].map(labels)
                cols = {"feature": "特征", "positive_n": "近剪接点", "negative_n": "对照点",
                        "auc_higher_is_positive": "AUC", "within_source_mean_auc": "同源平均 AUC"}
                st.dataframe(f[list(cols)].rename(columns=cols).round(3), hide_index=True, width="stretch")


# Streamlit removes widget state when its page isn't rendered. Retain the
# controls across navigation, keeping uploaded bytes separate from the widget.
for widget in ("source_mode", "example_id", "show_truth", "schemes", "focus", "tolerance_ms", "rank_metric", "primary"):
    if widget in st.session_state:
        st.session_state[widget] = st.session_state[widget]

brand, navigation = st.columns([1.1, 1.5], vertical_alignment="center")
brand.markdown(BRAND, unsafe_allow_html=True)
page = navigation.radio("页面", ["篡改检测", "方案对比", "实验结果对比"], key="navigation",
                        horizontal=True, label_visibility="collapsed")
st.divider()
try:
    if page == "篡改检测":
        detector()
    elif page == "方案对比":
        detector(compare=True)
    else:
        experiment = st.radio("评估数据", ["原有测试集对比", "Unified V2 · 开发集评估"],
                              horizontal=True, label_visibility="collapsed")
        if experiment == "原有测试集对比":
            comparison()
        else:
            development()
except subprocess.CalledProcessError:
    st.error("FFmpeg 无法解码这段录音，请检查文件是否完整，或尝试上传 WAV。")
except (OSError, RuntimeError, ValueError, KeyError, EOFError) as exc:
    st.error(f"无法完成当前操作，请检查音频或结果文件。{exc}")
