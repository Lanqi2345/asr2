"""Local Streamlit interface. Launch with python -m streamlit run scripts/app.py."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from detection_metrics import match_points, summarize
from run_g import ROOT, read_audio
from ui_charts import ranking, spectrum, timeline, waveform
from ui_detectors import NAMES, G_SCANS, assets, fingerprint, run_selected


RESULTS = ROOT / "results"
TEST = RESULTS / "splits_v1/test.csv"
PLOT = {"displaylogo": False, "scrollZoom": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
st.set_page_config(page_title="听迹 · 音频剪接定位", page_icon="🎙️", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1220px; padding-top:3.3rem; padding-bottom:3rem}
.brand {display:flex;align-items:center;gap:12px;margin-bottom:18px}
.brand strong {font-size:26px;letter-spacing:3px}
.brand span {font-size:14px;opacity:.72;border-left:1px solid #91a4bb;padding-left:14px}
[data-testid="stMetric"] {border:1px solid #91a4bb55;border-radius:12px;padding:12px 16px}
[data-testid="stMetricValue"] {font-size:1.55rem;font-weight:600}
div.stButton button[kind="primary"] {background:#00796f;border-color:#00796f}
.keyline {font-size:13px;margin:5px 0 0}
</style>
<div class="brand"><svg width="42" height="42" viewBox="0 0 42 42">
<rect width="42" height="42" rx="12" fill="#00796f"/>
<path d="M8 19v5m5-10v14m5-20v26m6-20v14m5-17v20m5-13v6"
 stroke="white" stroke-width="2.6" stroke-linecap="round"/></svg>
<strong>听迹</strong><span>音频剪接检测与定位</span></div>
""", unsafe_allow_html=True)


def wav_bytes(y, rate):
    buf = io.BytesIO()
    sf.write(buf, y, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def chart(fig):
    st.plotly_chart(fig, use_container_width=True, config=PLOT)


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def split_rows():
    if not TEST.is_file():
        return {}
    with TEST.open(encoding="utf-8-sig", newline="") as f:
        return {r["sample_id"]: r for r in csv.DictReader(f)}


def source():
    rows = split_rows()
    options = ["示例录音", "上传音频"] if rows else ["上传音频"]
    mode = st.radio("音频来源", options, horizontal=True, label_visibility="collapsed")
    if mode == "上传音频":
        upload = st.file_uploader("选择本地录音", type=["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "wma"])
        if upload is None:
            st.caption("支持 WAV、MP3、M4A、FLAC 等格式。压缩音频必要时调用本机 FFmpeg 解码。")
            st.stop()
        data = upload.getvalue()
        return upload.name, data, None
    labels = {"normal": "正常", "natural_events": "自然突变", "spliced": "人工剪接"}
    ids = sorted(rows, key=lambda sid: (sid != "1-2-M1", sid))
    sid = st.selectbox("从测试集选择录音", ids,
                       format_func=lambda k: f"{k}  ·  {labels[rows[k]['sample_type']]}  {rows[k]['natural_event']}")
    row = rows[sid]
    path = (ROOT / row["file_path"]).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        st.error("示例录音路径无效，请切换到上传音频。")
        st.stop()
    return path.name, path.read_bytes(), row


def review(state, hits, truth, run_key, candidates=None):
    y, rate = state["y"], state["rate"]
    st.subheader("逐点复核")
    points = hits
    if candidates and st.checkbox("同时复核阈值以下的候选点", key="more_" + run_key):
        points = candidates
    choices = sorted(set([p["time_s"] for p in points] + truth))
    if not choices:
        st.info("当前阈值下没有报告疑似剪接点。平滑过渡或重新编码可能削弱波形断裂痕迹。")
        return
    lookup = {p["time_s"]: p for p in points}
    predicted = [p["time_s"] for p in hits]
    def label(t):
        kind = "预测点" if t in predicted else "候选点" if t in lookup else ""
        if t in truth:
            kind = "预测与标注重合" if t in predicted else "标注点"
        return f"{t:.6f} 秒  ·  {kind}"
    a, b = st.columns([2, 1])
    widget_key = "point_" + run_key
    if widget_key in st.session_state and st.session_state[widget_key] not in choices:
        del st.session_state[widget_key]
    point = a.selectbox("选择位置", choices, format_func=label, key=widget_key)
    seconds = b.select_slider("两侧试听范围（秒）", [.25, .5, 1., 2., 3.], value=1.)
    index = round(point * rate)
    start, end = max(0, index - round(seconds * rate)), min(len(y), index + round(seconds * rate))
    st.caption(f"片段 {start/rate:.3f} – {end/rate:.3f} 秒 · 选中采样点 {index:,} · 从 0 开始计数")
    st.audio(wav_bytes(y[start:end], rate), format="audio/wav")
    with st.expander("分别试听左侧和右侧"):
        left, right = st.columns(2)
        left.audio(wav_bytes(y[start:index], rate), format="audio/wav")
        right.audio(wav_bytes(y[index:end], rate), format="audio/wav")
    ms = round(.01 * rate)
    lo, hi = max(0, index - ms), min(len(y), index + ms)
    wave_tab, spec_tab = st.tabs(["接缝波形 · ±10 ms", "局部频谱"])
    with wave_tab:
        chart(waveform(y[lo:hi], rate, predicted, truth, offset=lo))
    with spec_tab:
        chart(spectrum(y[start:end], rate, start, point))
    if point in lookup:
        p = lookup[point]
        fields = {"score": "异常分数", "highpass_ratio": "高频断裂比", "lpc_ratio": "双向 LPC 残差比",
                  "multiscale_isolation": "多尺度孤立度", "jump_ratio": "波形跳变比"}
        metrics([(title, f"{p[k]:.4f}") for k, title in fields.items() if k in p][:4])


def display_results(state, selected, truth, show, name, compare):
    overrides = state["overrides"] if compare else state["single_overrides"]
    y, rate, key = state["y"], state["rate"], state["key"]
    results, summary = {}, []
    for scheme in selected:
        raw = state["runs"][scheme]
        threshold = overrides.get(scheme, raw["threshold"])
        hits = [p for p in raw["candidates"] if p["score"] >= threshold]
        times = [p["time_s"] for p in hits]
        results[scheme] = dict(threshold=threshold, merge_s=raw["merge_s"], sample_rate=raw["rate"],
                               predicted_times=times, peaks=hits, environment_hints=raw["environment_hints"])
        item = {"方案": scheme, "方法": NAMES[scheme], "疑似点数": len(times),
                "阈值": f"{threshold:.7g}", "参数": "手动" if scheme in overrides else raw["origin"],
                "预测位置（秒）": "、".join(f"{t:.5f}" for t in times[:6]) + (" …" if len(times) > 6 else "") or "未检出"}
        if show:
            matches = match_points(truth, times, .05)
            item.update({"命中": len(matches), "误报": len(times)-len(matches), "漏检": len(truth)-len(matches)})
        summary.append(item)
    if compare:
        st.subheader("同一录音 · 定位对比")
        st.caption("每条红色竖线代表一个预测点，可拖动缩放时间轴。各方案分数尺度不同，请比较预测位置和数量。")
        chart(timeline(y, rate, results, truth))
        st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)
        if show:
            st.caption("示例录音按 ±50 ms 一对一匹配。蓝色标注与预测共用时间轴。")
        else:
            st.caption("没有启用真实标注对照。多个方案预测一致也可能是同一处自然突变。")
        st.subheader("单方案详情")
        focus = st.selectbox("查看方案", list(results), format_func=lambda s: f"{s} · {NAMES[s]}")
    else:
        focus = "G4"
        st.subheader("检测结果 · G4")
        points = results[focus]["predicted_times"]
        if points:
            st.write("疑似剪接位置（秒）  " + "、".join(f"{t:.5f}" for t in points))
        if show:
            metrics([(k, summary[0][k]) for k in ("命中", "误报", "漏检")])
            st.caption("按 ±50 ms 一对一匹配，蓝线表示真实标注。")
    raw, result = state["runs"][focus], results[focus]
    threshold = result["threshold"]
    controls, info = st.columns([1, 2])
    run_key = ("compare_" if compare else "single_") + focus + key
    with controls.form("adjust_" + run_key):
        value = st.number_input("检测阈值", min_value=0., value=float(threshold),
                                step=.01, format="%.8f")
        if st.form_submit_button("应用阈值"):
            overrides[focus] = value
            st.rerun()
    if focus in overrides and controls.button("恢复原阈值", key="reset_" + run_key):
        del overrides[focus]
        st.rerun()
    with info:
        metrics([("疑似位置", f"{len(result['peaks'])} 个"), ("分析采样率", f"{raw['rate']:,} Hz"),
                 ("最小间隔", f"{1000*raw['merge_s']:g} ms")])
        st.caption(f"{raw['origin']}阈值 {raw['threshold']:.7g} · 手动调整仅用于本页当前录音。")
        st.caption("红线表示预测位置，蓝色虚线表示已开启的真实标注。灰点低于阈值，横虚线表示当前阈值。")
    chart(waveform(y, rate, result["predicted_times"], truth, raw["candidates"], threshold))
    review(state, result["peaks"], truth, run_key, None if compare else raw["candidates"])
    if result["peaks"]:
        with st.expander("查看全部预测点", expanded=not compare):
            st.dataframe(pd.DataFrame(result["peaks"]).reindex(columns=["time_s", "sample", "score"])
                         .rename(columns=dict(time_s="时间（秒）", sample="分析采样点", score="分数")),
                         hide_index=True, use_container_width=True)
    if not compare:
        hints = raw["environment_hints"]
        with st.expander(f"环境变化提示 · {len(hints)} 处"):
            st.caption("环境变化可能来自背景噪声或自然声响，不计入剪接点。")
            if hints:
                st.dataframe(pd.DataFrame(hints).rename(columns=dict(
                    time_s="时间（秒）", sample="采样点", score="变化分数", window_ms="窗口（毫秒）")),
                    hide_index=True, use_container_width=True)
    report = dict(file=name, audio_sha256=key, duration_s=len(y)/rate, sample_rate=rate,
                  channel_index=state["channel"], schemes=results)
    payload = json.dumps(report, ensure_ascii=False, indent=2, default=lambda x: x.tolist())
    st.download_button("下载所选方案的对比结果 · JSON" if compare else "下载 G4 检测结果 · JSON", payload.encode(),
                       "predictions.json", "application/json")


def detector(compare=False):
    left, right = st.columns([1, 2.35], gap="large")
    with left:
        st.subheader("音频来源")
        name, data, row = source()
        key = hashlib.sha256(data).hexdigest()
        if compare:
            available = []
            for s in NAMES:
                if s in G_SCANS or all(p.is_file() for p in assets(s)):
                    available.append(s)
            missing = [s for s in NAMES if s not in available]
            if missing:
                st.warning("缺少本地模型或参数，暂不可用：" + "、".join(missing))
            def choose_schemes(values):
                st.session_state["schemes"] = list(values)
            if "schemes" not in st.session_state:
                choose_schemes(["G4", "G3"])
            elif any(s not in available for s in st.session_state["schemes"]):
                choose_schemes([s for s in st.session_state["schemes"] if s in available])
            all_col, clear_col = st.columns(2)
            all_col.button("全选", on_click=choose_schemes, args=(available,), use_container_width=True)
            clear_col.button("清空", on_click=choose_schemes, args=([],), use_container_width=True)
            selected = st.multiselect("检测方案", available, key="schemes",
                                      format_func=lambda s: f"{s} · {NAMES[s]}")
            st.caption("A～F 使用 16 kHz 副本，G 系列保留原采样率。长录音或全选会增加耗时。")
        else:
            selected = ["G4"]
            st.caption("G4 · 多尺度孤立度 · 使用原采样率")
        go = st.button(f"检测所选 {len(selected)} 种方案" if compare else "开始检测", type="primary", use_container_width=True,
                       disabled=not selected)
        show = row is not None and st.toggle("显示真实剪接位置", help="仅用于示例对照，标注不参与检测。")
        st.caption("未检出不代表录音一定连续。")
    with right:
        state = st.session_state.get("recording")
        if state is None or state["key"] != key:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / ("input" + Path(name).suffix.lower())
                path.write_bytes(data)
                y, rate, channel = read_audio(path)
            if len(y) < rate / 2 or not 8000 <= rate <= 192000 or not np.isfinite(y).all():
                st.error("请使用至少 0.5 秒、采样率为 8–192 kHz 的有效录音。")
                return
            state = dict(key=key, y=y, rate=rate, channel=channel, wav=wav_bytes(y, rate))
            st.session_state.recording = state
        y, rate = state["y"], state["rate"]
        st.subheader("录音概览")
        st.text(name)
        if row is not None:
            pcm = np.rint(y * 32768).astype("<i2").tobytes()
            if rate != 16000 or hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
                st.warning("示例音频与测试清单不一致，已关闭真实位置对照。")
                show = False
        st.caption(f"{len(y)/rate:.3f} 秒  ·  {rate:,} Hz  ·  分析与播放第 {state['channel']+1} 声道")
        st.audio(state["wav"], format="audio/wav")
        runs = state.setdefault("runs", {})
        overrides = state.setdefault("overrides", {})
        single_overrides = state.setdefault("single_overrides", {})
        for s in selected:
            if s in runs and runs[s]["version"] != fingerprint(s):
                del runs[s]
                overrides.pop(s, None)
                single_overrides.pop(s, None)
        pending = [s for s in selected if s not in runs]
        if pending and (go or (not compare and row is not None)):
            progress = st.progress(0., text="正在检测 " + pending[0])
            for n, (s, result, error) in enumerate(run_selected(y, rate, pending), 1):
                if result is None:
                    st.error(f"{s} 检测失败 · {error}")
                else:
                    runs[s] = dict(result, version=fingerprint(s))
                progress.progress(n / len(pending), text="正在检测 " + pending[n] if n < len(pending) else "检测完成")
            progress.empty()
        ready = [s for s in selected if s in runs]
        waiting = [s for s in selected if s not in runs]
        if waiting and compare:
            st.caption("尚未完成：" + "、".join(waiting) + "。点击检测按钮后只计算缺少的方案。")
        truth = json.loads(row["splice_times"]) if show else []
        if not ready:
            chart(waveform(y, rate, [], truth))
            st.caption("选择一种或多种方案，点击检测按钮查看结果。" if compare else "点击「开始检测」定位疑似剪接点。")
            return
    display_results(state, ready, truth, show, name, compare)


def comparison():
    st.subheader("测试集定位表现")
    tol = st.segmented_control("匹配容差（毫秒）", [20, 50, 100, 200], default=50, selection_mode="single")
    if tol is None:
        return
    rows, missing = [], []
    expected = split_rows()
    reference = {k: json.loads(v["splice_times"]) for k, v in expected.items()} or None
    for scheme in ["A", "B", "C", "D", "E", "F", "G", "G2", "G3", "G4"]:
        folder = "detection" if scheme in ("A", "B", "C", "D", "E") else scheme.lower()
        path = RESULTS / f"{folder}_test_v1" / f"{scheme}_test.json"
        if not path.is_file():
            missing.append(scheme)
            continue
        records = json.loads(path.read_text(encoding="utf-8"))["records"]
        actual = {r["sample_id"]: r["truth_times"] for r in records}
        if reference is None:
            reference = actual
        if not records or len(actual) != len(records) or actual != reference:
            st.warning(f"{scheme} 的测试样本或标签不一致，已排除。")
            continue
        complete = 0
        for r in records:
            truth, pred = r["truth_times"], r["predicted_times"]
            r["matches"] = match_points(truth, pred, tol / 1000)
            complete += int(bool(truth) and len(truth) == len(pred) == len(r["matches"]))
        rows.append(dict(scheme=scheme, complete=complete, **summarize(records)))
    if missing:
        st.warning("未找到测试结果：" + "、".join(missing))
    if not rows:
        st.info("尚无可比较的测试结果。")
        return
    n = sum(bool(v) for v in reference.values())
    st.caption(f"{len(rows)} 种方案 · {len(reference)} 条录音 · {sum(map(len, reference.values()))} 个真实剪接点。按保存的预测重新匹配，阈值保持不变。")
    labels = {"定位 F1": "point_f1", "精确率": "point_precision", "召回率": "point_recall", "整段准确率": "file_accuracy"}
    metric = labels[st.radio("图表指标", list(labels), horizontal=True, label_visibility="collapsed")]
    chart(ranking(rows, metric))
    def percent(x):
        return "—" if x is None else f"{x:.2%}"
    table = pd.DataFrame([{"方案": r["scheme"], "命中": r["point_tp"], "误报": r["point_fp"], "漏检": r["point_fn"],
                           "精确率": percent(r["point_precision"]), "召回率": percent(r["point_recall"]),
                           "F1": percent(r["point_f1"]), "完整定位": f"{r['complete']}/{n}",
                           "MAE (ms)": "—" if r["matched_point_mae_s"] is None else f"{r['matched_point_mae_s']*1000:.2f}",
                           "整段准确率": percent(r["file_accuracy"]), "整段误报率": percent(r["negative_file_fpr"])}
                          for r in rows])
    st.dataframe(table, hide_index=True, use_container_width=True, height=395)
    st.caption("完整定位要求一条剪接录音的所有接缝都命中且无额外预测。MAE 仅统计命中点。不同方案的原始校准目标可能不同。")
    st.download_button("下载对比表 · CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       f"comparison_{tol}ms.csv", "text/csv")


page = st.radio("页面", ["剪接检测", "方案对比", "实验结果对比"], horizontal=True, label_visibility="collapsed")
try:
    if page == "剪接检测":
        detector()
    elif page == "方案对比":
        detector(compare=True)
    else:
        comparison()
except subprocess.CalledProcessError:
    st.error("FFmpeg 无法解码这段录音，请检查文件是否完整，或尝试上传 WAV。")
except (OSError, RuntimeError, ValueError, KeyError, EOFError) as exc:
    st.error(f"无法完成当前操作，请检查音频或结果文件。{exc}")
