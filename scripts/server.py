"""Local HTTP API and static frontend for audio detectors."""
import asyncio
from collections import OrderedDict
import hashlib
from io import BytesIO
import json
import logging
from math import gcd
import mimetypes
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from audio_io import ROOT, AudioLimit, read_audio
from ui_detectors import POOL, UNIFIED, WBD, FUSION, LABELS, run_system

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]"])
ADD_AUDIO = ROOT / "data/external/add2023/extracted/Track2/test/wav"
DEMO = json.loads(Path(__file__).with_name("demo_samples.json").read_text(encoding="utf-8"))
FORMATS = {"wav", "mp3", "m4a", "flac", "ogg", "aac", "opus", "wma"}
MAX_UPLOAD = 200 * 1024**2
MAX_SECONDS = 300
decode_slot = asyncio.Semaphore(1)
tracks = OrderedDict()
log = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def local_request(request: Request, call_next):
    if request.method == "POST" and request.headers.get("x-tingji") != "1":
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def examples():
    # Fixed test-set selection. Only the audio is passed to the detector.
    items = {}
    for row in DEMO["local"]:
        path = (ROOT / row["file_path"]).resolve()
        if path.is_relative_to(ROOT / "data") and path.is_file():
            items[row["sample_id"]] = (path, row)
    # ADD boundaries are seconds from the test annotations, not model predictions.
    for row in DEMO["add"]:
        path = (ADD_AUDIO / row["file"]).resolve()
        if path.is_relative_to(ADD_AUDIO) and path.is_file():
            items[path.stem] = (path, row)
    return items


@app.get("/api/examples")
def list_examples():
    result = []
    for key, (path, row) in examples().items():
        if "boundaries" in row:
            group = "ADD 2023 测试集"
            kind = {0: "正常", 2: "单区域剪接", 4: "双区域剪接"}[len(row["boundaries"])]
            label = f"ADD {key[-5:]} · {kind}"
        else:
            group = "自建测试集"
            kind = {"M1": "中段替换", "M2": "中段插入", "M3": "中段删除", "M4": "后段拼接",
                    "M5": "尾段拼接"}.get(row["method"], "正常")
            if row["natural_event"]:
                kind += " · " + row["natural_event"]
            label = f"{key} · {kind}"
        result.append(dict(id=key, name=path.name, group=group, label=label))
    return result


def decode(path, row=None):
    y, rate, _ = read_audio(path, max_seconds=MAX_SECONDS)
    if not np.isfinite(y).all() or np.std(y) < 1e-7:
        raise HTTPException(422, "录音没有可分析的有效声音。")
    # Keep the original channel and rate for inference. Only preview uses PCM16.
    y = np.ascontiguousarray(y)
    preview = y
    if rate != 16000:
        from scipy.signal import resample_poly
        d = gcd(rate, 16000)
        preview = resample_poly(y, 16000 // d, rate // d)
    buf = BytesIO()
    sf.write(buf, preview, 16000, format="WAV", subtype="PCM_16")
    truth = None
    if row and "boundaries" in row:
        if (hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
                and all(0 < t < len(y) / rate for t in row["boundaries"])):
            truth = row["boundaries"]
    elif row and rate == int(row["sample_rate"]):
        pcm = np.rint(y * 32768).astype("<i2").tobytes()
        if hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"]:
            truth = [int(i) / rate for i in json.loads(row["splice_samples"])]
    return y, rate, buf.getvalue(), truth


@app.post("/api/audio")
async def audio(request: Request, example: str = "", suffix: str = ""):
    try:
        if example:
            item = (await asyncio.to_thread(examples)).get(example)
            if not item:
                raise HTTPException(404, "示例不存在，请刷新页面。")
            async with decode_slot:
                decoded = await asyncio.to_thread(decode, *item)
        else:
            if suffix not in FORMATS:
                raise HTTPException(415, "不支持该格式，请选择 WAV、MP3 等音频。")
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / ("recording." + suffix)
                size = 0
                with path.open("wb") as handle:
                    async for block in request.stream():
                        size += len(block)
                        if size > MAX_UPLOAD:
                            raise HTTPException(413, "音频文件超过 200 MB。")
                        handle.write(block)
                if not size:
                    raise HTTPException(422, "音频文件为空。")
                async with decode_slot:
                    decoded = await asyncio.to_thread(decode, path)
    except AudioLimit as exc:
        raise HTTPException(413, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Audio decoding failed")
        raise HTTPException(422, "无法读取录音，请检查音频格式及 FFmpeg 安装。") from exc
    y, rate, wav, truth = decoded
    key = secrets.token_urlsafe(24)
    tracks[key] = (y, rate, {})
    while len(tracks) > 1 and (len(tracks) > 12 or sum(a.nbytes for a, _, _ in tracks.values()) > 192 * 1024**2):
        tracks.popitem(last=False)
    return Response(wav, media_type="audio/wav", headers={
        "X-Track": key, "X-Truth": json.dumps(truth)
    })


@app.post("/api/detect/{method}")
async def detect(method: Literal["fusion", "unified", "wbd"], request: Request):
    key = request.headers.get("x-track", "")
    if key not in tracks:
        raise HTTPException(410, "录音已释放，请重新载入。")
    tracks.move_to_end(key)
    y, rate, cache = tracks[key]
    scheme = {"fusion":FUSION, "wbd":WBD, "unified":UNIFIED}[method]
    label = LABELS[scheme]
    try:
        # One inference worker keeps the model caches shared and the HTTP loop free.
        return await asyncio.get_running_loop().run_in_executor(
            POOL, lambda: run_system(scheme, y, rate, cache))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        log.exception("%s inference failed", scheme)
        raise HTTPException(500, f"{label}失败，{exc}") from exc


# Windows may map .js to text/plain, which browsers reject for ES modules.
mimetypes.add_type("text/javascript", ".js")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
