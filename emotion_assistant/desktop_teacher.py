"""Run the released researcher teacher outside the desktop's event loop."""

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import threading
import time

from .paths import ROOT, RUNTIME


MODEL = "cmma_segment_supervised"
SCORE_LABELS = ("negative", "neutral", "positive")
TEACHER_WORKER = ROOT / "scripts" / "desktop_teacher_runtime.py"
_RUNNING_MODEL = threading.Lock()


def _status(state, reason, **extra):
    return {"model": MODEL, "version": MODEL, "status": state, "label": None, "scores": None,
            "used_modalities": [], "reasons": [reason], **extra}


def _runtime():
    runtime = Path(os.environ.get("EMOTION_TEACHER_CACHE", RUNTIME / "chsims-teacher")).resolve()
    default = runtime / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return runtime, Path(os.environ.get("EMOTION_TEACHER_PYTHON", default)).resolve()


def _normalize(result):
    if not isinstance(result, dict) or result.get("model") != MODEL:
        raise ValueError("Unexpected teacher release identity")
    state = result.get("status") or ("ok" if result.get("label") in SCORE_LABELS else "insufficient_evidence")
    if state not in ("ok", "insufficient_evidence", "unavailable", "error"):
        raise ValueError("Unknown teacher status")
    if state == "ok":
        scores = result["scores"]
        if (not isinstance(scores, dict) or set(scores) != set(SCORE_LABELS)
                or not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in scores.values())
                or not math.isclose(sum(scores.values()), 1., abs_tol=1e-6)
                or max(SCORE_LABELS, key=scores.__getitem__) != result.get("label")):
            raise ValueError("Invalid teacher probabilities or label")
    else:
        result = {**result, "label": None, "scores": None}
    reasons = result.get("reasons", [])
    if isinstance(reasons, str):
        reasons = [reasons]
    used = result.get("used_modalities", result.get("evidence", []))
    return {**result, "used_modalities": used, "version": MODEL, "status": state, "reasons": reasons}


def _run_worker(command, output, cancelled, *, background=False):
    deadline = time.monotonic() + 600
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if background:
        flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    with TemporaryFile() as log:
        with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                              creationflags=flags) as process:
            while process.poll() is None:
                if cancelled() or time.monotonic() >= deadline:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    return _status("error", "已取消研究教师分析。" if cancelled() else "研究教师分析超时。")
                time.sleep(.10)
            if output.is_file():
                return _normalize(json.loads(output.read_text(encoding="utf-8-sig")))
            return _status("unavailable", f"研究教师进程退出，未返回结果（退出码 {process.returncode}）。"
                                       "请核对 CUDA 环境及研究教师的模型与校准文件。")


def analyze_teacher_media(path, *, transcribe=True, cancelled=None, on_status=None, transcript_file=None,
                          background=False, review_mode="baseline"):
    """Analyze raw media with the same frozen teacher; preserve the transcription choice."""
    cancelled = cancelled if cancelled is not None else lambda: False
    if cancelled():
        return _status("error", "已取消研究教师分析。")
    runtime, python = _runtime()
    if not TEACHER_WORKER.is_file() or not python.is_file():
        return _status("unavailable", "研究教师运行环境尚未准备。请按模型说明配置 CUDA Python 和研究缓存。")
    media = Path(path).resolve()
    if not media.is_file():
        return _status("error", "待分析的文件不可读取。")

    if on_status is not None:
        on_status("正在准备研究教师的本地推理。")
    while not _RUNNING_MODEL.acquire(timeout=.15):
        if cancelled():
            return _status("error", "已取消研究教师分析。")
    try:
        if cancelled():
            return _status("error", "已取消研究教师分析。")
        temp = RUNTIME / "tmp"
        temp.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="teacher-result-", dir=temp) as folder:
            output = Path(folder) / "result.json"
            command = [str(python), "-X", "utf8", str(TEACHER_WORKER), "--media", str(media),
                       "--runtime", str(runtime), "--output", str(output)]
            if review_mode != "baseline":
                command.extend(("--review-mode", review_mode))
            if not transcribe:
                command.extend(("--condition", "no_text"))
            elif transcript_file is not None:
                command.extend(("--transcript", str(Path(transcript_file).resolve())))
            return _run_worker(command, output, cancelled, background=background)
    except (OSError, ValueError, KeyError, TypeError):
        return _status("error", "研究教师启动或读取结果失败。请核对本机研究环境。")
    finally:
        _RUNNING_MODEL.release()


def write_live_media(path, clip):
    """Preserve camera timestamps and PCM in a temporary lossless container."""
    import av
    import numpy as np

    packets = []
    with av.open(str(path), mode="w", format="matroska") as target:
        video = None
        if clip.frames:
            height, width = clip.frames[0][1].shape[:2]
            video = target.add_stream("ffv1", rate=4)
            video.width, video.height, video.pix_fmt = width, height, "bgr0"
            video.time_base = video.codec_context.time_base = Fraction(1, 1000)
        audio_stream = target.add_stream("pcm_f32le", rate=16000)
        audio_stream.layout = "mono"
        audio_stream.time_base = Fraction(1, 16000)
        if video is not None:
            for stamp, image in clip.frames:
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pts, frame.time_base = round((stamp - clip.start) * 1000), Fraction(1, 1000)
                packets.extend(video.encode(frame))
            packets.extend(video.encode())
        for offset in range(0, len(clip.samples), 16000):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(clip.samples[None, offset:offset + 16000]),
                                              format="flt", layout="mono")
            frame.pts, frame.time_base, frame.sample_rate = offset, Fraction(1, 16000), 16000
            packets.extend(audio_stream.encode(frame))
        packets.extend(audio_stream.encode())
        for packet in sorted(packets, key=lambda entry: entry.dts * entry.time_base):
            target.mux(packet)


def analyze_teacher_live(clip, *, cancelled=None):
    """Score one buffered utterance and erase its temporary media."""
    cancel = lambda: clip.revoked.is_set() or (cancelled is not None and cancelled())
    if cancel():
        return _status("error", "本段现场证据已清除。")
    try:
        temp = RUNTIME / "tmp"
        temp.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="teacher-live-", dir=temp) as folder:
            path = Path(folder) / "utterance.mkv"
            write_live_media(path, clip)
            mode = os.environ.get("EMOTION_LIVE_TEACHER_REVIEW", "baseline")
            options = {"review_mode": mode} if mode in ("evidence", "targeted") else {}
            return analyze_teacher_media(path, cancelled=cancel, background=True, **options)
    except (OSError, ValueError, RuntimeError):
        return _status("error", "所选发言的声画片段未能准备好。")
