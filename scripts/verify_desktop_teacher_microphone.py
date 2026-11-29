"""Verify automatic teacher review through a real microphone with prerecorded speech."""

import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from emotion_assistant.controller import Controller
from emotion_assistant.desktop_teacher import MODEL
from emotion_assistant.file_tracks import media_info
from emotion_assistant.paths import configure_environment
from emotion_assistant.ui import MainWindow
from scripts.chsims_teacher_data import waveform_from_track


def play_reference(args, completed):
    import sounddevice as sd
    import soxr

    try:
        tracks, origin = media_info(args.source, want_video=False)
        pcm = waveform_from_track(args.source, tracks["audio"], origin)[:48000]
        peak = float(np.max(np.abs(pcm), initial=0.))
        if peak <= 0.:
            raise ValueError("No audible reference is available")
        device = sd.query_devices(args.speaker, "output")
        rate = int(device["default_samplerate"])
        fixture = soxr.resample(pcm * (args.peak / peak), 16000, rate)
        silence = np.zeros(round(1.1 * rate), dtype=np.float32)
        recording = np.concatenate((fixture, silence, fixture, silence))
        data = np.tile(recording[:, None], (1, 2))
        with sd.OutputStream(device=args.speaker, samplerate=rate, channels=2, dtype="float32") as stream:
            stream.write(np.ascontiguousarray(data, dtype=np.float32))
        completed["end"] = time.monotonic()
    except (OSError, ValueError, RuntimeError, sd.PortAudioError) as exc:
        completed["error"] = str(exc)


def verify(args):
    configure_environment()
    app = QApplication(sys.argv[:1])
    controller = Controller(":memory:")
    window = MainWindow(controller)
    window.show()
    report = {"camera_requested": False, "microphone_index": args.microphone,
              "playback_device_index": args.speaker, "fixture": args.source.name, "playback_peak": args.peak,
              "observation_count": 0, "observations_during_teacher": 0, "transcripts": [],
              "teacher_events": [], "status": []}
    playback = {"started": False}
    ticks = []
    running = set()
    begin = time.monotonic()

    def elapsed():
        return round(time.monotonic() - begin, 3)

    def on_status(status):
        if "麦克风" in status or "设备" in status or "音频时" in status or "加载" in status:
            report["status"].append(status)
        if "麦克风" in status:
            print(status, flush=True)
        if "麦克风已启动" in status and not playback["started"]:
            playback["started"] = True
            QTimer.singleShot(300, lambda: threading.Thread(target=play_reference, args=(args, playback), daemon=True).start())

    def on_observation(item):
        if item.get("modality") == "audio" and item.get("valid"):
            report["observation_count"] += 1
            if running:
                report["observations_during_teacher"] += 1

    def on_teacher(item):
        segment = item["segment_id"]
        state = item["state"]
        entry = {"segment_id": segment, "state": state, "at_s": elapsed()}
        if state == "running":
            running.add(segment)
        elif state == "finished":
            running.discard(segment)
            current = item.get("result") or {}
            entry.update({field: current.get(field) for field in ("model", "status", "label", "condition", "used_modalities")})
        report["teacher_events"].append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    controller.status_changed.connect(on_status)
    controller.observation_ready.connect(on_observation)
    controller.transcript_ready.connect(lambda item: report["transcripts"].append({
        "segment_id": item.get("segment_id") or item.get("event_id"),
        "has_text": bool(item.get("text")), "at_s": elapsed(),
    }))
    controller.live_teacher_ready.connect(on_teacher)

    def done(reason):
        timer.stop()
        report["ended_because"] = reason
        report["seconds"] = elapsed()
        report["qt_timer_ticks"] = len(ticks)
        report["qt_max_tick_gap_s"] = round(max((b - a for a, b in zip(ticks, ticks[1:])), default=0.), 3)
        report["ui_teacher_segment_ids"] = list(window.live_review._teacher_results)
        successful = [e for e in report["teacher_events"]
                      if e["state"] == "finished" and e.get("model") == MODEL and e.get("status") == "ok"]
        transcript_ids = {item["segment_id"] for item in report["transcripts"] if item["has_text"]}
        report["attached_finished_count"] = sum(e["segment_id"] in transcript_ids & set(report["ui_teacher_segment_ids"])
                                                for e in successful)
        report["passed"] = bool(report["attached_finished_count"] >= 2 and report["observations_during_teacher"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False), flush=True)
        app.quit()

    def poll():
        ticks.append(elapsed())
        if playback.get("error"):
            done("播放设备未能输出参考语音")
            return
        completed_input = report["observation_count"] >= 2 and sum(t["has_text"] for t in report["transcripts"]) >= 2
        if (playback.get("end") is not None and controller.runtime
                and (completed_input or time.monotonic() - playback["end"] >= 8.)):
            # Close device reads after the fixture and let submitted ASR and teacher work finish.
            controller.runtime.pause_event.set()
        finished = sum(event["state"] == "finished" for event in report["teacher_events"])
        if finished >= 2 and not running:
            done("两条教师结果均已返回")
        elif elapsed() > args.timeout:
            done("等待语音分段或教师结果超时")

    timer = QTimer()
    timer.setInterval(100)
    timer.timeout.connect(poll)
    window.consent.setChecked(True)
    window.transcript_consent.setChecked(True)
    controller.start_session("本机设备验收", -1, args.microphone, {"collection": True, "transcript": True})
    window.live_review.teacher_capture.setChecked(True)
    if not window.live_review.teacher_capture.isChecked():
        controller.shutdown()
        raise RuntimeError("The live teacher checkbox could not be enabled")
    timer.start()
    try:
        app.exec()
    finally:
        controller.shutdown()
        window.close()
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Public prerecorded speech fixture")
    parser.add_argument("--microphone", type=int, required=True)
    parser.add_argument("--speaker", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--peak", type=float, default=.25)
    options = parser.parse_args()
    if not 0. < options.peak <= .32:
        parser.error("Use a low-level playback peak at most 0.32")
    raise SystemExit(verify(options))
