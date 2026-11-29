import os
import threading
import time
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from emotion_assistant import live_teacher_queue
from emotion_assistant.capture import CaptureRuntime
from emotion_assistant.controller import Controller
from emotion_assistant.live_teacher_capture import LiveTeacherBuffer, LiveTeacherClip


def _metadata(i):
    return {"session_id": "session", "segment_id": f"speech-{i}", "t_start": float(i), "t_end": i + .75}


def _clip(i):
    return LiveTeacherClip(float(i), i + .75, np.zeros(12000, dtype=np.float32), (), threading.Event())


def _wait(app, condition):
    deadline = time.monotonic() + 3
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.005)
    assert condition()


def test_live_teacher_fifo_keeps_segment_identity_and_skips_explicitly_at_capacity(monkeypatch):
    app = QApplication.instance() or QApplication([])
    queue = live_teacher_queue.LiveTeacherQueue()
    gui = threading.get_ident()
    opened = threading.Event()
    entered = threading.Event()
    responses = []

    def analyze(clip, *, cancelled):
        assert threading.get_ident() != gui
        entered.set()
        assert opened.wait(2)
        return {"status": "ok", "label": f"from-{int(clip.start)}"}

    monkeypatch.setattr(live_teacher_queue, "analyze_teacher_live", analyze)
    queue.updated.connect(responses.append)
    try:
        queue.enqueue(_metadata(0), _clip(0))
        assert entered.wait(1)
        for i in range(1, 5):
            queue.enqueue(_metadata(i), _clip(i))
        assert responses[-1]["state"] == "skipped"
        assert responses[-1]["segment_id"] == "speech-4"
        assert not any(row["state"] == "finished" for row in responses)
        opened.set()
        _wait(app, lambda: sum(row["state"] == "finished" for row in responses) == 4)
        assert [(row["segment_id"], row["result"]["label"]) for row in responses if row["state"] == "finished"] == [
            (f"speech-{i}", f"from-{i}") for i in range(4)]
    finally:
        opened.set()
        queue.close()


def test_cancellation_drops_old_results_and_releases_next_authorized_work(monkeypatch):
    app = QApplication.instance() or QApplication([])
    queue = live_teacher_queue.LiveTeacherQueue()
    entered = threading.Event()
    opened = threading.Event()
    responses = []
    ran = []

    def analyze(clip, *, cancelled):
        ran.append(int(clip.start))
        if clip.start == 0:
            entered.set()
            assert opened.wait(2)
            assert cancelled()
        return {"status": "ok", "label": "neutral"}

    monkeypatch.setattr(live_teacher_queue, "analyze_teacher_live", analyze)
    queue.updated.connect(responses.append)
    try:
        queue.enqueue(_metadata(0), _clip(0))
        assert entered.wait(1)
        queue.enqueue(_metadata(1), _clip(1))
        queue.clear()
        queue.enqueue(_metadata(2), _clip(2))
        opened.set()
        _wait(app, lambda: any(row["state"] == "finished" for row in responses))
        assert [row["segment_id"] for row in responses if row["state"] == "finished"] == ["speech-2"]
        assert ran == [0, 2]
    finally:
        opened.set()
        queue.close()


def test_capture_dispatches_ending_utterance_on_same_id_after_light_jobs():
    capture = CaptureRuntime.__new__(CaptureRuntime)
    capture.session_id = "session"
    capture.origin = time.monotonic()
    capture.generation = 4
    capture._consent_value = SimpleNamespace(value=2)
    capture.asr_allowed = True
    capture._asr_accept_after = 1.
    capture.stop_event = threading.Event()
    capture.pause_event = threading.Event()
    capture.jobs = {"audio": None, "asr": None}
    capture.teacher_capture = LiveTeacherBuffer()
    capture.teacher_capture.enable(True, accept_after=2.)
    actions = []
    capture._queue_job = lambda stage, job: actions.append((stage, job)) or True
    capture.on_event = lambda event: actions.append(("event", event))
    pcm = np.zeros(8000, dtype=np.float32)
    capture._queue_segment(pcm, 1.5, 2., set())
    assert [name for name, _ in actions] == ["audio", "asr"]
    actions.clear()
    capture._queue_segment(pcm, 2., 2.5, set())
    assert [name for name, _ in actions] == ["audio", "asr", "event"]
    event = actions[2][1]
    metadata = event["teacher_clip"]
    key = metadata["segment_id"]
    assert key == actions[0][1][8] == actions[1][1][8]
    assert "samples" not in metadata and "frames" not in metadata
    clip = capture.teacher_capture.snapshot(key, 3., consume=True)
    assert (clip.start, clip.end) == (2., 2.5)
    assert capture.teacher_capture.snapshot(key, 3.) is None
    assert capture.accepts_result(event)
    capture._consent_value.value += 1
    assert not capture.accepts_result(event)


def test_controller_revoke_cancels_running_teacher_without_affecting_session(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(CaptureRuntime, "start", lambda self: None)
    waiting = threading.Event()
    observed_cancel = threading.Event()

    def analyze(clip, *, cancelled):
        waiting.set()
        deadline = time.monotonic() + 2
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(.005)
        if cancelled():
            observed_cancel.set()
        return {"status": "ok", "label": "neutral"}

    monkeypatch.setattr(live_teacher_queue, "analyze_teacher_live", analyze)
    controller = Controller(tmp_path / "session.sqlite3")
    rows = []
    controller.live_teacher_ready.connect(rows.append)
    try:
        controller.start_session("teacher regression", -1, 0, {"collection": True, "transcript": True})
        assert controller.state == "running"
        assert controller.set_live_teacher_capture(True)
        runtime = controller.runtime
        start = time.monotonic() - runtime.origin
        runtime._queue_segment(np.zeros(8000, np.float32), start, start + .5, set())
        assert waiting.wait(1)
        assert [row["state"] for row in rows] == ["queued", "running"]
        assert rows[0]["segment_id"] == rows[1]["segment_id"] and rows[0]["session_id"] == controller.session_id
        future = controller.set_transcript_allowed(False)
        future.result(timeout=2)
        assert observed_cancel.wait(1)
        _wait(app, lambda: controller._live_teacher._running is None)
        assert [row["state"] for row in rows] == ["queued", "running"]
        assert controller.state == "running"
    finally:
        controller.shutdown()
