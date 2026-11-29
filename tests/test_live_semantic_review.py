import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from emotion_assistant import controller as controller_module, live_semantic_review
from emotion_assistant.ui import MainWindow


class PendingReviews(QObject):
    finished = Signal(int, object)

    def __init__(self, parent, *, callback=None):
        super().__init__(parent)
        self.texts = []
        self.callback = callback

    def submit(self, text):
        self.texts.append(text)
        return len(self.texts)

    def clear(self):
        pass  # Simulate a response that arrives after cancellation.


def test_switching_live_fusion_policy_replays_selection_and_discards_old_result(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(live_semantic_review, "SemanticReviewQueue", PendingReviews)
    monkeypatch.setattr(live_semantic_review, "recognize_cues",
                        lambda text, *, audio, visual, adaptive: {"name": "v2" if adaptive else "v1"})
    monkeypatch.setattr(live_semantic_review, "format_clip_result", lambda result: result["name"])
    panel = live_semantic_review.LiveSemanticReview()
    try:
        panel.observe("utt", "挺好的", 2.)
        assert not panel.foundation.isChecked() and panel.foundation_policy.isHidden()
        panel.foundation.setChecked(True)
        assert not panel.foundation_policy.isHidden() and panel.foundation_policy.currentData() is False
        queue = panel.foundation_queue
        first = queue.callback(queue.texts[-1])
        panel.foundation_policy.setCurrentIndex(1)
        assert len(queue.texts) == 2 and queue.texts[-1] == ("挺好的", None, None, True)
        second = queue.callback(queue.texts[-1])
        assert first["name"] == "v1" and second["name"] == "v2"
        queue.finished.emit(1, first)
        assert "正在识别" in panel.foundation_readout.text()
        queue.finished.emit(2, second)
        assert panel.foundation_readout.text() == "v2"
        panel.clear()
        queue.finished.emit(2, second)
        assert panel.foundation_readout.isHidden() and panel.foundation_policy.isHidden()
        assert panel.foundation_policy.currentData() is False
    finally:
        panel.close()
        app.processEvents()


def test_live_review_is_optional_pinned_and_scoped_to_consent(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(live_semantic_review, "SemanticReviewQueue", PendingReviews)
    monkeypatch.setattr(live_semantic_review, "format_research_review", lambda result: result["message"])
    monkeypatch.setattr(controller_module, "DATA", tmp_path)
    controller = controller_module.Controller(tmp_path / "live.sqlite3")
    monkeypatch.setattr(controller, "refresh_devices", lambda: None)
    window = MainWindow(controller)
    panel = window.live_review
    try:
        window._on_session({"session_id": "s1", "state": "running"})
        first = {"session_id": "s1", "segment_id": "one", "t_end": 2., "text": "a past feeling"}
        window._on_transcript(first)
        assert panel.choices.count() == 0
        window.transcript_consent.setChecked(True)
        window._on_transcript(first)
        assert panel.queue.texts == []
        panel.review.click()
        assert panel.queue.texts == ["a past feeling"]
        window._on_transcript(dict(first, segment_id="two", t_end=4., text="feeling better"))
        assert panel.choices.currentData()[0] == "one"
        panel.queue.finished.emit(1, {"message": "review of one"})
        assert panel.result.text() == "review of one"

        panel.choices.setCurrentIndex(0)
        panel.review.click()
        assert panel.queue.texts[-1] == "feeling better"
        window._on_transcript(dict(first, segment_id="two", t_end=4., text="revised words"))
        panel.queue.finished.emit(2, {"message": "outdated"})
        assert panel.result.isHidden()
        panel.review.click()
        assert panel.queue.texts[-1] == "revised words"
        window.transcript_consent.setChecked(False)
        panel.queue.finished.emit(3, {"message": "revoked"})
        assert panel.isHidden() and panel.choices.count() == 0 and panel.result.text() == ""

        window.transcript_consent.setChecked(True)
        window._on_transcript(first)
        panel.review.click()
        window._on_session({"session_id": "s2", "state": "running"})
        panel.queue.finished.emit(4, {"message": "old session"})
        window._on_transcript(first)
        assert panel.choices.count() == 0 and panel.result.isHidden()
    finally:
        window.close()
        app.processEvents()


def test_automatic_teacher_matches_out_of_order_results_to_their_speech(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(live_semantic_review, "SemanticReviewQueue", PendingReviews)
    monkeypatch.setattr(controller_module, "DATA", tmp_path)
    controller = controller_module.Controller(tmp_path / "live.sqlite3")
    monkeypatch.setattr(controller, "refresh_devices", lambda: None)
    capture = []
    monkeypatch.setattr(controller, "set_live_teacher_capture", capture.append)
    window = MainWindow(controller)
    panel = window.live_review
    try:
        window._on_session({"session_id": "s1", "state": "running", "mode": "real"})
        window.transcript_consent.setChecked(True)
        panel.teacher_capture.setChecked(True)
        first = {"session_id": "s1", "segment_id": "first", "t_start": 1., "t_end": 2.}
        second = dict(first, segment_id="second", t_start=3., t_end=4.)
        window._on_live_teacher(dict(first, state="queued"))
        window._on_live_teacher(dict(first, state="running"))
        assert "发言已结束" in window.transcript.toPlainText() and "教师 · 识别中" in window.transcript.toPlainText()
        window._on_transcript(dict(first, text="第一段文字", valid=True))
        window._on_transcript(dict(second, text="第二段文字", valid=True))
        window._on_live_teacher(dict(second, state="queued"))
        assert panel.choices.count() == 2 and panel.choices.currentData()[0] == "second"
        positive = {"model": live_semantic_review.TEACHER_POLICY, "status": "ok", "label": "positive",
                    "scores": {"negative": .1, "neutral": .1, "positive": .8}}
        window._on_live_teacher(dict(first, state="finished", result=positive))
        assert panel.choices.currentData()[0] == "second"
        assert "教师 · 排队中" in panel.teacher_readout.text()
        assert window.transcript.toPlainText().splitlines() == [
            "1.0s  第一段文字", "教师 · 正向", "3.0s  第二段文字", "教师 · 排队中"]
        panel.choices.setCurrentIndex(1)
        assert "正向 80.0%" in panel.teacher_readout.text()
        panel.teacher_capture.setChecked(False)
        assert capture == [True, False] and "教师 · 已取消" in window.transcript.toPlainText()
        window._on_live_teacher(dict(second, state="finished", result=positive))
        assert window.transcript.toPlainText().count("教师 · 正向") == 1

        window.transcript_consent.setChecked(False)
        assert panel.isHidden() and not window.transcript.toPlainText()
        window._on_session({"session_id": "s2", "state": "running", "mode": "real"})
        window.transcript_consent.setChecked(True)
        panel.teacher_capture.setChecked(True)
        window._on_live_teacher(dict(first, state="queued"))
        assert panel.choices.count() == 0 and not window.transcript.toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_camera_refresh_requires_explicit_virtual_selection(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(controller_module, "DATA", tmp_path)
    controller = controller_module.Controller(tmp_path / "live.sqlite3")
    monkeypatch.setattr(controller, "refresh_devices", lambda: None)
    window = MainWindow(controller)
    try:
        virtual = {"index": 0, "id": "a", "name": "AMD Privacy View", "virtual": True}
        physical = {"index": 1, "id": "b", "name": "USB Camera", "virtual": False}
        window._on_devices({"cameras": [virtual]})
        assert window.camera_combo.currentData() == -1
        assert "虚拟" in window.camera_combo.itemText(1)
        window._on_devices({"cameras": [virtual, physical]})
        assert window.camera_combo.currentData() == 1
        window.camera_combo.setCurrentIndex(1)
        window.camera_combo.activated.emit(1)
        window._on_devices({"cameras": [dict(physical, index=0), dict(virtual, index=1)]})
        assert window.camera_combo.currentData() == 1 and "AMD" in window.camera_combo.currentText()
        window.camera_combo.setCurrentIndex(0)
        window.camera_combo.activated.emit(0)
        window._on_devices({"cameras": [physical]})
        assert window.camera_combo.currentData() == -1
    finally:
        window.close()
        app.processEvents()
