"""Render local text reviews and automatic teacher results for the same utterances."""

from collections import OrderedDict

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from .chinese_affect import HAN
from .clip_recognition import TEACHER_POLICY, format_clip_result, recognize_cues
from .research_text_review import format_research_review
from .semantic_review_worker import SemanticReviewQueue
from .conflict_review_widget import ConflictReviewPanel


_TEACHER_LABELS = {"negative": "负向", "neutral": "中性", "positive": "正向"}
_TEACHER_STATUSES = {"queued": "排队中", "running": "识别中", "skipped": "已跳过", "cancelled": "已取消"}


def _teacher_text(payload):
    if payload is None:
        return ""
    state = payload["state"]
    if state != "finished":
        return _TEACHER_STATUSES.get(state, "暂无法判断")
    result = payload.get("result") or {}
    if result.get("status") == "ok" and result.get("model") == TEACHER_POLICY:
        return _TEACHER_LABELS.get(result.get("label"), "暂缓判断")
    if result.get("status") == "insufficient_evidence":
        return "暂缓判断"
    return "识别未完成"


class LiveTranscriptLog(QPlainTextEdit):
    """Update each speech line by segment ID as its transcript and teacher result arrive."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._segments = OrderedDict()
        self.setMaximumBlockCount(60)

    def clear(self):
        self._segments.clear()
        super().clear()

    def put_transcript(self, segment_id, lines):
        row = self._segments.setdefault(segment_id, {})
        row["transcript"] = tuple(lines)
        self._refresh()

    def put_teacher(self, payload):
        segment_id = payload["segment_id"]
        if segment_id not in self._segments and payload["state"] not in ("queued", "skipped"):
            # A finished result may refer to a row scrolled out of the bounded log.
            return
        row = self._segments.setdefault(segment_id, {})
        row["teacher"] = payload
        self._refresh()

    def cancel_teacher(self):
        changed = False
        for row in self._segments.values():
            payload = row.get("teacher")
            if payload and payload["state"] in ("queued", "running"):
                row["teacher"] = {**payload, "state": "cancelled"}
                changed = True
        if changed:
            self._refresh()

    def _refresh(self):
        while len(self._segments) > 60:
            self._segments.popitem(last=False)
        text = []
        for row in self._segments.values():
            teacher = row.get("teacher")
            lines = row.get("transcript")
            if lines is None and teacher is not None:
                lines = (f'{teacher["t_start"]:.1f}s  发言已结束 · 等待转写',)
            text.extend(lines or ())
            status = _teacher_text(teacher)
            if status:
                text.append(f"教师 · {status}")
        scroll = self.verticalScrollBar()
        was_at_end, previous_scroll = scroll.value() == scroll.maximum(), scroll.value()
        self.setPlainText("\n".join(text))
        scroll.setValue(scroll.maximum() if was_at_end else previous_scroll)


class LiveSemanticReview(QWidget):
    """Keep a bounded selection in memory, scoped to one running session."""

    def __init__(self, parent=None, *, teacher_capture=None):
        super().__init__(parent)
        self.queue = SemanticReviewQueue(self)
        self.queue.finished.connect(self._finish)
        self._request = None
        self._pinned = False
        self._aligned = {}
        self._teacher_capture = teacher_capture
        self._teacher_available = False
        self._teacher_results = OrderedDict()
        self.teacher_controls = QWidget(self)
        teacher_layout = QHBoxLayout(self.teacher_controls)
        teacher_layout.setContentsMargins(0, 0, 0, 0)
        self.teacher_capture = QCheckBox("发言结束后自动用教师复核")
        self.teacher_capture.setToolTip("开启后短时暂存同期声画。每段发言结束后在后台处理，结果显示在对应发言下方。"
                                        "暂停、关闭或撤回转写时清除待处理片段。")
        teacher_layout.addWidget(self.teacher_capture)
        teacher_layout.addStretch()
        self.teacher_controls.hide()
        self.teacher_readout = QLabel()
        self.teacher_readout.setTextFormat(Qt.TextFormat.PlainText)
        self.teacher_readout.setWordWrap(True)
        self.teacher_readout.hide()
        self.conflict_panel = ConflictReviewPanel()
        self.foundation = QCheckBox("中文发言轻量识别")
        self.foundation.setToolTip("现场使用当前发言的文字和同期声画摘要进行轻量识别。")
        self.foundation_policy = QComboBox()
        self.foundation_policy.setAccessibleName("当前中文发言的融合算法")
        self.foundation_policy.addItem("固定权重（v1）", False)
        self.foundation_policy.addItem("自适应权重（v2）", True)
        self.foundation_policy.setToolTip("切换后重新识别当前发言。中文短片对照中，v1 判对的负向片段更多，"
                                          "v2 找回了更多中性和正向片段。实时发言仍待验证。")
        self.foundation_policy.hide()
        # The lightweight review consumes the current observation summaries.
        self.foundation_queue = SemanticReviewQueue(self, callback=lambda args: recognize_cues(
            args[0], audio=args[1], visual=args[2], adaptive=args[3]))
        self.foundation_queue.finished.connect(self._finish_foundation)
        self._foundation_key = self._foundation_request = None
        self.foundation_readout = QLabel()
        self.foundation_readout.setTextFormat(Qt.TextFormat.PlainText)
        self.foundation_readout.setWordWrap(True)
        self.choices = QComboBox()
        self.choices.setAccessibleName("待复核的发言")
        self.choices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.choices.setMinimumContentsLength(8)
        self.review = QPushButton("本地大模型复核")
        self.review.setToolTip("仅在点击后，将所选文字交给本机 Ollama 分析。")
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result.hide()
        row = QHBoxLayout()
        row.addWidget(self.choices, 1)
        row.addWidget(self.review)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        policy_row = QHBoxLayout()
        policy_row.addWidget(self.foundation)
        policy_row.addWidget(self.foundation_policy)
        policy_row.addStretch()
        layout.addLayout(policy_row)
        layout.addWidget(self.foundation_readout)
        layout.addWidget(self.teacher_controls)
        layout.addWidget(self.teacher_readout)
        layout.addWidget(self.result)
        layout.addWidget(self.conflict_panel)
        self.choices.currentIndexChanged.connect(self._choose)
        self.review.clicked.connect(self._submit)
        self.foundation.toggled.connect(self.foundation_policy.setVisible)
        self.foundation.toggled.connect(self._sync_foundation)
        self.foundation_policy.currentIndexChanged.connect(self._sync_foundation)
        self.teacher_capture.toggled.connect(self._toggle_teacher_capture)
        self.hide()

    def _invalidate(self):
        self.queue.clear()
        self._request = None
        self.result.clear()
        self.result.hide()
        self.review.setEnabled(True)

    def clear(self):
        self._invalidate()
        self.teacher_capture.setChecked(False)
        self._teacher_results.clear()
        self.foundation.setChecked(False)
        self.foundation_policy.setCurrentIndex(0)
        self._clear_foundation()
        self.conflict_panel.clear()
        self._aligned.clear()
        self._pinned = False
        with QSignalBlocker(self.choices):
            self.choices.clear()
        self.choices.setToolTip("")
        self._sync_teacher()
        self.setVisible(self._teacher_available)

    def set_teacher_available(self, available):
        available = bool(available and self._teacher_capture)
        if available != self._teacher_available:
            self._teacher_available = available
            self.teacher_controls.setVisible(available)
            if not available:
                self.teacher_capture.setChecked(False)
            self._sync_teacher()
        if available:
            self.show()
        elif not self.choices.count():
            self.hide()

    def _toggle_teacher_capture(self, enabled):
        requested = bool(enabled and self._teacher_available)
        accepted = self._teacher_capture(requested) if self._teacher_capture is not None else False
        if not requested:
            for key, payload in self._teacher_results.items():
                if payload["state"] in ("queued", "running"):
                    self._teacher_results[key] = {**payload, "state": "cancelled"}
            for index in range(self.choices.count()):
                self.choices.setItemText(index, self._entry_label(self.choices.itemData(index)))
        self._sync_teacher()
        if requested and accepted is False:
            with QSignalBlocker(self.teacher_capture):
                self.teacher_capture.setChecked(False)
            self.teacher_readout.setText("暂存未开启。请选择已开启转写的真实采集会话。")
            self.teacher_readout.show()

    def observe_teacher(self, payload):
        if not self._teacher_available or not self.teacher_capture.isChecked():
            return
        key = payload["segment_id"]
        if key not in self._teacher_results and payload["state"] not in ("queued", "skipped"):
            return
        self._teacher_results[key] = payload
        while len(self._teacher_results) > 60:
            self._teacher_results.popitem(last=False)
        if payload["state"] in ("queued", "skipped") and not any(
                self.choices.itemData(index)[0] == key for index in range(self.choices.count())):
            self.observe(key, "", payload["t_end"])
        row = self.choices.currentData()
        for index in range(self.choices.count()):
            choice = self.choices.itemData(index)
            if choice[0] == key:
                self.choices.setItemText(index, self._entry_label(choice))
                break
        if row and row[0] == key:
            self._sync_teacher()

    def _sync_teacher(self):
        row = self.choices.currentData()
        payload = self._teacher_results.get(row[0]) if row else None
        if not payload:
            self.teacher_readout.clear()
            self.teacher_readout.hide()
            return
        result = payload.get("result") or {}
        if payload["state"] == "finished" and result.get("model") == TEACHER_POLICY:
            message = format_clip_result(result)
        else:
            reason = payload.get("reason")
            message = f"有序片段教师 · {_teacher_text(payload)}"
            if reason:
                message += f"\n{reason}"
        self.teacher_readout.setText(message)
        self.teacher_readout.show()

    def _entry_label(self, row):
        key, text, finish = row
        preview = " ".join(text.split()) if text else "发言已结束"
        if len(preview) > 36:
            preview = preview[:35] + "…"
        status = _teacher_text(self._teacher_results.get(key))
        return f"{finish:.1f}s · {preview}" + (f" · 教师{status}" if status else "")

    def observe(self, segment_id, text, end):
        previous = self.choices.currentData()
        rows = [self.choices.itemData(i) for i in range(self.choices.count())]
        old = next((row for row in rows if row[0] == segment_id), None)
        if old and old != (segment_id, text, end):
            self._aligned.pop(segment_id, None)
        rows = [row for row in rows if row[0] != segment_id]
        if text or segment_id in self._teacher_results:
            rows.append((segment_id, text or (old[1] if old else ""), end))
        rows.sort(key=lambda row: row[2], reverse=True)
        if not rows:
            return
        # Keep the most recent twelve. A pinned selection survives new speech.
        pinned = next((row for row in rows if self._pinned and previous and row[0] == previous[0]), None)
        rows = rows[:12]
        if pinned and pinned not in rows:
            rows[-1] = pinned
        selected = pinned or rows[0]
        self._pinned = pinned is not None
        with QSignalBlocker(self.choices):
            self.choices.clear()
            for row in rows:
                self.choices.addItem(self._entry_label(row), row)
            self.choices.setCurrentIndex(rows.index(selected))
        self.choices.setToolTip(selected[1])
        if selected != previous:
            self._invalidate()
        keep = {r[0] for r in rows}
        self._aligned = {k: v for k, v in self._aligned.items() if k in keep}
        self._sync_conflict()
        self.review.setEnabled(bool(selected[1]) and self._request is None)
        self._sync_teacher()
        self.show()

    def observe_content(self, record):
        key = record.get("conflict_segment_id")
        current = next((self.choices.itemData(i) for i in range(self.choices.count())
                        if self.choices.itemData(i)[0] == key), None)
        if current and current[2] == record.get("t_end"):
            previous = self._aligned.get(key)
            if previous and previous.get("t_start") == record.get("t_start") and (
                    previous.get("conflict_evidence") == record.get("conflict_evidence")):
                return
            self._aligned[key] = record
        else:
            # An ambiguous join may invalidate a previous estimate at the same boundary.
            for old_key, row in list(self._aligned.items()):
                if (row.get("t_start"), row.get("t_end")) == (record.get("t_start"), record.get("t_end")):
                    del self._aligned[old_key]
        self._sync_conflict()

    def _sync_conflict(self):
        row = self.choices.currentData()
        self.conflict_panel.select(self._aligned.get(row[0]) if row else None, row[1] if row else None)
        self._sync_foundation()

    def _clear_foundation(self):
        self.foundation_queue.clear()
        self._foundation_key = self._foundation_request = None
        self.foundation_readout.clear()
        self.foundation_readout.hide()

    def _sync_foundation(self):
        row = self.choices.currentData()
        if not self.foundation.isChecked() or not row or not HAN.search(row[1]):
            self._clear_foundation()
            return
        record = self._aligned.get(row[0]) or {}
        cues = (record.get("conflict_evidence") or {}).get("cues", {})
        payload = (row[1], cues.get("audio"), cues.get("visual"), self.foundation_policy.currentData())
        key = (row[0], payload)
        if key != self._foundation_key:
            self._foundation_key = key
            self._foundation_request = self.foundation_queue.submit(payload)
            self.foundation_readout.setText("正在识别本段表达…")
            self.foundation_readout.show()

    def _finish_foundation(self, revision, prediction):
        if revision == self._foundation_request:
            self.foundation_readout.setText(format_clip_result(prediction))

    def _choose(self, _index):
        self._pinned = True
        self._invalidate()
        row = self.choices.currentData()
        self.choices.setToolTip(row[1] if row else "")
        self.review.setEnabled(bool(row and row[1]))
        self._sync_conflict()
        self._sync_teacher()

    def _submit(self):
        row = self.choices.currentData()
        if not row or not row[1] or self._request is not None:
            return
        self._pinned = True
        self.review.setEnabled(False)
        self.result.setText("正在本机复核所选发言…")
        self.result.show()
        self._request = self.queue.submit(row[1])

    def _finish(self, request, payload):
        if request != self._request:
            return
        self._request = None
        self.review.setEnabled(True)
        self.result.setText(format_research_review(payload))
        self.result.show()
