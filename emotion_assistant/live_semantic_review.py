"""Optional local review of a user-selected, consented live transcript."""

from threading import Event

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .chinese_affect import HAN
from .clip_recognition import TEACHER_POLICY, format_clip_result, recognize_cues
from .research_text_review import format_research_review
from .semantic_review_worker import SemanticReviewQueue
from .conflict_review_widget import ConflictReviewPanel


class LiveSemanticReview(QWidget):
    """Keep a bounded selection in memory, scoped to one running session."""

    def __init__(self, parent=None, *, teacher_capture=None, teacher_snapshot=None):
        super().__init__(parent)
        self.queue = SemanticReviewQueue(self)
        self.queue.finished.connect(self._finish)
        self._request = None
        self._pinned = False
        self._aligned = {}
        self._teacher_capture = teacher_capture
        self._teacher_snapshot = teacher_snapshot
        self._teacher_available = False
        self._teacher_request = None
        self._teacher_cancel = None
        self.teacher_queue = SemanticReviewQueue(self, callback=self._run_teacher)
        self.teacher_queue.finished.connect(self._finish_teacher)
        self.teacher_controls = QWidget(self)
        teacher_layout = QHBoxLayout(self.teacher_controls)
        teacher_layout.setContentsMargins(0, 0, 0, 0)
        self.teacher_capture = QCheckBox("暂存最近发言的声画供教师复核")
        self.teacher_capture.setToolTip("开启后暂存近期声画于内存。点击教师复核会为所选发言生成临时文件，分析结束后清除。"
                                        "暂停或撤回转写时清除缓冲。")
        self.teacher_review = QPushButton("用发布教师复核")
        self.teacher_review.setToolTip("使用与 GitHub 一致的有序片段教师，分析所选发言的同期证据。")
        self.teacher_review.setEnabled(False)
        teacher_layout.addWidget(self.teacher_capture)
        teacher_layout.addWidget(self.teacher_review)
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
        # The capture process sends scores, not raw sound, to the desktop.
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
        self.teacher_review.clicked.connect(self._submit_teacher)
        self.hide()

    def _invalidate(self):
        self.queue.clear()
        self._request = None
        self.result.clear()
        self.result.hide()
        self.review.setEnabled(True)
        self._invalidate_teacher()

    def clear(self, *, keep_teacher_capture=False):
        self._invalidate()
        if not keep_teacher_capture:
            self.teacher_capture.setChecked(False)
        self.foundation.setChecked(False)
        self.foundation_policy.setCurrentIndex(0)
        self._clear_foundation()
        self.conflict_panel.clear()
        self._aligned.clear()
        self._pinned = False
        with QSignalBlocker(self.choices):
            self.choices.clear()
        self.choices.setToolTip("")
        self.teacher_review.setEnabled(False)
        self.setVisible(keep_teacher_capture and self._teacher_available)

    def set_teacher_available(self, available):
        available = bool(available and self._teacher_capture and self._teacher_snapshot)
        if available != self._teacher_available:
            self._teacher_available = available
            self.teacher_controls.setVisible(available)
            if not available:
                self.teacher_capture.setChecked(False)
            self._invalidate_teacher()
        if available:
            self.show()
        elif not self.choices.count():
            self.hide()

    def _invalidate_teacher(self):
        if self._teacher_cancel is not None:
            self._teacher_cancel.set()
        self._teacher_cancel = self._teacher_request = None
        self.teacher_queue.clear()
        self.teacher_readout.clear()
        self.teacher_readout.hide()
        self.teacher_review.setEnabled(bool(
            self._teacher_available and self.teacher_capture.isChecked() and self.choices.currentData()))

    def _toggle_teacher_capture(self, enabled):
        requested = bool(enabled and self._teacher_available)
        accepted = self._teacher_capture(requested) if self._teacher_capture is not None else False
        self._invalidate_teacher()
        if requested and accepted is False:
            with QSignalBlocker(self.teacher_capture):
                self.teacher_capture.setChecked(False)
            self.teacher_review.setEnabled(False)
            self.teacher_readout.setText("暂存未开启。请选择已开启转写的真实采集会话。")
            self.teacher_readout.show()

    def _submit_teacher(self):
        row = self.choices.currentData()
        if not self._teacher_available or not self.teacher_capture.isChecked() or not row:
            return
        if self._teacher_request is not None:
            return
        snapshot = self._teacher_snapshot(row[0])
        if snapshot is None:
            self.teacher_readout.setText("这段发言的同期声画已不可用。开启暂存后选择一段新的发言。")
            self.teacher_readout.show()
            return
        self._pinned = True
        self._teacher_cancel = Event()
        self.teacher_review.setEnabled(False)
        self.teacher_readout.setText("正在用 GitHub 发布的有序片段教师复核所选发言…")
        self.teacher_readout.show()
        self._teacher_request = self.teacher_queue.submit((snapshot, self._teacher_cancel))

    @staticmethod
    def _run_teacher(payload):
        from .desktop_teacher import analyze_teacher_live

        snapshot, cancellation = payload
        return analyze_teacher_live(snapshot, cancelled=cancellation.is_set)

    def _finish_teacher(self, request, prediction):
        if request != self._teacher_request:
            return
        self._teacher_request = self._teacher_cancel = None
        self.teacher_review.setEnabled(True)
        if prediction.get("model") != TEACHER_POLICY:
            prediction = {"model": TEACHER_POLICY, "status": "error"}
        self.teacher_readout.setText(format_clip_result(prediction))
        self.teacher_readout.show()

    def observe(self, segment_id, text, end):
        previous = self.choices.currentData()
        rows = [self.choices.itemData(i) for i in range(self.choices.count())]
        old = next((row for row in rows if row[0] == segment_id), None)
        if old and old != (segment_id, text, end):
            self._aligned.pop(segment_id, None)
        rows = [row for row in rows if row[0] != segment_id]
        if text:
            rows.append((segment_id, text, end))
        rows.sort(key=lambda row: row[2], reverse=True)
        if not rows:
            self.clear(keep_teacher_capture=True)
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
            for key, value, finish in rows:
                preview = " ".join(value.split())
                if len(preview) > 36:
                    preview = preview[:35] + "…"
                self.choices.addItem(f"{finish:.1f}s · {preview}", (key, value, finish))
            self.choices.setCurrentIndex(rows.index(selected))
        self.choices.setToolTip(selected[1])
        if selected != previous:
            self._invalidate()
        keep = {r[0] for r in rows}
        self._aligned = {k: v for k, v in self._aligned.items() if k in keep}
        self._sync_conflict()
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
        self.choices.setToolTip(self.choices.currentData()[1])
        self._sync_conflict()

    def _submit(self):
        row = self.choices.currentData()
        if not row or self._request is not None:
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
