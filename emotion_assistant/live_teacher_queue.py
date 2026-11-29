"""Run one live teacher request at a time without delaying light observations."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot, Qt

from .desktop_teacher import MODEL, analyze_teacher_live
from .live_teacher_capture import LiveTeacherClip


@dataclass(frozen=True)
class _Request:
    metadata: dict
    clip: LiveTeacherClip
    cancelled: Event = field(default_factory=Event)

    def invalid(self):
        return self.cancelled.is_set() or self.clip.revoked.is_set()


class LiveTeacherQueue(QObject):
    """Bound consented raw media while keeping each queued request's identity."""

    updated = Signal(dict)
    _returned = Signal(object, object)
    MAX_PENDING = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pending = deque()
        self._running = None
        self._closed = False
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-teacher")
        self._returned.connect(self._finished, Qt.ConnectionType.QueuedConnection)

    def enqueue(self, metadata, clip):
        if self._closed or clip.revoked.is_set():
            return
        if len(self._pending) >= self.MAX_PENDING:
            self.updated.emit({**metadata, "state": "skipped", "reason": "教师队列已满，本段保留实时观察结果。"})
            return
        request = _Request(dict(metadata), clip)
        self._pending.append(request)
        self.updated.emit({**request.metadata, "state": "queued"})
        self._start_next()

    def clear(self):
        """Discard pending snapshots and cancel the running request and its subprocess."""
        self._pending.clear()
        if self._running is not None:
            self._running.cancelled.set()

    def close(self):
        self._closed = True
        self.clear()
        # The subprocess bridge polls the cancellation signal and cleans up its temporary files.
        self._worker.shutdown(wait=False, cancel_futures=True)

    def _start_next(self):
        while not self._closed and self._running is None and self._pending:
            request = self._pending.popleft()
            if request.invalid():
                continue
            self._running = request
            self._worker.submit(self._infer, request)
            self.updated.emit({**request.metadata, "state": "running"})

    def _infer(self, request):
        result = None
        if not request.invalid():
            try:
                result = analyze_teacher_live(request.clip, cancelled=request.invalid)
            except Exception:
                result = {"model": MODEL, "status": "error", "label": None, "scores": None,
                          "used_modalities": [], "reasons": ["本段研究教师分析失败。"]}
        try:
            self._returned.emit(request, result)
        except RuntimeError:
            # The owning controller may have been destroyed during cancellation.
            pass

    @Slot(object, object)
    def _finished(self, request, result):
        if self._running is not request:
            return
        self._running = None
        if not self._closed and not request.invalid() and result is not None:
            self.updated.emit({**request.metadata, "state": "finished", "result": result})
        self._start_next()
