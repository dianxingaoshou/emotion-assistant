"""Bounded, consent-scoped native live evidence for utterance review."""

from collections import OrderedDict, deque
from dataclasses import dataclass
import threading

import numpy as np


@dataclass(frozen=True)
class LiveTeacherClip:
    start: float
    end: float
    samples: np.ndarray
    frames: tuple
    revoked: threading.Event


class LiveTeacherBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self._frames = deque(maxlen=80)
        self._clips = OrderedDict()
        self._token = None
        self._accept_after = 0.

    def enable(self, allowed, *, accept_after=0.):
        with self._lock:
            if allowed and self._token is None:
                self._token = threading.Event()
                self._accept_after = accept_after
            if not allowed:
                self._clear()

    def _clear(self):
        if self._token is not None:
            self._token.set()
        self._token = None
        self._frames.clear()
        self._clips.clear()

    def add_frame(self, stamp, frame):
        with self._lock:
            if (self._token is None or stamp < self._accept_after
                    or (self._frames and stamp - self._frames[-1][0] < .23)):
                return
            self._frames.append((stamp, frame))
            while self._frames and stamp - self._frames[0][0] > 16.:
                self._frames.popleft()

    def add_utterance(self, segment_id, samples, start, end):
        with self._lock:
            if self._token is None or start < self._accept_after or not 0 < end - start <= 9.:
                return False
            frames = [(stamp, frame) for stamp, frame in self._frames if start <= stamp < end]
            if frames:
                shape = frames[-1][1].shape
                frames = [(stamp, frame) for stamp, frame in frames if frame.shape == shape]
            pcm = np.array(samples, dtype=np.float32, copy=True)
            pcm.flags.writeable = False
            self._clips[segment_id] = LiveTeacherClip(start, end, pcm, tuple(frames), self._token)
            while len(self._clips) > 3:
                self._clips.popitem(last=False)
            return True

    def snapshot(self, segment_id, now, *, consume=False):
        with self._lock:
            for key, clip in tuple(self._clips.items()):
                if now - clip.end > 45.:
                    del self._clips[key]
            return self._clips.pop(segment_id, None) if consume else self._clips.get(segment_id)
