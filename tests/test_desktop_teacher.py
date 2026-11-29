import threading

import av
import numpy as np
import pytest

from emotion_assistant import desktop_teacher as teacher
from emotion_assistant.live_teacher_capture import LiveTeacherBuffer, LiveTeacherClip


def test_live_evidence_is_scoped_to_consent_matching_time_and_a_few_utterances():
    buf = LiveTeacherBuffer()
    image = np.zeros((16, 20, 3), dtype=np.uint8)
    pcm = np.ones(16000, dtype=np.float32)
    buf.add_utterance("unconsented", pcm, 2., 3.)
    assert buf.snapshot("unconsented", 3.) is None
    buf.enable(True)
    for stamp in (.8, 1.2, 1.6, 2.2):
        buf.add_frame(stamp, image)
    buf.add_utterance("selected", pcm, 1., 2.)
    clip = buf.snapshot("selected", 3.)
    assert [stamp for stamp, _ in clip.frames] == [1.2, 1.6]
    assert not clip.samples.flags.writeable
    pcm[:] = 0
    assert clip.samples.sum() == 16000
    buf.enable(False)
    assert clip.revoked.is_set()
    assert buf.snapshot("selected", 3.) is None


def test_live_media_keeps_original_clock_and_lossless_sound_in_temporary_file(tmp_path):
    image = np.zeros((16, 20, 3), dtype=np.uint8)
    pcm = np.linspace(-.1, .1, 12000, dtype=np.float32)
    path = tmp_path / "temporary.mkv"
    teacher.write_live_media(path, LiveTeacherClip(2., 2.75, pcm, ((2.12, image), (2.36, image)), threading.Event()))
    with av.open(str(path)) as media:
        frames = list(media.decode())
    assert [round(frame.time, 2) for frame in frames if isinstance(frame, av.VideoFrame)] == [.12, .36]
    waveform = np.concatenate([frame.to_ndarray()[0] for frame in frames if isinstance(frame, av.AudioFrame)])
    np.testing.assert_array_equal(waveform, pcm)


def test_worker_receipt_must_identify_the_published_weights():
    scores = {"negative": .1, "neutral": .8, "positive": .1}
    result = teacher._normalize({"model": teacher.MODEL, "label": "neutral", "scores": scores})
    assert result["status"] == "ok"
    with pytest.raises(ValueError, match="release identity"):
        teacher._normalize({"model": "desktop-fixed", "label": "neutral", "scores": scores})
    assert teacher._normalize({"model": teacher.MODEL, "label": "abstain"})["label"] is None
