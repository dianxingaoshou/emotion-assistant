import numpy as np
import pytest

from emotion_assistant import file_tracks
from scripts import chsims_teacher_data
from scripts import desktop_teacher_runtime as runtime


@pytest.mark.parametrize("condition,manual,has_video,expected_asr,expected_visual", [
    ("complete", None, True, True, True), ("complete", "手动校对", True, False, True),
    ("no_text", None, True, False, True), ("audio_only", None, True, False, False),
    ("no_visual", None, True, True, False), ("complete", None, False, True, False),
])
def test_raw_teacher_only_loads_requested_available_evidence(monkeypatch, tmp_path, condition, manual, has_video,
                                                            expected_asr, expected_visual):
    class ReadyToExtract(Exception):
        pass

    tracks = {"audio": file_tracks.Track(0, .3, 2.)}
    if has_video:
        tracks["video"] = file_tracks.Track(1, 0., 2.5)
    monkeypatch.setattr(file_tracks, "media_info", lambda path, want_video: (tracks, 0.))

    def prepare(_cache, *, device, transcribe, include_visual):
        assert device == "cuda"
        assert transcribe is expected_asr
        assert include_visual is expected_visual
        raise ReadyToExtract

    monkeypatch.setattr(chsims_teacher_data, "make_preparer", prepare)
    with pytest.raises(ReadyToExtract):
        runtime._score(tmp_path / "sample.mp4", tmp_path, tmp_path, tmp_path, manual, condition)


def test_clock_only_decoding_keeps_the_video_timeline_without_pixels(tmp_path):
    import av

    path = tmp_path / "timeline.mkv"
    with av.open(str(path), "w") as output:
        stream = output.add_stream("ffv1", rate=4)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "bgr0"
        for index in range(8):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), index, np.uint8), format="bgr24")
            output.mux(stream.encode(frame))
        output.mux(stream.encode())

    tracks, origin = file_tracks.media_info(path, want_video=True)
    full, masked = {}, {}
    frames = list(file_tracks.video_frames(path, tracks["video"], origin, lambda: None, full, 16, .25))
    clock = list(file_tracks.video_frames(path, tracks["video"], origin, lambda: None, masked, 16, .25,
                                         include_pixels=False))
    assert full == masked == {"end": 2.}
    assert [row[1:] for row in clock] == [row[1:] for row in frames]
    assert all(row[0] is None for row in clock)


def test_teacher_abstains_without_running_extractors(tmp_path):
    scores = runtime._score(tmp_path / "sample.mp4", tmp_path, tmp_path, tmp_path, None, "no_evidence")
    assert scores == {"condition": "no_evidence", "label": "abstain", "scores": None, "evidence": []}


def test_artificial_gaps_fail_instead_of_claiming_complete_model_to_have_used_them(tmp_path):
    with pytest.raises(ValueError, match="separately retained"):
        runtime._score(tmp_path / "sample.mp4", tmp_path, tmp_path, tmp_path, None, "synchronous_gap")


def test_untouched_previous_result_is_the_frozen_guard_for_no_text(tmp_path, monkeypatch):
    from scripts import predict_chsims_teacher as release

    cache = tmp_path / "full/teacher-refinement"
    cache.mkdir(parents=True)
    path = cache / "heads.json"
    release.source.save_json(path, {"corrections": {"6": {"proposal": "previous"}}})
    monkeypatch.setitem(runtime.LOCAL_POLICIES, "teacher-refinement/heads.json", chsims_teacher_data.sha_file(path))
    previous = np.asarray([[.12, .78, .10]])
    np.testing.assert_array_equal(runtime._masked(tmp_path, {}, 6, np.asarray([6]), previous, np.zeros(100)), previous)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match GitHub teacher"):
        runtime._masked(tmp_path, {}, 6, np.asarray([6]), previous, np.zeros(100))
