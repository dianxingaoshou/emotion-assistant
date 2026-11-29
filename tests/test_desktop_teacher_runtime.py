import numpy as np
import pytest

from scripts import chsims_teacher_data
from scripts import desktop_teacher_runtime as runtime


@pytest.mark.parametrize("condition,manual,expected", [
    ("complete", None, True), ("complete", "手动校对", False),
    ("no_text", None, False), ("audio_only", None, False),
    ("no_visual", None, True),
])
def test_raw_teacher_does_not_request_unauthorized_transcription(monkeypatch, tmp_path, condition, manual, expected):
    class ReadyToExtract(Exception):
        pass

    def prepare(_cache, *, device, transcribe):
        assert device == "cuda"
        assert transcribe is expected
        raise ReadyToExtract

    monkeypatch.setattr(chsims_teacher_data, "make_preparer", prepare)
    with pytest.raises(ReadyToExtract):
        runtime._score(tmp_path / "sample.mp4", tmp_path, tmp_path, tmp_path, manual, condition)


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
