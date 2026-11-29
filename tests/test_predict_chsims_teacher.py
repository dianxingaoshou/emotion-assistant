import numpy as np
import pytest

from scripts import predict_chsims_teacher as teacher
from scripts.chsims_teacher_data import sha_file


def test_released_assets_include_the_exact_measured_model_and_its_ancestors():
    manifest = teacher.source.read_json(teacher.ASSETS / "manifest.json")
    assert manifest["artifacts"]["cmma-segment-supervision/policy.json"] == (
        "87242240e564790750b93dd43c69daaef30042b3c5a35f9cb3c364635b8dfc42"
    )
    for path, digest in manifest["artifacts"].items():
        assert sha_file(teacher.ASSETS / path) == digest
    assert teacher.bundled_policies()["segment"]["mode"] == teacher.segment.ARM


def test_released_teacher_uses_prepared_complete_evidence():
    polar = [.29, .27, .44]
    payload = {"schema": 1, "condition": "complete",
               "streams": {"prior": [polar], "reference": [polar], "base": [polar], "modal": [[polar] * 3],
                           "base_cues": [[polar] * 2], "base_cue_quality": [[.6, .7]],
                           "base_cue_valid": [[True, True]], "quality": [[.6] * 12], "eligible": [True],
                           "window_records": [None], "acoustic_window_records": [None]},
               "source_features": {"text": [np.zeros(2048)], "speech": [np.zeros(768)],
                                   "prosody": [np.zeros(91)], "valid": [False]}}
    outcome = teacher.predict_document(payload)
    assert outcome["model"] == "cmma_segment_supervised"
    assert outcome["predictions"] == [{"label": "positive", "scores": dict(zip(teacher.LABELS, polar, strict=True))}]


def test_missing_route_uses_only_condition_specific_scores_and_all_missing_abstains():
    outcome = teacher.predict_document({"schema": 1, "condition": "no_visual",
                                        "published_scores": [[.60, .10, .30]], "streams": "ignored"})
    assert outcome["predictions"][0]["label"] == "negative"
    blind = {"schema": 1, "condition": "no_evidence", "published_scores": [[None, None, None]]}
    assert teacher.predict_document(blind)["predictions"] == [{"label": "abstain", "scores": None}]
    with pytest.raises(ValueError, match="must abstain"):
        teacher.predict_document({**blind, "published_scores": [[.1, .8, .1]]})
