import numpy as np
import pytest

from scripts import evaluate_chsims_teacher_segment_supervision as trial


def test_segment_candidate_falls_back_to_the_condition_specific_prediction():
    rows = [{"id": "source/clip", "truth": {"full": "neutral"}}]
    condition = "no_evidence"
    fallback = ["abstain"]
    outcome = trial.F.measures(np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]))
    sources = {arm: ["neutral"] for arm in (*trial.REFERENCE_ARMS[3:], "segment_test")}
    records = {"n": 1, "test_ids_sha256": trial.F.id_digest(rows), "cases": {condition: {
        "metrics": dict.fromkeys(trial.REFERENCE_ARMS, outcome), "same_predictions_as_published": {}}}}
    published = {condition: {"teacher": fallback}}
    desktop = {condition: {trial.F.BASE: fallback, trial.F.CHARACTER: fallback}}
    prior = {"id": ["source/clip"], "truth": [1], "cases": {condition: dict.fromkeys(trial.REFERENCE_ARMS, [3])}}

    measured = trial.score_cohort(rows, np.array([0]), records, published, desktop, sources, ("segment_test",), prior)

    assert measured["cases"][condition]["segment_test"] == [3]
    assert records["cases"][condition]["metrics"]["segment_test"]["abstain"] == 1
    prior["cases"][condition][trial.PRIOR] = [1]
    with pytest.raises(ValueError, match="individual labels"):
        trial.score_cohort(rows, np.array([0]), records, published, desktop, sources, ("segment_test",), prior)
