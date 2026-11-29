import numpy as np
import pytest

from scripts import evaluate_chsims_teacher_source_signal as trial


def test_full_signal_cannot_rewrite_a_physically_incomplete_clip():
    original = np.array([[.2, .1, .7], [.3, .4, .3]])
    updated = original.copy()
    updated[1] = [.9, .05, .05]
    with pytest.raises(ValueError, match="ineligible"):
        trial.complete_predictions(original, updated, np.array([True, False]))


def test_missing_condition_uses_the_measured_missing_input_predictions():
    rows = [{"id": "source/clip", "truth": {"full": "positive"}}]
    condition = "no_visual"
    missing = ["neutral"]
    complete_candidate = ["positive"]
    measured = trial.F.measures(np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]]))
    entry = {"metrics": dict.fromkeys(trial.REFERENCES, measured), "same_predictions_as_published": {}}
    cohort = {"n": 1, "test_ids_sha256": trial.F.id_digest(rows), "cases": {condition: entry}}
    labels = {condition: {"teacher": missing}}
    controls = {condition: {trial.F.BASE: missing, trial.F.CHARACTER: missing}}
    tape = {}
    trial.evaluate_group(rows, np.array([0]), cohort, labels, controls, complete_candidate, {"signal": complete_candidate}, tape)
    assert entry["same_predictions_as_published"]["signal"]
    assert entry["metrics"]["signal"]["correct"] == 0
    assert tape[condition]["signal"] == [1]
