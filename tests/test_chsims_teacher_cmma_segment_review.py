import numpy as np

from scripts import chsims_teacher_cmma_segment_review as review


def test_local_recheck_requires_two_multimodal_windows_and_unanimous_negative_scope():
    window = {
        "duration": 1.2, "used_modalities": ["audio", "text"], "audio_quality": .5,
        "scores": {"negative": .22, "neutral": .60, "positive": .18},
    }
    local = review.window_metrics([
        {"windows": [window, window]},
        {"windows": [window, {**window, "used_modalities": ["audio"]}]},
        {"windows": [window, window]},
    ])
    previous = np.tile([.47, .31, .22], (3, 1))
    view = {"unanimous": np.array([True, True, False]), "gap": np.full(3, .16)}
    rule = {"whole_gap": .28, "min_votes": 2, "max_opposition": .03, "neutral_margin": .07}
    scores, changed = review.local_action(previous, view, local, rule)
    np.testing.assert_equal(changed, [True, False, False])
    np.testing.assert_equal(scores.argmax(1), [1, 0, 0])


def test_directional_veto_never_spills_into_other_revisions(monkeypatch):
    monkeypatch.setattr(review.trigger, "veto", lambda *_: np.ones(3, dtype=bool))
    unchanged = np.eye(3)
    proposals = np.roll(unchanged, shift=1, axis=1)
    view = {"released": unchanged, "risk": {}, "positive_to_neutral": np.array([False, False, True]),
            "neutral_to_negative": np.array([False, True, False])}
    scores, changed = review.direction_action(proposals, view, "positive_to_neutral", {})
    np.testing.assert_equal(changed, [False, False, True])
    np.testing.assert_array_equal(scores, [proposals[0], proposals[1], unchanged[2]])


def test_calibrated_local_scores_leave_unmeasured_samples_intact():
    previous = np.array([[.60, .30, .10], [.60, .30, .10]])
    pooled = {"measured": np.array([2, 1]), "probes": {"0.15": np.array([.8, .8])}}
    view = {"unanimous": np.array([True, True]), "gap": np.array([.3, .3])}
    policy = {"classifier": {}, "penalty": .15, "threshold": .75, "whole_gap": .4}
    scores, used = review.local_action(previous, view, pooled, policy)
    np.testing.assert_equal(used, [True, False])
    np.testing.assert_allclose(scores.sum(1), [1., 1.])
    np.testing.assert_allclose(scores[0], [.2 * 6 / 7, .8, .2 / 7])
    np.testing.assert_array_equal(scores[1], previous[1])
