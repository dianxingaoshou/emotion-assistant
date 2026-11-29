import numpy as np

from scripts import chsims_teacher_cmma_window_vision as review


def test_two_visual_windows_are_required_and_coverage_uses_the_weaker_window():
    good = {"usable_frames": 3, "coverage": .7, "scores": {"negative": .3, "neutral": .5, "positive": .2}}
    whole = np.zeros((3, 9))
    windows = [{"windows": [good, {**good, "coverage": .4}]},
               {"windows": [good, {**good, "coverage": .1}]},
               {"windows": [good, {**good, "scores": None}]}]
    result = review.visual_properties(windows, whole)
    np.testing.assert_equal(result["available"], [True, False, False])
    np.testing.assert_allclose(result["coverage"], [.4, 0., 0.])
    np.testing.assert_allclose(result["features"][0, :3], [.5, -.2, .5])


def test_visual_neutral_review_preserves_missing_visual_evidence():
    previous = np.tile([.6, .25, .15], (3, 1))
    view = {"scope": np.ones(3, bool), "gap": np.array([.35, .35, .48])}
    local = {"available": np.array([True, False, True]), "coverage": np.array([.8, 0., .75])}
    rule = {"whole_gap": .4, "min_coverage": .45, "threshold": .7}
    scores, changed = review.action(previous, view, local, rule, np.full(3, .8))
    np.testing.assert_equal(changed, [True, False, False])
    np.testing.assert_allclose(scores.sum(1), [1., 1., 1.])
    np.testing.assert_equal(scores.argmax(1), [1, 0, 0])
    np.testing.assert_array_equal(scores[1:], previous[1:])


def test_positive_review_only_applies_to_original_neutral_candidates():
    previous = np.tile([.15, .5, .35], (3, 1))
    view = {"positive_scope": np.array([True, False, True]), "positive_gap": np.array([.15, .15, .15])}
    local = {"available": np.ones(3, dtype=bool), "coverage": np.array([.8, .8, .1]),
             "pooled": np.tile([.1, .2, .7], (3, 1)), "positive_votes": np.array([2, 2, 2])}
    rule = {"gap": .20, "margin": .10, "votes": 2, "share": .5}
    scores, changed = review.positive_action(previous, view, local, rule)
    np.testing.assert_equal(changed, [True, False, False])
    np.testing.assert_equal(scores.argmax(1), [2, 1, 1])
