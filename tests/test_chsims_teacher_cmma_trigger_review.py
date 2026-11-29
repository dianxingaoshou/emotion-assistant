import numpy as np

from scripts import chsims_teacher_cmma_trigger_review as review


def test_counterfactual_measures_reliance_without_changing_original_scores():
    reference = np.array([[.2, .5, .3]])
    offered = np.array([[.15, .40, .45]])
    item = {"reference": reference, "offered": offered,
            "modal": np.array([[[.1, .1, .8], [.15, .6, .25], [.15, .45, .4]]]),
            "weights": np.full((1, 3), 1 / 3),
            "quality": np.array([[.8, .9, .1, 0., 0., 0., 1., 1., 1., 0., 0., 0.]]),
            "scope": {"old": np.array([1]), "new": np.array([2]), "lead": np.array([.05])}}
    risk = review.risks(item, {"anchor_share": .25, "modal_share": .8})
    np.testing.assert_allclose(risk["dominance"], [1.])
    np.testing.assert_equal(risk["missing"], [1])
    assert risk["leave_strongest_gap"][0] < 0. < risk["known_quality_gap"][0]
    np.testing.assert_array_equal(item["offered"], [[.15, .40, .45]])


def test_additional_veto_never_enables_a_previously_rejected_flip(monkeypatch):
    original = np.array([[.1, .6, .3], [.15, .1, .75], [.1, .7, .2]])
    item = {"reference": original[:2], "offered": np.array([[.55, .32, .13], [.1, .6, .3]]),
            "change": np.array([True, True])}
    monkeypatch.setattr(review.preceding, "inference_input", lambda *_: (item, np.array([0, 1])))
    monkeypatch.setattr(review, "confirmation_keeps", lambda *_: np.array([False, True]))
    monkeypatch.setattr(review, "risks", lambda *_: {})
    monkeypatch.setattr(review, "veto", lambda *_: np.array([False, False]))
    model = ({"rule": {}}, (None, ({"rule": {}},)))
    result, indices = review.infer_complete({}, original, model, {})
    np.testing.assert_array_equal(indices, [0, 1])
    np.testing.assert_array_equal(result[review.ARM], [original[0], item["offered"][1], original[2]])


def test_only_vetoed_real_proposals_change_class_counts():
    item = {"truth": np.array([0, 1, 2, 1]), "previous": np.array([0, 0, 2, 3]),
            "released": np.array([0, 1, 2, 3]), "indices": np.array([1]),
            "risks": {"missing": np.array([2]), "dominance": np.array([.85]),
                      "leave_strongest_gap": np.array([.02]), "known_quality_gap": np.array([-.02])}}
    before = review.measure_cmma(item, None)
    after = review.measure_cmma(item, {"mode": "quality", "missing": 2, "dominance": .72,
                                      "leave_gap": .03, "quality_gap": .0})
    assert before["correct"] == 2 and after["correct"] == 3
    assert before["vetoed"] == 0 and after["vetoed"] == 1
    assert review.safe_cmma(after, before)


def test_transition_specific_veto_preserves_the_other_direction():
    risk = {"missing": np.array([2, 2]), "dominance": np.array([.9, .9]),
            "leave_strongest_gap": np.array([-.1, -.1]), "known_quality_gap": np.array([-.1, -.1]),
            "from_neutral": np.array([True, False])}
    policy = {"mode": "either", "dominance": .72, "missing": 1, "leave_gap": .03, "quality_gap": .03,
              "transition": "away_neutral"}
    np.testing.assert_equal(review.veto(risk, policy), [True, False])
