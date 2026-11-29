import numpy as np

from scripts import chsims_teacher_cmma_review as review


def test_single_route_or_incomplete_quality_needs_confirmation():
    policy = {"risk": "either", "dominance": .8, "min_corroboration": .05,
              "probability": .60, "missing_penalty": .075}
    result = review.confirm((np.array([.61, .61, .61, .76]), np.array([.9, .9, .5, .95]),
                             np.array([.08, .08, .08, .01]), np.array([0, 1, 2, 2])), policy)
    assert result.tolist() == [True, False, True, True]


def test_pair_features_track_support_after_removing_its_biggest_route():
    example = {
        "reference": np.array([[.25, .40, .35]]), "offered": np.array([[.20, .35, .45]]),
        "modal": np.array([[[.2, .1, .7], [.2, .3, .5], [.2, .5, .3]]]),
        "weights": np.full((1, 3), 1 / 3),
        "quality": np.array([[.7, .8, .1, 0., 0., 0., 1., 1., 1., 0., 0., 0.]]),
    }
    _, concentration, corroboration, missing = review.pair_features(example, np.array([1]), np.array([2]))
    np.testing.assert_allclose(concentration, [.75])
    np.testing.assert_allclose(corroboration, [.2 / 3.])
    assert missing.tolist() == [1]


def test_development_probe_uses_plausible_runner_up_without_altering_scores():
    reference = np.array([[.2, .5, .3]])
    offered = np.array([[.17, .48, .35]])
    example = {"reference": reference, "offered": offered, "scope": {"old": np.array([1])},
               "modal": np.array([[[.18, .35, .47], [.2, .38, .42], [.2, .37, .43]]]),
               "quality": np.zeros((1, 12)), "weights": np.full((1, 3), 1 / 3),
               "eligible": np.array([True]), "allow_direct": False}
    proxy, conditions, plausible = review.near_boundary_probe({"example": example})
    assert plausible.tolist() == [True]
    assert proxy["example"]["offered"].argmax(1).tolist() == [2]
    np.testing.assert_array_equal(offered, [[.17, .48, .35]])
    np.testing.assert_allclose(conditions[0][0, 1], -.13)


def test_refusal_falls_back_to_release_and_preserves_naturally_missing(monkeypatch):
    scores = np.array([[.1, .6, .3], [.15, .1, .75], [.1, .7, .2]])
    item = {"reference": scores[:2], "offered": np.array([[.55, .32, .13], [.1, .6, .3]]),
            "change": np.array([True, True])}
    monkeypatch.setattr(review, "inference_input", lambda *_: (item, np.array([0, 1])))
    monkeypatch.setattr(review, "confirmation_features", lambda *_: ())
    monkeypatch.setattr(review, "confirm", lambda *_: np.array([False, True]))
    result, indices = review.infer_complete({}, scores, ({"rule": {}, "calibration": {}}, None), {})
    np.testing.assert_equal(indices, [0, 1])
    np.testing.assert_array_equal(result[review.ARM], [scores[0], item["offered"][1], scores[2]])
