import numpy as np

from scripts import chsims_teacher_cmma_desktop_neutral as review


def example():
    teacher = np.tile([.50, .30, .20], (5, 1))
    modal = np.tile([.42, .38, .20], (5, 3, 1))
    modal[1, :2] = [.75, .15, .10]
    desktop = np.tile([.25, .60, .15], (5, 1))
    desktop[3] = [.60, .25, .15]
    local = {
        "pooled": np.tile([.55, .35, .10], (5, 1)),
        "features": np.full((5, 6), .1),
        "repeat_negative": np.array([.10, .10, .40, .10, .10]),
        "coverage": np.full(5, .60),
    }
    item = {"prior": teacher, "reference": teacher, "modal": modal, "base": desktop, "visual": local,
            "eligible": np.array([True, True, True, True, False])}
    return review.adapt(item, {"rule": {"whole_gap": .50}, "positive_rule": None})


def test_neutral_recovery_requires_corroboration_and_respects_negative_evidence():
    item = example()
    policy = {"mode": "combined", "target": review.U, "threshold": .75, "guard": "either",
              "negative_margin": .20, "max_gap": .30, "desktop_agreement": True}
    result, selected = review.action(item, item["prior"], policy, np.full(5, .80))
    assert selected.tolist() == [True, False, False, False, False]
    np.testing.assert_allclose(result[0], [1 / 7, .80, 2 / 35])
    np.testing.assert_array_equal(result[1:], item["prior"][1:])


def test_training_ignores_windows_outside_previous_observation_protocol():
    item = example()
    vis = {"rule": {"whole_gap": .10}, "positive_rule": None}
    prepared = review.adapt(item, vis)
    assert np.isnan(prepared["local_features"]).all()
    assert np.isnan(prepared["repeat"]).all()
    assert not prepared["coverage"].any()


def test_abstaining_or_incomplete_teacher_is_never_changed():
    item = example()
    item["prior"] = item["prior"].copy()
    item["prior"][0] = np.nan
    item["old_class"] = review.choices(item["prior"])
    policy = {"mode": "combined", "target": review.U, "threshold": .51, "guard": "none",
              "negative_margin": 0., "max_gap": 1., "desktop_agreement": False}
    _, selected = review.action(item, item["prior"], policy, np.ones(5))
    assert selected.tolist() == [False, True, True, True, False]
