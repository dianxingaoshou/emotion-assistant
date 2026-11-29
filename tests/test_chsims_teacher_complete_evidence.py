import numpy as np

from scripts import chsims_teacher_complete_evidence as review


def test_two_weak_supporting_routes_can_lose_to_one_strong_objection():
    incumbent = np.tile([.20, .43, .37], (2, 1))
    proposal = np.tile([.20, .35, .45], (2, 1))
    specialists = np.array([
        [[.25, .33, .42], [.25, .33, .42], [.08, .82, .10]],
        [[.10, .20, .70], [.10, .25, .65], [.30, .40, .30]],
    ])
    rule = review.make_rule("equal", .0, .0, .18, .02, .025, .135, 1.3, False)
    weights = review.expertise_weights(np.empty((2, 0)), "equal")
    scope = review.describe(incumbent, proposal, specialists, weights)
    assert (specialists.argmax(2) == 2).sum(1).tolist() == [2, 2]
    assert review.accepted(scope, rule).tolist() == [False, True]


def test_direct_reversal_needs_stronger_evidence_and_an_explicit_rule():
    incumbent = np.array([[.43, .18, .39]])
    proposal = np.array([[.28, .12, .60]])
    experts = np.array([[[.10, .20, .70], [.10, .10, .80], [.20, .30, .50]]])
    scope = review.describe(incumbent, proposal, experts, np.full((1, 3), 1 / 3))
    rule = review.make_rule("equal", .0, .0, .18, .02, .025, .135, 1.3, False)
    assert not review.accepted(scope, rule)[0]
    assert review.accepted(scope, {**rule, "allow_direct": True})[0]
    weaker = {**scope, "support": np.array([.085])}
    assert not review.accepted(weaker, {**rule, "allow_direct": True})[0]


def test_quality_weights_reduce_a_missing_specialist_quality_contribution():
    quality = np.array([[.8, .9, .1, 1., 1., 0., 1., 1., 1., 0., 0., 0.]])
    weighted = review.expertise_weights(quality, "quality")
    assert weighted[0, 2] < weighted[0, 0] < weighted[0, 1]
    np.testing.assert_allclose(weighted.sum(1), 1.)


def test_three_way_scope_does_not_override_naturally_missing_evidence(monkeypatch):
    blocks = {name + "_context": np.ones((2, 1)) for name in review.intensity.MODALITIES}
    blocks["audio_context"][1, 0] = np.nan
    blocks["audio_expert_quality"] = np.array([[.8, .9, .1], [np.nan] * 3])
    blocks["visual_expert_quality"] = np.array([[.8, .9, .1]] * 2)
    released = np.array([[.20, .43, .37], [.1, .7, .2]])
    monkeypatch.setattr(review, "matrix", lambda *_: (np.empty((1, 0)), np.array([True])))
    monkeypatch.setattr(review, "predict", lambda *_: np.array([[.1, .2, .7]]))
    rule = review.make_rule("equal", 1., 0., .18, .02, .025, .135, 1.3, False)
    result, active = review.infer_complete(
        blocks, released, ({"rule": rule}, {}, np.zeros((1, 3))), dict.fromkeys(review.intensity.MODALITIES))
    np.testing.assert_equal(active, [0])
    assert result[review.ARM][0].argmax() == 2
    np.testing.assert_equal(result[review.ARM][1], released[1])
