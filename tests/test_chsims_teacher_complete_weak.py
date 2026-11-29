import numpy as np
from scipy.optimize import check_grad

from scripts import chsims_teacher_complete_weak as weak


RULE = {"share": 1., "max_strength": .45, "max_gap": .26, "min_lead": 0., "min_votes": 1}


def test_strength_loss_only_changes_weak_example_gradient():
    x = np.eye(3)
    truth = np.array([0, 1, 2])
    human = np.array([-.8, 0., .2])
    weights = np.full(3, 1 / 3)
    start = np.arange(12) / 12
    zero = weak.weak_loss(start, x, truth, human, weights, 0.)[1].reshape(-1, 3)

    def joint(vector):
        return weak.weak_loss(vector, x, truth, human, weights, 2.5)

    assert check_grad(lambda v: joint(v)[0], lambda v: joint(v)[1], start) < 1e-6
    grad = joint(start)[1].reshape(-1, 3)
    np.testing.assert_allclose(zero[0], grad[0])
    assert not np.allclose(zero[1:3], grad[1:3])


def test_modality_corroboration_protects_positive_and_blocks_direct_flips():
    reference = np.tile([.26, .35, .39], (4, 1))
    proposal = np.array([[.2, .45, .35], [.2, .45, .35], [.5, .2, .3], [.2, .45, .35]])
    neutral = [.2, .5, .3]
    positive = [.1, .25, .65]
    modalities = np.array([[positive, positive, neutral], [neutral, neutral, positive],
                           [neutral, neutral, neutral], [[np.nan] * 3, neutral, neutral]])
    expected = [False, True, False, False]
    np.testing.assert_equal(weak.accepted(weak.describe(reference, proposal, modalities), RULE), expected)


def test_inference_preserves_natural_missing_scores_even_with_enabled_gate(monkeypatch):
    complete = np.array([[1.], [1.]])
    blocks = {name + "_context": complete.copy() for name in weak.baseline.MODALITIES}
    blocks["audio_context"][1, 0] = np.nan
    released = np.array([[.26, .35, .39], [.1, .2, .7]])
    monkeypatch.setattr(weak, "matrix", lambda *_: (np.empty((1, 0)), np.array([True])))
    monkeypatch.setattr(weak, "predict", lambda *_: np.array([[.2, .5, .3]]))
    coef = np.array([[0., 2., 1.]])
    arms, indices = weak.infer_complete(blocks, released, ({"rule": RULE}, {}, {k: coef for k in weak.ARMS}),
                                       dict.fromkeys(weak.baseline.MODALITIES))
    np.testing.assert_equal(indices, [0])
    for values in arms.values():
        assert values[0].argmax() == weak.NEUTRAL
        np.testing.assert_equal(values[1], released[1])
