import numpy as np
import torch

from scripts import chsims_teacher_cmma_temporal_head as review


def test_only_ordered_head_distinguishes_a_halves_reversal():
    torch.manual_seed(11)
    ordered = review.TemporalHead(5, 4, 8, True)
    pooled = review.TemporalHead(5, 4, 8, False)
    pooled.load_state_dict(ordered.state_dict())
    global_ = torch.rand(7, 5)
    windows = torch.rand(7, 2, 4)
    assert not torch.allclose(ordered(global_, windows), ordered(global_, windows.flip(1)))
    torch.testing.assert_close(pooled(global_, windows), pooled(global_, windows.flip(1)), rtol=0, atol=0)


def test_observed_pair_and_sustained_old_polarity_protect_anchor():
    # The head wants neutral in these clips. One lacks valid temporal observations,
    # and another has sustained, high quality support for its correct old class.
    n, u = [.82, .10, .08], [.10, .82, .08]
    data = {
        "anchor": np.tile([.51, .42, .07], (3, 1)),
        "eligible": np.ones(3, bool),
        "observed_pair": np.array([True, False, True]),
        "modal": np.tile([.42, .39, .19], (3, 3, 1)),
        "visual": np.array([[n, u], [n, n], [n, n]]),
        "visual_quality": np.ones(3),
        "acoustic": np.array([[n, u], [n, u], [n, n]]),
        "acoustic_reliability": np.full((3, 2), .90),
        "acoustic_pair": np.ones(3, bool),
    }
    route = {"source": review.N, "target": review.U, "gap": .20, "probability": .55,
             "margin": .10, "opposition": .50}
    result = review.run_policies(data, np.tile(u, (3, 1)), [route])
    assert result.argmax(1).tolist() == [review.U, review.N, review.N]
    np.testing.assert_array_equal(result[1:], data["anchor"][1:])


def test_training_hard_weights_identify_low_margin_and_mistakes():
    a = np.array([[.51, .44, .05], [.80, .12, .08], [.13, .80, .07]])
    assert review.hard_examples(a, np.array([0, 0, 2])).tolist() == [True, False, True]


def test_conditional_score_does_not_override_a_leading_third_class():
    close = np.tile([.36, .42, .22], (2, 1))
    data = {"anchor": close, "eligible": np.ones(2, bool), "observed_pair": np.ones(2, bool),
            "modal": np.ones((2, 3, 3)) / 3, "visual": np.ones((2, 2, 3)) / 3,
            "visual_quality": np.ones(2), "acoustic": np.ones((2, 2, 3)) / 3,
            "acoustic_reliability": np.ones((2, 2)), "acoustic_pair": np.ones(2, bool)}
    scores = np.array([[.44, .25, .31], [.40, .13, .47]])
    view = review.route_view(data, scores, review.U, review.N, conditional=True)
    assert view["scope"].tolist() == [True, False]
    np.testing.assert_allclose(view["probability"][0], .44 / .69)
