import numpy as np

from scripts import chsims_teacher_segment_supervision as candidate


def test_order_ablation_preserves_the_same_window_evidence():
    windows = np.arange(90, dtype=float).reshape(3, 2, 15) / 90
    availability = np.ones((3, 2), dtype=bool)
    observation = {"windows": windows, "whole": np.ones((3, 2)), "audio": availability, "visual": availability}
    reversed_time = {**observation, "windows": windows[:, ::-1]}
    local = {"scaling": {"center": [0.] * 15, "scale": [1.] * 15},
             "head": {"coefficient": np.arange(45).reshape(3, 15) / 45., "intercept": [0., 0., 0.]}}
    unordered = candidate.design(observation, candidate.UNORDERED, local, None)
    np.testing.assert_array_equal(unordered, candidate.design(reversed_time, candidate.UNORDERED, local, None))
    np.testing.assert_allclose(candidate.pair_design(windows, local, True)[:, 15:30],
                               -candidate.pair_design(windows[:, ::-1], local, True)[:, 15:30])
    assert not np.array_equal(candidate.design(observation, candidate.ARM, local, None),
                              candidate.design(reversed_time, candidate.ARM, local, None))


def test_clips_with_missing_inputs_and_no_observation_keep_their_prior():
    prior = np.array([[.58, .37, .05], [.58, .37, .05], [np.nan, np.nan, np.nan], [.83, .15, .02]])
    raw = np.tile([.12, .81, .07], (4, 1))
    rule = {"from": 0, "to": 1, "confidence": .7, "support": .2, "old_margin": .4, "weight": .8}
    out = candidate.predict_routes([rule], raw, prior, np.array([True, False, True, True]))
    assert np.argmax(out[0]) == 1
    np.testing.assert_equal(out[1:], prior[1:])
    np.testing.assert_equal(candidate.infer({"rules": []}, {}, prior), prior)
