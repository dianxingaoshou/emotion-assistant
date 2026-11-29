import numpy as np

from scripts import chsims_teacher_cmma_temporal_polarity as review


def sample():
    n, u, p = [.82, .10, .08], [.10, .82, .08], [.10, .08, .82]
    audio = np.array([[u, n], [n, u], [n, n]])
    return {"anchor": np.array([u, u, p]), "eligible": np.ones(3, bool), "observed_pair": np.ones(3, bool),
            "modal": np.tile([n, n, u], (3, 1, 1)), "visual": np.array([[n, n], [u, n], [n, n]]),
            "visual_quality": np.ones(3), "acoustic": audio, "acoustic_reliability": np.ones((3, 2)),
            "sound_heads": np.repeat(audio[:, :, None], 2, axis=2), "reference": np.tile(n, (3, 1)),
            "desktop": np.tile(u, (3, 1))}


def test_same_window_agreement_and_orderless_ablation():
    data = sample()
    ordered = review.observation(data, review.N)
    np.testing.assert_allclose(ordered["late"], [.72, 0., .72])
    np.testing.assert_allclose(ordered["early"], [0., 0., .72])
    reverse = {**data, **{k: data[k][:, ::-1] for k in ("visual", "acoustic", "acoustic_reliability", "sound_heads")}}
    swapped = review.observation(reverse, review.N)
    np.testing.assert_allclose(swapped["late"], ordered["early"])
    np.testing.assert_allclose(review.observation(reverse, review.N, False)["features"],
                               review.observation(data, review.N, False)["features"])


def test_polar_veto_only_restores_its_original_class():
    data = sample()
    neutral = np.tile([.10, .82, .08], (3, 1))
    rule = {"class": review.P, "evidence": "any", "strength": .6, "anchor_floor": .18, "classifier": None}
    obs = {"any": np.array([.9, .9, .65]), "anchor_margin": np.full(3, .5)}
    scores, veto = review.guard_apply(data, neutral, obs, rule)
    assert veto.tolist() == [False, False, True]
    assert scores.argmax(1).tolist() == [review.U, review.U, review.P]


def test_late_recovery_only_operates_on_original_neutral():
    data = sample()
    current = np.tile([.10, .82, .08], (3, 1))
    rule = {"target": review.N, "evidence": "late", "strength": .4, "gap": .9,
            "counter": "backed", "max_counter": 1., "transition": .15, "min_reference": .1, "classifier": None}
    scored, changed = review.recovery_gate(data, current, review.observation(data, review.N),
                                          review.observation(data, review.U), rule)
    assert changed.tolist() == [True, False, False]
    assert scored.argmax(1).tolist() == [review.N, review.U, review.U]
