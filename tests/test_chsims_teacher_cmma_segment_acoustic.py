import numpy as np

from scripts import chsims_teacher_cmma_segment_acoustic as review


def window(cue, embedding, quality=.81):
    return {"coverage": .8, "voiced": 1., "quality": quality,
            "cue_scores": dict(zip(review.LABELS, cue, strict=True)) if cue else None,
            "emotion2vec_scores": dict(zip(review.LABELS, embedding, strict=True)) if embedding else None}


def test_two_acoustic_encoders_count_as_one_stream():
    disagree = window([.8, .1, .1], [.1, .8, .1])
    agreed = window([.8, .1, .1], [.8, .1, .1])
    raw = [{"windows": [disagree, disagree]}, {"windows": [agreed, agreed]}]
    result = review.sound_evidence({"acoustic": review.sound_arrays(raw)}, review.N, review.U)
    assert result["both"].all()
    np.testing.assert_allclose(result["support"], [0., .7])


def test_missing_or_unvoiced_half_cannot_provide_persistent_support():
    negative = window([.8, .1, .1], None)
    invalid = window([.8, .1, .1], None, quality=0.)
    raw = [{"windows": [negative, invalid]}, {"windows": [negative, negative]}, None]
    acoustic = review.sound_arrays(raw)
    result = review.sound_evidence({"acoustic": acoustic}, review.N, review.U)
    assert result["both"].tolist() == [False, True, False]
    assert result["support"][0] == result["one_clear"][0] == result["coverage"][0] == 0.


def test_audio_does_not_bypass_the_existing_acoustic_corroboration_gate():
    view = {"audio": {"support": np.array([.7, .7]), "one_clear": np.ones(2), "opposition": np.zeros(2)},
            "opposition": np.zeros(2), "independent": np.array([0., .5]),
            "blocked_expansion": np.array([True, False]), "support": np.zeros(2), "coverage": np.ones(2)}
    cap, level, keep = review.guard(view, {"one_half_share": .5, "gap": .25, "threshold": .70,
                                           "widen": .85, "slope": .40, "discount": .10, "preserve": .52})
    assert cap[0] == .25 and cap[1] > .25
    np.testing.assert_allclose(level, [.70, .65])
    assert not keep.any()


def test_empty_policy_preserves_the_repair_anchor_without_acoustic_data():
    streams = {"prior": np.asarray([[.48, .45, .07]]), "window_records": [None]}
    np.testing.assert_array_equal(review.infer(streams, [], []), streams["prior"])


def test_cross_modal_floor_requires_each_independent_signal():
    view = {"audio": {"support": np.array([.5, .5, .05]), "one_clear": np.zeros(3), "opposition": np.zeros(3)},
            "opposition": np.zeros(3), "independent": np.array([.05, .5, .5]), "use_local_audio": True,
            "blocked_expansion": np.zeros(3, bool), "support": np.zeros(3), "coverage": np.ones(3)}
    _, _, veto = review.guard(view, {"one_half_share": .5, "gap": .35, "threshold": .52, "widen": .35,
                                     "slope": .45, "discount": 0., "preserve": .36, "cross_modal_floor": .14})
    assert veto.tolist() == [True, False, True]
