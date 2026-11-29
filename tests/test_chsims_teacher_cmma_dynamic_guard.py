import numpy as np

from scripts import chsims_teacher_cmma_dynamic_guard as review


def synthetic_streams():
    def window(probability):
        return {"scores": dict(zip(review.LABELS, probability, strict=True)),
                "coverage": .9, "usable_frames": 3}

    weak = {"windows": [window([.40, .42, .18])] * 2}
    strong_negative = {"windows": [window([.85, .10, .05])] * 2}
    strong_positive = {"windows": [window([.05, .10, .85])] * 2}
    score = np.asarray([[.65, .15, .20], [.65, .15, .20], [.20, .15, .65],
                        [.65, .15, .20], [.65, .15, .20], [.65, .15, .20]])
    modal = np.tile([.36, .34, .30], (6, 3, 1))
    modal[2] = [.30, .34, .36]
    return {
        "prior": score, "reference": score, "modal": modal, "eligible": np.array([1, 1, 1, 1, 0, 1], bool),
        "window_records": [weak, strong_negative, strong_positive, None, weak, weak],
        "base": np.tile([.12, .76, .12], (6, 1)),
        "base_cues": np.tile([.10, .80, .10], (6, 2, 1)),
        "base_cue_valid": np.ones((6, 2), bool),
        "base_cue_quality": np.array([[.81, 0.]] * 5 + [[.01, 0.]]),
    }


def test_dynamic_review_protects_both_polarities_and_requires_window_for_gap_extension():
    item = review.adapt(synthetic_streams())
    view = review.evidence(item, review.U, True)
    policy = {"dynamic": True, "target": review.U, "gap": .30, "threshold": .63,
              "widen": 1.05, "slope": .35, "discount": .18, "force_preserve": .63}
    cap, threshold, protected = review.guard(view, policy)
    assert cap[0] > .50 and cap[3] == .30 and cap[5] < .50
    assert threshold[0] < threshold[1] and threshold[0] < threshold[2]
    assert protected.tolist() == [False, True, True, False, False, False]
    result, changed = review.action(item, item["prior"], view, policy, np.full(6, .82))
    assert changed.tolist() == [True, False, False, False, False, False]
    assert np.argmax(result[0]) == review.U
    np.testing.assert_array_equal(result[~changed], item["prior"][~changed])


def test_fixed_guard_applies_same_evidence_margin_to_original_negative_and_positive():
    item = review.adapt(synthetic_streams())
    view = review.evidence(item, review.U, True)
    cap, threshold, protected = review.guard(view, {"dynamic": False, "gap": .30, "threshold": .71,
                                                   "force_preserve": .24})
    assert cap == .30 and threshold == .71
    assert protected.tolist() == [False, True, True, False, False, False]


def test_no_desktop_ablation_does_not_read_desktop_streams():
    stream = synthetic_streams()
    expected = review.evidence(review.adapt(stream), review.U, False)
    stripped = {key: value for key, value in stream.items() if not key.startswith("base")}
    no_desktop = review.evidence(review.adapt(stripped), review.U, False)
    for key in expected:
        np.testing.assert_array_equal(no_desktop[key], expected[key])
