import numpy as np

from scripts import chsims_teacher_cmma_transition_review as review


def test_text_requires_evidence_for_the_same_polarity():
    negative = [.82, .10, .08]
    neutral = [.10, .82, .08]
    text = np.array([negative, neutral, negative])
    audio = np.array([[neutral, negative], [neutral, negative], [negative, neutral]])
    video = np.tile([neutral, negative], (3, 1, 1))
    data = {"anchor": np.tile(negative, (3, 1)), "modal": np.stack([text, text, text], 1),
            "visual": video, "visual_quality": np.ones(3), "acoustic": audio,
            "acoustic_reliability": np.ones((3, 2)), "sound_heads": np.repeat(audio[:, :, None], 2, 2),
            "reference": text, "desktop": text}
    observed = review.evidence(data, review.N)
    np.testing.assert_allclose(observed["text_window"], [.72, 0., 0.])
    np.testing.assert_allclose(observed["text_local"], [.72, 0., .72])


def test_protect_can_only_restore_a_polar_anchor_from_neutral():
    anchor = np.array([[.49, .43, .08], [.49, .43, .08], [.09, .83, .08]])
    current = np.array([[.05, .89, .06], [.05, .06, .89], [.05, .89, .06]])
    obs = {"text_local": np.ones(3), "anchor_margin": np.full(3, .06)}
    after, changed = review.veto(current, anchor, obs, {"source": review.N, "feature": "text_local",
                                                        "minimum": .10, "anchor_floor": .05})
    assert changed.tolist() == [True, False, False]
    np.testing.assert_equal(after[0], anchor[0])


def test_recovery_uses_real_window_evidence_and_preserves_a_polar_anchor():
    anchor = np.array([[.15, .77, .08], [.15, .77, .08], [.77, .15, .08]])
    neutral = np.tile(anchor[0], (3, 1))
    data = {"anchor": anchor, "eligible": np.ones(3, bool), "observed_pair": np.ones(3, bool)}
    obs = {"late": np.array([.60, .30, .60]), "first_neutral": np.full(3, .35), "neutral_context": np.full(3, .30)}
    rule = {"target": review.N, "evidence": "late", "gap": .40, "widen": .40, "strength": .20,
            "first_floor": .12, "counter": .50, "probability": .68}
    result, selected = review.recover(data, neutral, obs, rule, np.full(3, .90))
    assert selected.tolist() == [True, False, False]
    assert result.argmax(1).tolist() == [review.N, review.U, review.U]
