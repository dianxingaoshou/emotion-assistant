import numpy as np

from scripts import chsims_teacher_cmma_corroborated_guard as review


def sample():
    negative = [.70, .20, .10]
    neutral = [.15, .75, .10]
    scores = np.tile([.68, .18, .14], (5, 1))
    text = [negative, neutral, negative, negative, negative]
    windows = [[negative, negative], [negative, negative], [neutral, neutral],
               [neutral, negative], [negative, negative]]
    return {
        "old": np.full(5, review.N),
        "prior": scores,
        "reference": scores,
        "modal": np.asarray([[value, negative, negative] for value in text]),
        "windows": np.asarray(windows),
        "coverage": np.full(5, .9),
        "base": np.asarray([negative] * 4 + [neutral]),
        "base_cues": np.tile([neutral, negative], (5, 1, 1)),
        "base_cue_valid": np.ones((5, 2), bool),
        "base_cue_quality": np.full((5, 2), .81),
        "eligible": np.ones(5, bool),
    }


def policy(refit):
    return {"target": review.U, "from_class": review.N, "desktop": True, "refit": refit,
            "dynamic": True, "slack": 0., "gap": .30, "threshold": .63, "widen": 1.65,
            "slope": .75, "discount": .08, "force_preserve": .90}


def test_conflicting_acoustic_requires_text_or_both_windows_to_expand():
    item = sample()
    view = review.evidence(item, review.U, review.N, True)
    assert view["blocked_expansion"].tolist() == [True, False, False, True, False]
    cap, threshold, _ = review.guard(view, policy(False))
    assert cap[0] == cap[3] == .30
    assert cap[1] > .30 and cap[2] > .30 and cap[4] > .30
    assert threshold[0] >= .63 and threshold[3] >= .63
    _, accepted = review.action(item, item["prior"], view, policy(False), np.ones(5))
    assert not accepted[0] and not accepted[3]


def test_refit_mutes_only_the_uncorroborated_acoustic_features():
    item = sample()
    direct = review.evidence(item, review.U, review.N, True, refit=False)
    refit = review.evidence(item, review.U, review.N, True, refit=True)
    assert direct["acoustic_support"][0] > 0. and refit["acoustic_support"][0] == 0.
    assert refit["acoustic_support"][1] == direct["acoustic_support"][1]
    assert item["base_cue_valid"].all()


def test_margin_requires_support_against_old_and_rejects_strong_third_class():
    scores = np.asarray([[.20, .25, .55], [.20, .38, .42], [.35, .35, .30]])
    strict = review.target_margins(scores, np.zeros(3, dtype=int), review.U, 0.)
    relative = review.target_margins(scores, np.zeros(3, dtype=int), review.U, .08)
    assert not np.any(strict > 0.)
    assert (relative > 0.).tolist() == [False, True, False]


def test_without_desktop_does_not_require_desktop_input():
    item = {name: data for name, data in sample().items() if not name.startswith("base")}
    view = review.evidence(item, review.U, review.N, False, refit=True)
    assert view["scope"].all()
    assert not view["blocked_expansion"].any()
