import csv
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import check_grad

from scripts import chsims_teacher_complete_intensity as fusion


def test_strength_gradient_matches_objective_and_ce_ablation():
    design = np.array([[1., 0.], [.3, .2], [-1., .1], [0., .2]])
    truth = np.array([2, 2, 0, 1])
    intensity = np.array([1., .2, -.6, 0.])
    weight = np.full(len(truth), .25)
    initial = np.arange(9).astype(float) / 10
    joint = lambda coef: fusion.objective(coef, design, truth, intensity, weight, .002, 1.5)
    assert check_grad(lambda coef: joint(coef)[0], lambda coef: joint(coef)[1], initial) < 1e-6
    plain = fusion.objective(initial, design, truth, intensity, weight, .002, 0.)
    stronger = fusion.objective(initial, design, truth, intensity * .5, weight, .002, 0.)
    np.testing.assert_equal(plain, stronger)
    assert not np.allclose(joint(initial)[1], plain[1])


def test_strength_read_preserves_release_labels_and_follows_report_order(tmp_path):
    meta = tmp_path / "meta.csv"
    with meta.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows([("mode", "video_id", "clip_id", "label"),
                          ("train", "x", "a", "-0.2"), ("test", "x", "b", "unread"),
                          ("train", "x", "c", "0.8"), ("train", "x", "d", "0")])
    rows = [{"id": f"x/{key}", "truth": {"full": label}}
            for key, label in zip("dac", ("neutral", "negative", "positive"), strict=True)]
    report = {"rows": rows, "meta_sha256": fusion.sha_file(meta)}
    np.testing.assert_equal(fusion.read_strength(meta, "train", report), [0., -.2, .8])
    rows[1]["truth"]["full"] = "neutral"
    with pytest.raises(ValueError, match="definition changed"):
        fusion.read_strength(meta, "train", report)


def test_candidate_never_replaces_a_naturally_missing_modality():
    blocks = {f"{modality}_context": np.ones((2, 1)) for modality in ("text", "audio", "visual")}
    blocks["visual_context"][1] = np.nan
    released = np.array([[.7, .2, .1], [.1, .2, .7]])
    settings = {arm: {"share": 1.} for arm in ("classification", "intensity")}
    coefficients = np.array([[0., 2., 0.]])
    with patch.object(fusion, "matrix", return_value=(np.empty((1, 0)), np.array([True]))):
        arms, active = fusion.infer_complete(
            blocks, released, ({"settings": settings, "review": None}, {},
                               {arm: coefficients for arm in settings}), {})
    np.testing.assert_equal(active, [0])
    for arm in arms.values():
        assert arm[0].argmax() == 1
        np.testing.assert_equal(arm[1], released[1])
