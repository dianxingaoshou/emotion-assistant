import json

import numpy as np

from scripts import chsims_teacher_source_signal as signal


def test_pitch_trajectory_measures_the_order_of_physical_signal():
    time = np.arange(8000) / 16000.
    low = .3 * np.sin(2. * np.pi * 125. * time)
    high = .3 * np.sin(2. * np.pi * 250. * time)
    upward = signal.prosodic_trajectory(np.r_[low, low, high])
    downward = signal.prosodic_trajectory(np.r_[high, low, low])
    # In the final late-minus-early vector, the third descriptor is median F0 in semitones.
    assert len(upward) == len(downward) == 91
    pitch_delta = -18 + 2 + 2 * 2
    assert 11. < upward[pitch_delta] < 13.
    assert -13. < downward[pitch_delta] < -11.
    assert np.isfinite(signal.prosodic_trajectory(np.array([], dtype=float))).all()


def test_feature_reader_uses_identical_data_for_all_truth_labels_and_marks_missing_text(tmp_path):
    for kind in ("media", "representations"):
        (tmp_path / kind / "movie").mkdir(parents=True)
    for clip in ("1", "2"):
        np.savez(tmp_path / "media" / "movie" / (clip + ".npz"), pcm=np.zeros(2000),
                 speech=np.ones(768), info=json.dumps({"text": "test" if clip == "1" else ""}))
        arrays = {"text_context": np.ones(2048)} if clip == "1" else {}
        np.savez(tmp_path / "representations" / "movie" / (clip + ".npz"), **arrays)
    data = signal.load_features([{"id": "movie/1", "truth": 0}, {"id": "movie/1", "truth": 2},
                                 {"id": "movie/2", "truth": 1}], tmp_path)
    assert data["valid"].tolist() == [True, True, False]
    for field in ("prosody", "text", "speech"):
        np.testing.assert_array_equal(data[field][0], data[field][1])


def test_mixing_respects_input_availability_and_observed_domain():
    raw = np.tile([.05, .90, .05], (4, 1))
    base = np.tile([.65, .25, .10], (4, 1))
    base[-1] = np.nan
    observed = np.array([[3.], [-3.], [3.], [3.]])
    rule = {"domain_floor": 2., "targets": [1], "confidence": .85, "mix": .65}
    result = signal.combine(rule, raw, base, np.array([True, True, False, False]),
                            observed, {"direction": [1.], "intercept": 0.})
    assert np.argmax(result[0]) == 1
    np.testing.assert_equal(result[1:], base[1:])

