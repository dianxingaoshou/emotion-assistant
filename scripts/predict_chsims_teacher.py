"""Run the released teacher from prepared, condition-specific encoder evidence."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_transition_review as transition
from scripts import chsims_teacher_segment_supervision as segment
from scripts import chsims_teacher_source_signal as source
from scripts.chsims_teacher_data import LABELS, sha_file
from scripts.evaluate_chsims_teacher_refinement import CASES


ASSETS = ROOT / "research" / "teacher" / "segment-supervision-v1"
STAGES = {
    "segment": ("cmma-segment-supervision/policy.json", segment.ARM),
    "source": ("cmma-source-signal/source-signal-policy.json", source.ARM),
    "transition": ("cmma-transition-review/transition-policy.json", transition.ARM),
    "polarity": ("cmma-temporal-polarity/temporal-polarity-policy.json", transition.polarity.ARM),
    "temporal": ("cmma-temporal-head/temporal-head-policy.json", transition.temporal.ORDERED),
    "repair": ("cmma-corroborated-guard/corroborated-policy.json", transition.temporal.repair.REPAIR),
}
STREAM_FIELDS = ("prior", "reference", "base", "modal", "base_cues", "base_cue_quality", "quality")
STREAM_FLAGS = ("eligible", "base_cue_valid")
WINDOW_FIELDS = ("window_records", "acoustic_window_records")


def bundled_policies():
    manifest = source.read_json(ASSETS / "manifest.json")
    if manifest["release"] != segment.ARM or manifest["labels"] != list(LABELS):
        raise ValueError("Unexpected teacher release or class order")
    policies = {}
    for name, (relative, arm) in STAGES.items():
        path = ASSETS / relative
        if sha_file(path) != manifest["artifacts"][relative]:
            raise ValueError(f"Bundled teacher weights failed verification: {relative}")
        policies[name] = source.read_json(path)["arms"][arm]["policy"]
    return policies


def complete(streams, features, policies):
    prior = transition.infer(streams, policies["transition"], policies["repair"],
                             policies["temporal"], policies["polarity"])
    prior = source.infer(policies["source"], streams, prior, features)
    return segment.infer(policies["segment"], streams, prior)


def _matrix(value, width=3):
    values = np.asarray(value, dtype=float)
    if values.ndim != 2 or values.shape[1] != width or len(values) == 0:
        raise ValueError(f"Expected at least one row of width {width}")
    return values


def _validate_probabilities(scores):
    finite = np.isfinite(scores).all(1)
    if (not (finite | np.isnan(scores).all(1)).all()
            or (scores[finite] < 0).any() or not np.allclose(scores[finite].sum(1), 1.)):
        raise ValueError("Expected normalized probabilities or a row of nulls for abstention")


def _aligned(values, n, field):
    if len(values) != n:
        raise ValueError(f"{field} must have one row per clip")
    return values


def export_complete_evidence(path, streams, features):
    """Export only the feature fields read by the offline teacher."""
    data = {key: np.where(np.isfinite(streams[key]), streams[key], None).tolist() for key in STREAM_FIELDS}
    data.update({key: streams[key].tolist() for key in STREAM_FLAGS})
    data.update({key: streams[key] for key in WINDOW_FIELDS})
    payload = {"schema": 1, "condition": "complete", "streams": data,
               "source_features": {key: value.tolist() for key, value in features.items()}}
    source.save_json(path, payload)


def predict_document(payload):
    if payload.get("schema") != 1 or payload["condition"] not in CASES:
        raise ValueError("Expected prepared evidence schema 1 and a supported condition")
    case = payload["condition"]
    if case != "complete":
        selected = _matrix(payload["published_scores"])
        if case == "no_evidence" and not np.isnan(selected).all():
            raise ValueError("No-evidence input must abstain")
    else:
        data = payload["streams"]
        n = len(_matrix(data["prior"]))
        streams = {key: _aligned(np.asarray(data[key], dtype=float), n, key) for key in STREAM_FIELDS}
        streams.update({key: _aligned(np.asarray(data[key], dtype=bool), n, key) for key in STREAM_FLAGS})
        streams.update({key: _aligned(data[key], n, key) for key in WINDOW_FIELDS})
        arrays = payload["source_features"]
        features = {key: _aligned(_matrix(arrays[key], width), n, key)
                    for key, width in (("text", 2048), ("speech", 768), ("prosody", 91))}
        features["valid"] = _aligned(np.asarray(arrays["valid"], dtype=bool), n, "valid")
        selected = complete(streams, features, bundled_policies())
    _validate_probabilities(selected)
    rows = [{"label": LABELS[int(row.argmax())], "scores": dict(zip(LABELS, row.tolist(), strict=True))}
            if np.isfinite(row).all() else {"label": "abstain", "scores": None} for row in selected]
    return {"model": segment.ARM, "condition": case, "predictions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prepared evidence JSON")
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=4, user_api="blas"):
            result = predict_document(source.read_json(args.input))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        parser.error(f"Invalid prepared evidence: {exc}")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
