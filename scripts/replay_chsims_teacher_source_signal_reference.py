"""Recompute the published teacher's condition-specific predictions from frozen encoder evidence."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_chsims_teacher_timeline as timeline
from scripts import evaluate_chsims_teacher_source_signal as trial


def registered_controls(archive):
    fixed = {case: labels["desktop_fixed_v1"] for case, labels in archive.items()}
    cues = {case: labels["emotion2vec_scores"] for case, labels in archive.items() if "emotion2vec_scores" in labels}
    return fixed, cues


def replay(runtime, output, use_registered_controls=False):
    cache = runtime / "full"
    F = trial.F
    full = F.read_full_report(cache, "test")
    _, old, original = timeline.model_config(cache, full)
    timeline_path = cache / timeline.timeline.DIRECTORY / "timeline-fusion.json"
    starting = F.read_json(timeline_path)
    correction = timeline.neutral_guard.load(cache, timeline_path)
    kind = "acoustic_overlap_review"
    correction.update(kind=kind, complete=timeline.PRECISION_REVIEWERS[kind].load(cache),
                      precision=timeline.NEUTRAL_PRECISION_REVIEWERS[kind].load(cache, correction["splits"]))
    registered = {"official": (cache, full)}
    for name, (folder, _, n) in F.EXTERNAL.items():
        dataset = runtime / folder
        registered[name] = (dataset, F.read_external(dataset, n)[0])
    dataset = runtime / "cmma-temporal-fresh-test"
    registered[trial.RESERVE] = dataset, F.read_external(dataset, 90)[0]
    result = {"cases": list(F.CASES), "groups": {}, "timeline_sha256": F.sha_file(timeline_path),
              "implementation_sha256": F.sha_file(Path(timeline.__file__)),
              "optional_desktop_control_labels": "registered" if use_registered_controls else "remeasured"}
    for name, (dataset, report) in registered.items():
        data = timeline.timeline.read_data(dataset, report)
        archive, digest = F.read_archive(dataset, report)
        # The teacher's two desktop probability inputs are recomputed and checked
        # inside timeline.inference. The optional display/control labels need not
        # be generated again through the live embedding service.
        controls = (patch.object(timeline, "fixed_desktop", return_value=registered_controls(archive))
                    if use_registered_controls else nullcontext())
        with controls:
            inference, _, _ = timeline.inference(cache, report, dataset, starting, old, original, data, correction)
        tested = {condition: predictions["teacher"] for condition, predictions in inference.items()}
        if set(tested) != set(F.CASES) or any(values != archive[k]["teacher"] for k, values in tested.items()):
            raise ValueError(f"Released inference disagreed with archived labels for {name}")
        result["groups"][name] = {"ids_sha256": report["selected_ids_sha256"], "archive_sha256": digest,
                                  "cases": tested}
        print(f"Released teacher {name}: {len(report['rows'])} clips, {len(tested)} conditions match", flush=True)
    F.save_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registered-desktop-controls", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        replay(args.runtime, args.output, args.registered_desktop_controls)
