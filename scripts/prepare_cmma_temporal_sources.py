"""Build the additional source-held development streams for temporal classification."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_chsims_teacher_cmma_window_vision as audit
from scripts import prepare_chsims_teacher_cmma_window_vision as visual
from scripts import prepare_chsims_teacher_desktop_visual_development as builder
from scripts import prepare_chsims_teacher_segment_acoustics as audio
from scripts.prepare_cmma_temporal_source_holdout import DEV, HELDOUT, QUOTAS


F = audit.FROZEN
PHASES = ("train", "valid")
AUDIO_JOBS = "temporal-development-acoustic-jobs.json"
VISUAL_JOBS = "temporal-development-visual-jobs.json"
AUDIO_RECEIPT = "temporal-development-acoustic-evidence.json"
VISUAL_RECEIPT = "temporal-development-visual-evidence.json"
OUTPUT = "temporal-development.json"
SEEDS = "development-seed-audit.json"
DENSE = ("prior", "reference", "base", "base_quality", "base_coverage", "base_cues", "base_cue_quality", "modal", "quality")
FLAGS = ("base_cue_valid", "modal_available", "eligible")


def manifests(runtime):
    doc = F.read_json(runtime / DEV / "feature-audit.json")
    expected = {split: F.read_json(runtime / DEV / split / "cohort.json") for split in PHASES}
    reserved = F.read_json(runtime / HELDOUT / "selection.json")
    sources = {row["id"].split("/")[0] for row in reserved["rows"]}
    hashes, proof = set(), {}
    if not reserved["experimental_split"] == "heldout" or reserved["selection_uses_model_predictions"] is not False:
        raise ValueError("Seventh cohort selection must be locked independently")
    for split in PHASES:
        group = expected[split]
        directory = runtime / DEV / split
        new_sources = {row["id"].split("/")[0] for row in group["rows"]}
        media = {row["raw_sha256"] for row in group["rows"]}
        notes = doc["splits"][split]
        if (len(group["rows"]) != len(new_sources) or len(media) != len(new_sources) or sources & new_sources or hashes & media
                or group["author_split"] != "train" or group["experimental_split"] != split
                or group["selection_uses_model_predictions"] is not False
                or dict(Counter(row["truth"]["full"] for row in group["rows"])) != QUOTAS[split]
                or notes["cohort_sha256"] != F.sha_file(directory / "cohort.json")
                or notes["report_sha256"] != F.sha_file(directory / "report.json")):
            raise ValueError(f"Additional development {split} is no longer source-disjoint")
        sources.update(new_sources)
        hashes.update(media)
        proof[split] = {"count": len(group["rows"]), "cohort_sha256": notes["cohort_sha256"],
                        "feature_report_sha256": notes["report_sha256"],
                        "physical_complete": notes["complete_n"],
                        "author_split": group["author_split"], "experimental_split": split}
    return expected, proof


def plan(runtime):
    groups, proof = manifests(runtime)
    datasets = []
    for split in PHASES:
        folder = runtime / DEV / split
        stamp = proof[split]
        report = audit.prior.feature_report(folder / "report.json", stamp["count"])
        feature = F.robust.original_blocks(folder, report)
        available = F.robust.observed_mask(feature) == F.robust.WHOLE["complete"]
        ids = [row["id"] for row, keep in zip(report["rows"], available, strict=True) if keep]
        if len(ids) != stamp["physical_complete"] or [row["id"] for row in groups[split]["rows"]] != [row["id"] for row in report["rows"]]:
            raise ValueError(f"Physical eligibility differs in {split}")
        datasets.append({"path": f"{DEV}/{split}", "ids": ids})
    core = {"selection_uses_labels": False, "cohorts": proof, "datasets": datasets}
    F.save_json(runtime / DEV / AUDIO_JOBS, {"protocol": audio.PROTOCOL, **core})
    F.save_json(runtime / DEV / VISUAL_JOBS, core)
    print({item["path"]: len(item["ids"]) for item in datasets}, flush=True)


def save_streams(streams):
    return {**{name: builder.serial_array(streams[name]) for name in DENSE},
            **{name: streams[name].tolist() for name in (*FLAGS, "truth", "ids", "sources", "base_labels")},
            **{name: streams[name] for name in ("base_records", "window_records", "acoustic_window_records")}}


def read_temporal_development(path):
    path = Path(path)
    if path.is_dir():
        path /= OUTPUT
    document = F.read_json(path)
    if document["metadata"]["experiment_split"] != "unused_author_train_sources":
        raise ValueError("Temporal development must use the frozen additional experimental partitions")
    additions = {}
    for phase, data in document["splits"].items():
        streams = {**data, **{name: np.asarray(data[name], dtype=float) for name in DENSE},
                   **{name: np.asarray(data[name], dtype=bool) for name in FLAGS},
                   **{name: np.asarray(data[name]) for name in ("truth", "ids", "sources", "base_labels")}}
        reference, modal = streams["reference"], streams["modal"]
        whole = np.column_stack((reference, modal[:, :, 0] - modal[:, :, 1], modal[:, :, 1]))
        streams["visual"] = builder.vision.visual_properties(data["window_records"], whole)
        streams["base_seen_source"] = np.zeros(len(reference), dtype=bool)
        additions[phase] = streams
    return additions, document["metadata"]


def seed_sets(streams):
    """Record representative training/validation conflicts with an independent label."""
    scores = streams["prior"]
    gold = streams["truth"]
    prediction = scores.argmax(1)
    complete = streams["eligible"] & np.isfinite(scores).all(1)
    margin = np.sort(scores, axis=1)[:, -1] - np.sort(scores, axis=1)[:, -2]
    hard_neutral = complete & (gold == 1) & (prediction != 1)
    near_boundary_polar = complete & (gold != 1) & (gold == prediction) & (margin <= .20)
    weak_or_wrong = complete & (gold != 1) & (gold != prediction)
    subsets = {"hard_true_neutral": hard_neutral, "correct_but_small_polar_prediction_margin": near_boundary_polar,
               "incorrect_polar_prediction": weak_or_wrong}
    return {key: [{"id": id_, "truth": label, "frozen_teacher_margin": float(gap)}
                  for id_, label, gap in zip(streams["ids"][mask], gold[mask].tolist(), margin[mask], strict=True)]
            for key, mask in subsets.items()}


def assemble(runtime, prior_model, confirmation, evidence):
    directory = runtime / DEV
    original, proof = manifests(runtime)
    stack = audit.load_stack(runtime / "full", prior_model, {audit.PARENT: confirmation, audit.REPLAY.EVIDENCE: evidence})
    _, model, protected, frozen = stack
    job = F.read_json(directory / VISUAL_JOBS)
    frames = F.read_json(directory / VISUAL_RECEIPT)
    if (frames["frozen_policy_sha256"] is not None or frames["model_identity"] != model[0]["window_model_identity"]
            or frames["jobs_sha256"] != F.sha_file(directory / VISUAL_JOBS)):
        raise ValueError("Visual observations must use the same pinned model and exact extra development request")
    audio_jobs = F.read_json(directory / AUDIO_JOBS)
    if job["datasets"] != audio_jobs["datasets"] or job["selection_uses_labels"] or audio_jobs["selection_uses_labels"]:
        raise ValueError("Sound and image plans must request the same physical clips")
    dev_audio_identity = F.read_json(runtime / "cmma-segment-acoustic-development" / "development-acoustic-evidence.json")["model_identity"]
    acoustic = audio.verify_receipt(directory / AUDIO_JOBS, directory / AUDIO_RECEIPT, identity=dev_audio_identity)
    visual_inputs = {part["path"]: part["rows"] for part in frames["datasets"]}
    expected_ids = {part["path"]: part["ids"] for part in job["datasets"]}
    if (set(expected_ids) != set(visual_inputs) or len(visual_inputs) != len(frames["datasets"])
            or any([row["id"] for row in rows] != expected_ids[key] for key, rows in visual_inputs.items())):
        raise ValueError("Visual receipt changed the exact eligibility of the acquired videos")
    groups, seeds = {}, {}
    for phase in PHASES:
        key = f"{DEV}/{phase}"
        folder = directory / phase
        report = F.read_json(folder / "report.json")
        frame_windows = audit.check_visual_windows(folder, original[phase], visual_inputs[key])
        audio.verify_physical(folder, acoustic[key], frame_windows)
        blocks = F.robust.original_blocks(folder, report)
        raw, _ = F.robust.robust_predict(blocks, F.robust.WHOLE["complete"], frozen)
        released = F.supported.infer(blocks, raw["teacher"], protected)
        streams = builder.current_cohort(folder, report, blocks, released, model, protected["experts"], frame_windows)
        streams["acoustic_window_records"] = [acoustic[key].get(id_) for id_ in streams["ids"]]
        proof[phase]["valid_two_visual"] = int(streams["visual"]["available"].sum())
        proof[phase]["valid_two_acoustic"] = sum(row is not None and all(w["emotion2vec_scores"] is not None for w in row["windows"])
                                                  for row in streams["acoustic_window_records"])
        seeds[phase] = seed_sets(streams)
        groups[phase] = save_streams(streams)
        print(phase, proof[phase], {kind: len(rows) for kind, rows in seeds[phase].items()}, flush=True)
    metadata = {"experiment_split": "unused_author_train_sources", "splits": proof,
                "feature_audit_sha256": F.sha_file(directory / "feature-audit.json"),
                "source_split_audit_sha256": F.sha_file(directory / "source-split-audit.json"),
                "visual_model_sha256": F.sha_file(prior_model), "audio_receipt_sha256": F.sha_file(directory / AUDIO_RECEIPT),
                "visual_receipt_sha256": F.sha_file(directory / VISUAL_RECEIPT),
                "reserve_selection_sha256": F.sha_file(runtime / HELDOUT / "selection.json"),
                "label_names": list(F.LABELS)}
    F.save_json(directory / OUTPUT, {"metadata": metadata, "splits": groups})
    F.save_json(directory / SEEDS, {"definition": "clip posterior margin, not author intensity",
                                   "source_sha256": F.sha_file(directory / OUTPUT), "splits": seeds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "visual", "acoustic", "assemble"))
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--prior-model", type=Path)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    root = args.runtime.resolve()
    directory = root / DEV
    with threadpool_limits(limits=4, user_api="blas"):
        if args.action == "plan":
            return plan(root)
        if args.action == "assemble":
            if not all((args.prior_model, args.confirmation, args.evidence)):
                parser.error("Assembly requires frozen visual and whole-clip predecessors")
            return assemble(root, args.prior_model, args.confirmation, args.evidence)
        visual.DEV_ROOTS.add(DEV)
        specialist = root / "full/teacher-timeline/timeline-fusion.json"
        if args.action == "visual":
            return visual.extract(root, directory / VISUAL_JOBS, directory / VISUAL_RECEIPT, None, specialist, 6)
        return audio.extract(root, directory / AUDIO_JOBS, directory / AUDIO_RECEIPT, None,
                             root.parents[1] / "models", specialist, "cuda", 8)


if __name__ == "__main__":
    main()
