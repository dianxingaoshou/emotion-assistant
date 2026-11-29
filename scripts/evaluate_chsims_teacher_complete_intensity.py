"""Replay a frozen complete-input fusion candidate on the six original cohorts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emotion_assistant.foundation_fusion import ASSET
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import chsims_teacher_robustness as robust
from scripts import chsims_teacher_supported_review as supported
from scripts.benchmark_chsims_teacher import save_json, scores_from_confusion
from scripts.chsims_teacher_cross_source import group_ids, labels
from scripts.chsims_teacher_data import LABELS, sha_file
from scripts.chsims_teacher_supervision import compare, numbers, read_full_report
from scripts.chsims_teacher_timeline import DIRECTORY
from scripts.evaluate_chsims_teacher_desktop_control import BASE, CHARACTER, CHARACTER_FIXED, replay
from scripts.evaluate_chsims_teacher_refinement import CASES


CANDIDATES = ("classification", "intensity", "intensity_review")
MATCHED = "classification_matched"
COMPLETE_ARMS = ("classification", MATCHED, "intensity", "intensity_review")
ARMS = ("published", *COMPLETE_ARMS, BASE, CHARACTER, CHARACTER_FIXED, "desktop_fixed_v1", "minicpm_audio_hybrid")
CLASSES = (*LABELS, "abstain")
CASE_ARCHIVE = "acoustic-overlap-review-test-predictions.json"
TEST_GROUPS = ("official", "unseen_sources", "cmma_120", "cmma_150", "cmma_326", "cmma_60")
DISJOINT_GROUPS = ("official", *TEST_GROUPS[2:])
EXTERNAL = {
    "cmma_120": ("cmma-timeline", "cmma", 120),
    "cmma_150": ("cmma-source-review", "cmma-fresh", 150),
    "cmma_326": ("cmma-all-unseen", "cmma-expanded", 326),
    "cmma_60": ("cmma-untouched", None, 60),
}


def read_json(path):
    return json.loads(path.read_text("utf8"))


def id_digest(rows):
    return hashlib.sha256("\n".join(row["id"] for row in rows).encode()).hexdigest()


def read_external(dataset, expected_size):
    report = read_json(dataset / "report.json")
    manifest = read_json(dataset / "cohort.json")
    rows = report["rows"]
    reference = [(row["id"], row["truth"]) for row in manifest["rows"]]
    if (len(rows) != expected_size or reference != [(row["id"], row["truth"]) for row in rows]
            or manifest["labels_sha256"] != report["meta_sha256"]):
        raise ValueError(f"Cohort labels, membership or order changed in {dataset}")
    return report, manifest


def read_archive(dataset, report):
    path = dataset / DIRECTORY / CASE_ARCHIVE
    archived = read_json(path)
    rows = report["rows"]
    ids = [row["id"] for row in rows]
    if (archived["ids"] != ids or len(set(ids)) != len(ids) or set(archived["cases"]) != set(CASES)
            or id_digest(rows) != report["selected_ids_sha256"]):
        raise ValueError(f"Frozen prediction cases or test IDs changed in {dataset}")
    for name, case in archived["cases"].items():
        if any(len(values) != len(rows) or set(values) - set(CLASSES) for values in case.values()):
            raise ValueError(f"Invalid frozen predictions in {dataset}/{name}")
    return archived["cases"], sha_file(path)


def measures(matrix):
    n = int(matrix.sum())
    hit = matrix[:, :3].diagonal()
    true = matrix.sum(1)
    predicted = matrix[:, :3].sum(0)
    accuracy, f1 = scores_from_confusion(matrix)
    abstain = int(matrix[:, 3].sum())
    correct = int(hit.sum())
    return {"accuracy": float(accuracy), "macro_f1": float(f1), "correct": correct, "abstain": abstain,
            "wrong": n - correct - abstain, "coverage": 1. - abstain / n, "confusion": matrix.tolist(),
            "recall": {label: {"hits": int(hit[j]), "total": int(true[j])} for j, label in enumerate(LABELS)},
            "precision": {label: {"hits": int(hit[j]), "total": int(predicted[j])} for j, label in enumerate(LABELS)}}


def confusion(truth, predictions):
    return np.bincount(4 * truth + predictions, minlength=12).reshape(3, 4)


def paired(truth, old, new, before, after):
    right, updated = old == truth, new == truth
    corrected = int(np.count_nonzero(updated & ~right))
    regressed = int(np.count_nonzero(right & ~updated))
    return {"corrected": corrected, "regressed": regressed, "net_correct": corrected - regressed,
            "changed": int(np.count_nonzero(old != new)), "accuracy_delta": after["accuracy"] - before["accuracy"],
            "macro_f1_delta": after["macro_f1"] - before["macro_f1"]}


def tracked_reference(prefix, report):
    if prefix is None:
        return None
    directory = ROOT / "docs/results"
    teacher = read_json(directory / f"{prefix}-teacher-acoustic-overlap-review.json")
    desktop = read_json(directory / f"{prefix}-teacher-no-llm-desktop.json")
    for reference in (teacher, desktop):
        if (reference["test_ids_sha256"] != report["selected_ids_sha256"]
                or reference["metadata_sha256"] != report["meta_sha256"] or set(reference["cases"]) != set(CASES)):
            raise ValueError(f"Tracked experiment provenance differs for {prefix}")
    return teacher, desktop


def verify_measures(observed, expected, location):
    if (any(observed[k] != expected[k] for k in ("correct", "abstain", "confusion", "recall"))
            or any(abs(observed[k] - expected[k]) > 1e-12 for k in ("accuracy", "macro_f1"))):
        raise ValueError(f"Frozen prediction replay disagrees with tracked metrics for {location}")


def score_cases(rows, indices, archive, complete, desktops, reference, reference_group):
    truth = numbers(rows, "full")[indices]
    cases = {}
    for case, baseline in archive.items():
        predictions = {"published": baseline["teacher"], **desktops[case],
                       **{arm: baseline[arm] for arm in ("desktop_fixed_v1", "minicpm_audio_hybrid")}}
        predictions.update(complete if case == "complete" else dict.fromkeys(COMPLETE_ARMS, predictions["published"]))
        if case == "no_evidence" and any(set(value) != {"abstain"} for value in predictions.values()):
            raise ValueError("A system produced an emotion prediction from empty evidence")
        encoded = {arm: np.array([CLASSES.index(lab) for lab in predictions[arm]], dtype=int)[indices] for arm in ARMS}
        metrics = {arm: measures(confusion(truth, values)) for arm, values in encoded.items()}
        if reference is not None:
            teacher, desktop = (values["cases"][case][reference_group]["metrics"] for values in reference)
            for arm in ("published", "desktop_fixed_v1", "minicpm_audio_hybrid"):
                expected = teacher["teacher" if arm == "published" else arm]
                verify_measures(metrics[arm], expected, f"{reference_group}/{case}/{arm}")
            for arm in (BASE, CHARACTER, CHARACTER_FIXED):
                verify_measures(metrics[arm], desktop[arm], f"{reference_group}/{case}/{arm}")
        comparisons = {}
        for reference_arm in ("published", BASE):
            deltas = {arm: paired(truth, encoded[reference_arm], encoded[arm], metrics[reference_arm], metrics[arm])
                      for arm in ARMS if arm != reference_arm}
            if case == "complete":
                for arm in COMPLETE_ARMS:
                    delta = compare(rows, "full", predictions[reference_arm], predictions[arm], indices)
                    if any(deltas[arm][k] != delta[k] for k in ("corrected", "regressed")):
                        raise ValueError("Independent paired counts disagree")
                    key = "candidate_minus_reference_95_source_bootstrap"
                    deltas[arm][key] = delta[key]
            comparisons["paired_vs_published" if reference_arm == "published" else "paired_vs_base_desktop"] = deltas
        unchanged = {arm: bool(np.array_equal(encoded[arm], encoded["published"])) for arm in COMPLETE_ARMS}
        if case != "complete" and not all(unchanged.values()):
            raise ValueError(f"Complete-only evaluation changed missing-input predictions in {case}")
        cases[case] = {"n": len(indices), "metrics": metrics, "same_predictions_as_published": unchanged, **comparisons}
    return cases


def frozen_scores(dataset, report, archive, frozen, protected):
    blocks = robust.original_blocks(dataset, report)
    baseline, _ = robust.robust_predict(blocks, robust.WHOLE["complete"], frozen)
    released = supported.infer(blocks, baseline["teacher"], protected)
    if labels(released) != archive["complete"]["teacher"]:
        raise ValueError(f"Reconstructed complete probabilities disagree with archived labels in {dataset}")
    return blocks, released


def summarize_strength(target, scores, active):
    shared = np.logical_and.reduce([np.isfinite(values).all(1) for values in scores.values()])
    full = shared.copy()
    full[:] = False
    full[active] = shared[active]
    return {key: {arm: intensity.evaluate_strength(target[mask], intensity.strength(values[mask]))
                  for arm, values in scores.items()}
            for key, mask in (("official", shared), ("official_full_mask", full))}


def summarize_nonoverlap(cohorts):
    reports = [cohorts[group]["cases"]["complete"] for group in DISJOINT_GROUPS]
    metrics = {}
    for arm in ARMS:
        items = [report["metrics"][arm] for report in reports]
        combined = measures(np.asarray([entry["confusion"] for entry in items]).sum(0))
        combined["sample_weighted_macro_f1"] = float(np.average([entry["macro_f1"] for entry in items],
                                                               weights=[report["n"] for report in reports]))
        metrics[arm] = combined
    return {"groups": list(DISJOINT_GROUPS), "n": sum(report["n"] for report in reports), "metrics": metrics}


def gate(cohorts, nonoverlap, arm):
    report = {key: cohort["cases"]["complete"]["metrics"] for key, cohort in cohorts.items()}
    official = report["official"]
    prior, candidate = (official[item] for item in ("published", arm))
    checks = {
        "official_correct_improves": candidate["correct"] > prior["correct"],
        "official_macro_f1_improves": candidate["macro_f1"] > prior["macro_f1"] + 1e-12,
        "official_neutral_recall_improves": candidate["recall"]["neutral"]["hits"] > prior["recall"]["neutral"]["hits"],
        "official_each_recall_no_regression": all(candidate["recall"][label]["hits"] >= prior["recall"][label]["hits"]
                                                  for label in LABELS),
        "nonoverlap_accuracy_improves": nonoverlap["metrics"][arm]["correct"] > nonoverlap["metrics"]["published"]["correct"],
        "nonoverlap_macro_f1_improves": nonoverlap["metrics"][arm]["macro_f1"] >
        nonoverlap["metrics"]["published"]["macro_f1"] + 1e-12,
        "missing_predictions_exact": all(case["same_predictions_as_published"][arm] for cohort in cohorts.values()
                                         for name, case in cohort["cases"].items() if name != "complete"),
    }
    per_cohort = {}
    for group in TEST_GROUPS[1:]:
        old, new = report[group]["published"], report[group][arm]
        per_cohort[group] = {**{key + "_no_regression": new[key] >= old[key] - 1e-12 for key in ("accuracy", "macro_f1")},
                             **{label + "_recall_no_regression": new["recall"][label]["hits"] >= old["recall"][label]["hits"]
                                for label in LABELS}}
    return {"passed": all(checks.values()) and all(all(items.values()) for items in per_cohort.values()),
            "checks": checks, "per_cohort": per_cohort}


def with_matched_classification(model):
    config, scales, weights = model
    settings = config["settings"]
    classification, strength = (settings[arm] for arm in ("classification", "intensity"))
    if classification["penalty"] != strength["penalty"]:
        raise ValueError("The frozen CE weights do not match the intensity arm's regularization")
    matched = {**classification, "share": strength["share"]}
    return {**config, "settings": {**settings, MATCHED: matched}}, scales, {**weights, MATCHED: weights["classification"]}


def evaluate(cache, meta, model_path, output):
    original = cache / "missing-evidence/fusion-heads.json"
    frozen = read_json(original)
    model = with_matched_classification(intensity.load_model(model_path, original))
    config = model[0]
    if config["metadata_sha256"] != sha_file(meta):
        raise ValueError("The strength metadata differs from the registered training snapshot")
    protected = supported.load(cache)
    official = read_full_report(cache, "test")
    development = [row for split in ("train", "valid") for row in read_full_report(cache, split)["rows"]]
    if set(row["id"] for row in official["rows"]) & {row["id"] for row in development}:
        raise ValueError("Frozen evaluation overlaps development IDs")
    official_indices = np.arange(len(official["rows"]))
    unseen = np.flatnonzero(~np.isin(group_ids(official["rows"]), np.unique(group_ids(development))))
    if (len(official_indices), len(unseen)) != (1034, 190) or official["models"] != frozen["models"]:
        raise ValueError("Expected the original official group, source-held subset and extractors")
    reports = {"official": (cache, "chsims", official, None)}
    for group, (folder, prefix, size) in EXTERNAL.items():
        dataset = cache.parent / folder
        report, manifest = read_external(dataset, size)
        reports[group] = (dataset, prefix, report, manifest)
    cohorts, provenance = {}, {}
    observed_sources, observed_files = set(), set()
    strength_metrics = None
    for group, (dataset, prefix, report, manifest) in reports.items():
        rows = report["rows"]
        if sha_file(ASSET) != report["models"]["baseline"]["classifier_sha256"]:
            raise ValueError("No-large-model desktop controls must use the published v1 weights")
        if manifest is not None:
            sources = set(group_ids(rows))
            files = {row["raw_sha256"] for row in manifest["rows"]}
            if observed_sources & sources or observed_files & files or len(sources) != len(rows) or len(files) != len(rows):
                raise ValueError(f"External source videos are not disjoint in {group}")
            observed_sources.update(sources)
            observed_files.update(files)
        archive, archive_hash = read_archive(dataset, report)
        tracked = tracked_reference(prefix, report)
        blocks, released = frozen_scores(dataset, report, archive, frozen, protected)
        candidate, active = intensity.infer_complete(blocks, released, model, protected["experts"])
        if set(candidate) != set(COMPLETE_ARMS):
            raise ValueError("Expected the frozen classification controls, intensity and ambiguity-review arms")
        inactive = np.ones(len(rows), dtype=bool)
        inactive[active] = False
        if any(not np.array_equal(scores[inactive], released[inactive], equal_nan=True) for scores in candidate.values()):
            raise ValueError("A complete-input head changed a naturally incomplete clip")
        complete = {arm: labels(scores) for arm, scores in candidate.items()}
        controls = replay(dataset, rows)
        groups = {group: np.arange(len(rows))}
        if group == "official":
            target = intensity.read_strength(meta, "test", official)
            strength_metrics = summarize_strength(target, {"published": released, **candidate}, active)
            groups["unseen_sources"] = unseen
        for label, indices in groups.items():
            reference_group = label if group == "official" else "external"
            cohorts[label] = {"n": len(indices), "sources": len(np.unique(group_ids(rows)[indices])),
                              "test_ids_sha256": id_digest([rows[i] for i in indices]),
                              "actual_complete": int(np.isin(indices, active).sum()),
                              "cases": score_cases(rows, indices, archive, complete, controls, tracked, reference_group)}
        provenance[group] = {"prediction_archive_sha256": archive_hash, "tracked_metrics_verified": tracked is not None,
                             "report_sha256": sha_file(dataset / ("evaluation-test.json" if group == "official" else "report.json")),
                             "cohort_manifest_sha256": None if manifest is None else sha_file(dataset / "cohort.json")}
        print(f"Replayed {group} ({len(rows)} clips, {len(CASES)} conditions)", flush=True)
    nonoverlap = summarize_nonoverlap(cohorts)
    release_gate = {arm: gate(cohorts, nonoverlap, arm) for arm in CANDIDATES}
    save_json(output, {"released_commit": intensity.RELEASE, "model_sha256": sha_file(model_path),
                       "metadata_sha256": sha_file(meta), "provenance": provenance, "arms": list(ARMS),
                       "cases": list(CASES), "cohorts": cohorts, "development": config["development"],
                       "development_counts": config["development_counts"], "settings": config["settings"],
                       "review": config["review"],
                       "strength": strength_metrics, "nonoverlap": nonoverlap, "release_gate": release_gate})
    print({arm: result["passed"] for arm, result in release_gate.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        evaluate(args.cache, args.meta, args.model, args.output)


if __name__ == "__main__":
    main()
