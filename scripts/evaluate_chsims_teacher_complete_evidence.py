"""Replay the complete-input evidence review on the six original cohorts."""

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_complete_intensity as intensity
from scripts import chsims_teacher_complete_weak as weak
from scripts import evaluate_chsims_teacher_complete_weak as previous


CANDIDATE = "evidence_intensity"
WEAK = "weak_intensity"
ARMS = (*previous.ARMS[:4], CANDIDATE, *previous.ARMS[4:])
FROZEN = previous.frozen
WEAK_RESULTS = ROOT / "docs/results/chsims-teacher-complete-weak.json"


def validate_weak_results(document, weak_path, previous_results):
    if (document["released_commit"] != intensity.RELEASE
            or document["model_sha256"] != FROZEN.sha_file(weak_path)
            or document["previous_results_sha256"] != FROZEN.sha_file(previous_results)
            or set(document["cohorts"]) != set(FROZEN.TEST_GROUPS)
            or set(document["cases"]) != set(FROZEN.CASES)):
        raise ValueError("The weak candidate and its archived comparison must agree")


def append_scores(cases, rows, indices, archive, complete, controls, weak_cases, group):
    truth = FROZEN.numbers(rows, "full")[indices]
    for name, case in cases.items():
        for arm in previous.ARMS:
            FROZEN.verify_measures(case["metrics"][arm], weak_cases[name]["metrics"][arm],
                                   f"weak-results/{group}/{name}/{arm}")
        published = archive[name]["teacher"]
        scores = complete[CANDIDATE] if name == "complete" else published
        references = {previous.PUBLISHED: published, FROZEN.BASE: controls[name][FROZEN.BASE],
                      previous.PREVIOUS: complete[previous.PREVIOUS] if name == "complete" else published,
                      WEAK: complete[WEAK] if name == "complete" else published}
        values = np.array([FROZEN.CLASSES.index(label) for label in scores], dtype=int)[indices]
        metrics = FROZEN.measures(FROZEN.confusion(truth, values))
        case["metrics"][CANDIDATE] = metrics
        same = np.array_equal(np.asarray(scores)[indices], np.asarray(published)[indices])
        case["same_predictions_as_published"][CANDIDATE] = bool(same)
        if name != "complete" and not same:
            raise ValueError(f"An evidence review changed archived samples in {group}/{name}")
        for column, reference in {**previous.REFERENCE_ARMS, "paired_vs_weak_intensity": WEAK}.items():
            chosen = references[reference]
            old_values = np.array([FROZEN.CLASSES.index(label) for label in chosen], dtype=int)[indices]
            pair = FROZEN.paired(truth, old_values, values, case["metrics"][reference], metrics)
            if name == "complete":
                audited = FROZEN.compare(rows, "full", chosen, scores, indices)
                if any(pair[key] != audited[key] for key in ("corrected", "regressed")):
                    raise ValueError("Independent paired counts disagree")
                key = "candidate_minus_reference_95_source_bootstrap"
                pair[key] = audited[key]
            case.setdefault(column, {})[CANDIDATE] = pair
    return cases


def summarize(cohorts):
    outcome = previous.pooled(cohorts)
    reports = [cohorts[group]["cases"]["complete"] for group in FROZEN.DISJOINT_GROUPS]
    scores = [case["metrics"][CANDIDATE] for case in reports]
    combined = FROZEN.measures(np.asarray([entry["confusion"] for entry in scores]).sum(0))
    combined["sample_weighted_macro_f1"] = float(np.average([entry["macro_f1"] for entry in scores],
                                                           weights=[case["n"] for case in reports]))
    outcome["metrics"][CANDIDATE] = combined
    return outcome


def gate(cohorts, nonoverlap):
    result = previous.gate(cohorts, nonoverlap, CANDIDATE)
    checks = result["checks"]
    del checks["official_negative_recall_at_least_421"]
    official = cohorts["official"]["cases"]["complete"]["metrics"][CANDIDATE]
    checks["official_negative_recall_at_least_422"] = official["recall"]["negative"]["hits"] >= 422
    result["passed"] = all(checks.values()) and all(all(items.values()) for items in result["per_cohort"].values())
    return result


def evaluate(cache, meta, model_path, weak_path, previous_path, weak_results, previous_results, output):
    from scripts import chsims_teacher_complete_evidence as evidence

    original = cache / "missing-evidence/fusion-heads.json"
    robustness = FROZEN.read_json(original)
    model = evidence.load_model(model_path, original)
    weak_model = weak.load_model(weak_path, original)
    prior_model = intensity.load_model(previous_path, original)
    config = model[0]
    weak_hash = FROZEN.sha_file(weak_path)
    metadata_hash = FROZEN.sha_file(meta)
    development_hashes = {split: FROZEN.sha_file(cache / f"evaluation-{split}.json") for split in ("train", "valid")}
    for snapshot in (config, weak_model[0], prior_model[0]):
        if snapshot["metadata_sha256"] != metadata_hash or snapshot["development_hashes"] != development_hashes:
            raise ValueError("Fusion provenance differs from the original development annotations")
    if config["weak_model_sha256"] != weak_hash:
        raise ValueError("The evidence review must retain its frozen weak-intensity model")
    if prior_model[0]["implementation"] != FROZEN.sha_file(Path(intensity.__file__)):
        raise ValueError("The archived intensity model requires its original scoring implementation")
    weak_report = FROZEN.read_json(weak_results)
    old_report = FROZEN.read_json(previous_results)
    previous.validate_prior_results(old_report, previous_path)
    validate_weak_results(weak_report, weak_path, previous_results)
    protected = FROZEN.supported.load(cache)
    official = FROZEN.read_full_report(cache, "test")
    development = [row for split in ("train", "valid") for row in FROZEN.read_full_report(cache, split)["rows"]]
    if {row["id"] for row in development} & {row["id"] for row in official["rows"]}:
        raise ValueError("The official test includes a development clip")
    official_groups = FROZEN.group_ids(official["rows"])
    unseen = np.flatnonzero(~np.isin(official_groups, np.unique(FROZEN.group_ids(development))))
    if (len(official_groups), len(unseen)) != (1034, 190) or official["models"] != robustness["models"]:
        raise ValueError("Expected the unchanged official and held-source cohorts")
    datasets = {"official": (cache, "chsims", official, None)}
    for group, (folder, prefix, count) in FROZEN.EXTERNAL.items():
        dataset = cache.parent / folder
        report, manifest = FROZEN.read_external(dataset, count)
        datasets[group] = (dataset, prefix, report, manifest)
    seen_sources, seen_media = set(official_groups), set()
    cohorts, provenance = {}, {}
    strength = None
    for group, (dataset, prefix, report, manifest) in datasets.items():
        rows = report["rows"]
        if FROZEN.sha_file(FROZEN.ASSET) != report["models"]["baseline"]["classifier_sha256"]:
            raise ValueError("The no-large-model comparison must use the frozen desktop asset")
        if manifest is not None:
            sources = set(FROZEN.group_ids(rows))
            files = {row["raw_sha256"] for row in manifest["rows"]}
            if len(sources) != len(rows) or len(files) != len(rows) or seen_sources & sources or seen_media & files:
                raise ValueError(f"Expected disjoint external conversation sources and clips in {group}")
            seen_sources.update(sources)
            seen_media.update(files)
        archive, archive_hash = FROZEN.read_archive(dataset, report)
        references = FROZEN.tracked_reference(prefix, report)
        blocks, released = FROZEN.frozen_scores(dataset, report, archive, robustness, protected)
        preceding, previous_active = intensity.infer_complete(blocks, released, prior_model, protected["experts"])
        guarded, weak_active = weak.infer_complete(blocks, released, weak_model, protected["experts"])
        candidate, active = evidence.infer_complete(blocks, released, model, protected["experts"])
        if set(candidate) != {CANDIDATE}:
            raise ValueError("Expected the frozen evidence-intensity candidate")
        full = previous.validate_scope(blocks, released, candidate, active)
        if not np.array_equal(previous_active, full) or not np.array_equal(weak_active, full):
            raise ValueError("All fusion revisions must keep their original physical complete-input mask")
        controls = FROZEN.replay(dataset, rows)
        scores = {previous.PUBLISHED: released, previous.PREVIOUS: preceding["intensity"], **guarded, **candidate}
        complete = {arm: FROZEN.labels(values) for arm, values in scores.items() if arm != previous.PUBLISHED}
        groups = {group: np.arange(len(rows))}
        if group == "official":
            groups["unseen_sources"] = unseen
            target = intensity.read_strength(meta, "test", official)
            strength = FROZEN.summarize_strength(target, scores, full)
        for name, indices in groups.items():
            fingerprint = FROZEN.id_digest([rows[i] for i in indices])
            archived_old, archived_weak = (document["cohorts"][name] for document in (old_report, weak_report))
            for archived in (archived_old, archived_weak):
                if archived["test_ids_sha256"] != fingerprint or archived["n"] != len(indices):
                    raise ValueError(f"The previous comparisons used different video IDs in {name}")
            reference_group = name if group == "official" else "external"
            cases = previous.score_cases(rows, indices, archive, complete, controls, references, archived_old, reference_group)
            append_scores(cases, rows, indices, archive, complete, controls, archived_weak["cases"], name)
            cohorts[name] = {"n": len(indices), "sources": len(np.unique(FROZEN.group_ids(rows)[indices])),
                             "test_ids_sha256": fingerprint, "actual_complete": int(np.isin(indices, full).sum()),
                             "scope_rows": int(np.isin(indices, active).sum()), "cases": cases}
        provenance[group] = {"prediction_archive_sha256": archive_hash, "tracked_metrics_verified": references is not None,
                             "previous_metrics_verified": True, "weak_metrics_verified": True,
                             "report_sha256": FROZEN.sha_file(dataset / ("evaluation-test.json" if group == "official" else "report.json")),
                             "cohort_manifest_sha256": None if manifest is None else FROZEN.sha_file(dataset / "cohort.json")}
        print(f"Replayed {group} ({len(rows)} clips, {len(FROZEN.CASES)} conditions)", flush=True)
    nonoverlap = summarize(cohorts)
    check = gate(cohorts, nonoverlap)
    FROZEN.save_json(output, {"released_commit": intensity.RELEASE, "model_sha256": FROZEN.sha_file(model_path),
                             "weak_model_sha256": weak_hash, "previous_model_sha256": FROZEN.sha_file(previous_path),
                             "weak_results_sha256": FROZEN.sha_file(weak_results),
                             "previous_results_sha256": FROZEN.sha_file(previous_results),
                             "metadata_sha256": metadata_hash, "provenance": provenance, "arms": list(ARMS),
                             "cases": list(FROZEN.CASES), "cohorts": cohorts, "development": config.get("development"),
                             "development_counts": config.get("development_counts"), "settings": config.get("settings"),
                             "rule": config.get("rule"), "model_config": config, "strength": strength,
                             "nonoverlap": nonoverlap, "release_gate": {CANDIDATE: check}})
    print({CANDIDATE: check["passed"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--weak-model", type=Path, required=True)
    parser.add_argument("--previous-model", type=Path, required=True)
    parser.add_argument("--weak-results", type=Path, default=WEAK_RESULTS)
    parser.add_argument("--previous-results", type=Path, default=previous.PREVIOUS_RESULTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        evaluate(args.cache, args.meta, args.model, args.weak_model, args.previous_model,
                 args.weak_results, args.previous_results, args.output)


if __name__ == "__main__":
    main()
