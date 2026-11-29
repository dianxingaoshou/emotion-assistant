"""Replay protected weak-evidence fusion on the six frozen video cohorts."""

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_complete_intensity as previous_intensity
from scripts import evaluate_chsims_teacher_complete_intensity as frozen


CANDIDATES = ("weak_classification", "weak_intensity")
PREVIOUS = "previous_intensity"
PUBLISHED = "published"
DESKTOP = (frozen.BASE, frozen.CHARACTER, frozen.CHARACTER_FIXED, "desktop_fixed_v1", "minicpm_audio_hybrid")
ARMS = (PUBLISHED, PREVIOUS, *CANDIDATES, *DESKTOP)
REFERENCE_ARMS = {"paired_vs_published": PUBLISHED, "paired_vs_previous_intensity": PREVIOUS,
                  "paired_vs_base_desktop": frozen.BASE}
PREVIOUS_RESULTS = ROOT / "docs/results/chsims-teacher-complete-intensity.json"


def validate_prior_results(document, model):
    if (document["released_commit"] != previous_intensity.RELEASE
            or document["model_sha256"] != frozen.sha_file(model)
            or set(document["cohorts"]) != set(frozen.TEST_GROUPS)
            or set(document["cases"]) != set(frozen.CASES)):
        raise ValueError("The previous intensity model and its archived comparison artifact must agree")


def verify_references(case, metrics, tracked, previous, reference_group):
    old = previous["cases"][case]["metrics"]
    for arm in (PUBLISHED, PREVIOUS, *DESKTOP):
        previous_arm = "intensity" if arm == PREVIOUS else arm
        frozen.verify_measures(metrics[arm], old[previous_arm], f"previous-results/{reference_group}/{case}/{arm}")
    if tracked is None:
        return
    teacher, desktop = (value["cases"][case][reference_group]["metrics"] for value in tracked)
    for arm in (PUBLISHED, "desktop_fixed_v1", "minicpm_audio_hybrid"):
        tracked_arm = "teacher" if arm == PUBLISHED else arm
        frozen.verify_measures(metrics[arm], teacher[tracked_arm], f"tracked-teacher/{reference_group}/{case}/{arm}")
    for arm in (frozen.BASE, frozen.CHARACTER, frozen.CHARACTER_FIXED):
        frozen.verify_measures(metrics[arm], desktop[arm], f"tracked-desktop/{reference_group}/{case}/{arm}")


def score_cases(rows, indices, archive, complete, controls, tracked, previous, reference_group):
    truth = frozen.numbers(rows, "full")[indices]
    result = {}
    for name, baseline in archive.items():
        predictions = {PUBLISHED: baseline["teacher"], **controls[name],
                       **{arm: baseline[arm] for arm in ("desktop_fixed_v1", "minicpm_audio_hybrid")}}
        alternatives = {PREVIOUS: complete[PREVIOUS], **{arm: complete[arm] for arm in CANDIDATES}}
        if name != "complete":
            alternatives = dict.fromkeys(alternatives, predictions[PUBLISHED])
        predictions.update(alternatives)
        if name == "no_evidence" and any(set(values) != {"abstain"} for values in predictions.values()):
            raise ValueError("A complete-input arm guessed when all three channels were absent")
        encoded = {arm: np.array([frozen.CLASSES.index(label) for label in predictions[arm]], dtype=int)[indices]
                   for arm in ARMS}
        metrics = {arm: frozen.measures(frozen.confusion(truth, values)) for arm, values in encoded.items()}
        verify_references(name, metrics, tracked, previous, reference_group)
        same = {arm: bool(np.array_equal(encoded[arm], encoded[PUBLISHED])) for arm in (PREVIOUS, *CANDIDATES)}
        if name != "complete" and not all(same.values()):
            raise ValueError(f"The complete-input review changed missing-case predictions in {name}")
        comparisons = {}
        for column, reference in REFERENCE_ARMS.items():
            deltas = {arm: frozen.paired(truth, encoded[reference], encoded[arm], metrics[reference], metrics[arm])
                      for arm in ARMS if arm != reference}
            if name == "complete":
                for arm in CANDIDATES:
                    checked = frozen.compare(rows, "full", predictions[reference], predictions[arm], indices)
                    if any(deltas[arm][key] != checked[key] for key in ("corrected", "regressed")):
                        raise ValueError("Independent paired counts disagree")
                    key = "candidate_minus_reference_95_source_bootstrap"
                    deltas[arm][key] = checked[key]
            comparisons[column] = deltas
        result[name] = {"n": len(indices), "metrics": metrics, "same_predictions_as_published": same, **comparisons}
    return result


def pooled(cohorts):
    reports = [cohorts[group]["cases"]["complete"] for group in frozen.DISJOINT_GROUPS]
    metrics = {}
    weights = [report["n"] for report in reports]
    for arm in ARMS:
        members = [report["metrics"][arm] for report in reports]
        combined = frozen.measures(np.asarray([entry["confusion"] for entry in members]).sum(0))
        combined["sample_weighted_macro_f1"] = float(np.average([entry["macro_f1"] for entry in members], weights=weights))
        metrics[arm] = combined
    return {"groups": list(frozen.DISJOINT_GROUPS), "n": sum(weights), "metrics": metrics}


def recall_hits(metrics):
    return [metrics["recall"][label]["hits"] for label in frozen.LABELS]


def gate(cohorts, nonoverlap, arm):
    reports = {name: item["cases"]["complete"]["metrics"] for name, item in cohorts.items()}
    before, after = (reports["official"][name] for name in (PUBLISHED, arm))
    if before["correct"] != 806 or recall_hits(before) != [421, 43, 342] or reports["cmma_60"][PUBLISHED]["correct"] != 33:
        raise ValueError("Release constraints must use the frozen published baseline counts")
    grouped = nonoverlap["metrics"]
    checks = {
        "official_correct_over_806": after["correct"] > 806,
        "official_macro_f1_improves": after["macro_f1"] > before["macro_f1"] + 1e-12,
        "official_negative_recall_at_least_421": after["recall"]["negative"]["hits"] >= 421,
        "official_neutral_recall_at_least_43": after["recall"]["neutral"]["hits"] >= 43,
        "official_positive_recall_at_least_342": after["recall"]["positive"]["hits"] >= 342,
        "independent_60_correct_at_least_33": reports["cmma_60"][arm]["correct"] >= 33,
        "nonoverlap_accuracy_improves": grouped[arm]["correct"] > grouped[PUBLISHED]["correct"],
        "nonoverlap_macro_f1_improves": grouped[arm]["macro_f1"] > grouped[PUBLISHED]["macro_f1"] + 1e-12,
        "missing_predictions_exact": all(case["same_predictions_as_published"][arm] for cohort in cohorts.values()
                                         for name, case in cohort["cases"].items() if name != "complete"),
    }
    per_cohort = {}
    for group, report in reports.items():
        if group == "official":
            continue
        before, after = report[PUBLISHED], report[arm]
        per_cohort[group] = {**{key + "_no_regression": after[key] >= before[key] - 1e-12 for key in ("accuracy", "macro_f1")},
                             **{label + "_recall_no_regression": after["recall"][label]["hits"] >= before["recall"][label]["hits"]
                                for label in frozen.LABELS}}
    return {"passed": all(checks.values()) and all(all(items.values()) for items in per_cohort.values()),
            "checks": checks, "per_cohort": per_cohort}


def validate_scope(blocks, released, candidates, active):
    full = frozen.robust.observed_mask(blocks) == frozen.robust.WHOLE["complete"]
    selected = np.zeros(len(released), dtype=bool)
    selected[active] = True
    if np.any(selected & ~full):
        raise ValueError("The weak-evidence review selected a naturally missing input")
    for scores in candidates.values():
        if scores.shape != released.shape or not np.array_equal(scores[~selected], released[~selected], equal_nan=True):
            raise ValueError("A weak-input candidate changed scores outside its frozen scope")
    return np.flatnonzero(full)


def evaluate(cache, meta, model_path, previous_path, previous_results, output):
    from scripts import chsims_teacher_complete_weak as weak

    original = cache / "missing-evidence/fusion-heads.json"
    robustness = frozen.read_json(original)
    model = weak.load_model(model_path, original)
    old_model = previous_intensity.load_model(previous_path, original)
    config = model[0]
    metadata_hash = frozen.sha_file(meta)
    development_hashes = {split: frozen.sha_file(cache / f"evaluation-{split}.json") for split in ("train", "valid")}
    for candidate in (config, old_model[0]):
        if candidate["metadata_sha256"] != metadata_hash or candidate["development_hashes"] != development_hashes:
            raise ValueError("Candidate provenance differs from the original development annotations")
    if old_model[0]["implementation"] != frozen.sha_file(Path(previous_intensity.__file__)):
        raise ValueError("The archived intensity model requires its original scoring implementation")
    old_report = frozen.read_json(previous_results)
    validate_prior_results(old_report, previous_path)
    protected = frozen.supported.load(cache)
    official = frozen.read_full_report(cache, "test")
    development = {split: frozen.read_full_report(cache, split)["rows"] for split in ("train", "valid")}
    development_ids = {row["id"] for rows in development.values() for row in rows}
    if development_ids & {row["id"] for row in official["rows"]}:
        raise ValueError("The official test includes a development clip")
    seen = np.unique(np.concatenate([frozen.group_ids(rows) for rows in development.values()]))
    unseen = np.flatnonzero(~np.isin(frozen.group_ids(official["rows"]), seen))
    if (len(official["rows"]), len(unseen)) != (1034, 190) or official["models"] != robustness["models"]:
        raise ValueError("Expected the unchanged official and held-source cohorts")
    data = {"official": (cache, "chsims", official, None)}
    for name, (folder, prefix, count) in frozen.EXTERNAL.items():
        path = cache.parent / folder
        report, manifest = frozen.read_external(path, count)
        data[name] = (path, prefix, report, manifest)
    cohorts, provenance = {}, {}
    used_sources = set(frozen.group_ids(official["rows"]))
    used_media = set()
    all_strength = None
    for group, (dataset, prefix, report, manifest) in data.items():
        rows = report["rows"]
        if frozen.sha_file(frozen.ASSET) != report["models"]["baseline"]["classifier_sha256"]:
            raise ValueError("The no-large-model comparison must use the frozen desktop asset")
        if manifest is not None:
            source = set(frozen.group_ids(rows))
            media = {row["raw_sha256"] for row in manifest["rows"]}
            if len(source) != len(rows) or len(media) != len(rows) or used_sources & source or used_media & media:
                raise ValueError(f"Expected disjoint external conversation sources and clips in {group}")
            used_sources.update(source)
            used_media.update(media)
        archive, archive_hash = frozen.read_archive(dataset, report)
        tracked = frozen.tracked_reference(prefix, report)
        blocks, released = frozen.frozen_scores(dataset, report, archive, robustness, protected)
        preceding, old_active = previous_intensity.infer_complete(blocks, released, old_model, protected["experts"])
        scores, selected = weak.infer_complete(blocks, released, model, protected["experts"])
        if set(scores) != set(CANDIDATES):
            raise ValueError("Expected both frozen weak-evidence candidate arms")
        full = validate_scope(blocks, released, scores, selected)
        if not np.array_equal(old_active, full):
            raise ValueError("Both complete-input model evaluations must use the same physical mask")
        controls = frozen.replay(dataset, rows)
        probabilities = {PUBLISHED: released, PREVIOUS: preceding["intensity"], **scores}
        complete = {arm: frozen.labels(values) for arm, values in probabilities.items() if arm != PUBLISHED}
        slices = {group: np.arange(len(rows))}
        if group == "official":
            slices["unseen_sources"] = unseen
            target = previous_intensity.read_strength(meta, "test", official)
            all_strength = frozen.summarize_strength(target, probabilities, full)
        for name, indices in slices.items():
            id_hash = frozen.id_digest([rows[i] for i in indices])
            old_cohort = old_report["cohorts"][name]
            if old_cohort["test_ids_sha256"] != id_hash or old_cohort["n"] != len(indices):
                raise ValueError(f"The previous intensity comparison used different clips in {name}")
            tracked_group = name if group == "official" else "external"
            cohorts[name] = {"n": len(indices), "sources": len(np.unique(frozen.group_ids(rows)[indices])),
                             "test_ids_sha256": id_hash, "actual_complete": int(np.isin(indices, full).sum()),
                             "scope_rows": int(np.isin(indices, selected).sum()),
                             "cases": score_cases(rows, indices, archive, complete, controls, tracked, old_cohort, tracked_group)}
        provenance[group] = {"prediction_archive_sha256": archive_hash, "tracked_metrics_verified": tracked is not None,
                             "previous_metrics_verified": True,
                             "report_sha256": frozen.sha_file(dataset / ("evaluation-test.json" if group == "official" else "report.json")),
                             "cohort_manifest_sha256": None if manifest is None else frozen.sha_file(dataset / "cohort.json")}
        print(f"Replayed {group} ({len(rows)} clips, {len(frozen.CASES)} conditions)", flush=True)
    nonoverlap = pooled(cohorts)
    release = {arm: gate(cohorts, nonoverlap, arm) for arm in CANDIDATES}
    frozen.save_json(output, {"released_commit": previous_intensity.RELEASE, "model_sha256": frozen.sha_file(model_path),
                             "previous_model_sha256": frozen.sha_file(previous_path),
                             "previous_results_sha256": frozen.sha_file(previous_results),
                             "metadata_sha256": metadata_hash, "provenance": provenance,
                             "arms": list(ARMS), "cases": list(frozen.CASES), "cohorts": cohorts,
                             "development": config.get("development"), "development_counts": config.get("development_counts"),
                             "settings": config.get("settings"), "rule": config.get("rule"), "model_config": config,
                             "strength": all_strength, "nonoverlap": nonoverlap, "release_gate": release})
    print({arm: values["passed"] for arm, values in release.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--previous-model", type=Path, required=True)
    parser.add_argument("--previous-results", type=Path, default=PREVIOUS_RESULTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        evaluate(args.cache, args.meta, args.model, args.previous_model, args.previous_results, args.output)


if __name__ == "__main__":
    main()
