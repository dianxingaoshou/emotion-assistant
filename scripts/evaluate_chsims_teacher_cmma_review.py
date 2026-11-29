"""Replay a CMMA confirmation gate on the untouched six evaluation cohorts."""

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_complete_evidence as evidence
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import chsims_teacher_complete_weak as weak
from scripts import evaluate_chsims_teacher_complete_evidence as prior


CANDIDATE = "cmma_confirmed"
EVIDENCE = prior.CANDIDATE
ARMS = (*prior.ARMS[:5], CANDIDATE, *prior.ARMS[5:])
WEAK = prior.previous
FROZEN = prior.FROZEN
PUBLISHED = WEAK.PUBLISHED
INTENSITY = WEAK.PREVIOUS
EVIDENCE_RESULTS = ROOT / "docs/results/chsims-teacher-complete-evidence.json"


def verify_evidence_archive(report, model_paths, result_paths):
    artifacts = {"model_sha256": model_paths[EVIDENCE], "weak_model_sha256": model_paths[prior.WEAK],
                 "previous_model_sha256": model_paths[INTENSITY], "weak_results_sha256": result_paths[prior.WEAK],
                 "previous_results_sha256": result_paths[INTENSITY]}
    if (report["released_commit"] != intensity.RELEASE or set(report["cohorts"]) != set(FROZEN.TEST_GROUPS)
            or set(report["cases"]) != set(FROZEN.CASES)
            or any(report[key] != FROZEN.sha_file(path) for key, path in artifacts.items())):
        raise ValueError("The evidence arm must match all of its frozen predecessors")


def development_exclusions(root):
    sources, media, signatures = set(), set(), {}
    for name, official in (("train", "train"), ("valid", "dev")):
        path = root / name / "cohort.json"
        manifest = FROZEN.read_json(path)
        rows = manifest["rows"]
        group = {row["id"].split("/")[0] for row in rows}
        hashes = {row["raw_sha256"] for row in rows}
        if (manifest["author_split"] != official or len(group) != len(rows) or len(hashes) != len(rows)
                or group & sources or hashes & media):
            raise ValueError("Expected source-disjoint CMMA author train and dev manifests")
        sources.update(group)
        media.update(hashes)
        signatures[name] = {"n": len(rows), "sources": len(group), "manifest_sha256": FROZEN.sha_file(path),
                            "report_sha256": FROZEN.sha_file(root / name / "report.json")}
    return sources, media, signatures


def append_candidate(cases, rows, indices, archive, complete, controls, archived, name):
    truth = FROZEN.numbers(rows, "full")[indices]
    for condition, case in cases.items():
        for arm in prior.ARMS:
            FROZEN.verify_measures(case["metrics"][arm], archived[condition]["metrics"][arm],
                                   f"evidence-results/{name}/{condition}/{arm}")
        release = archive[condition]["teacher"]
        labels = complete[CANDIDATE] if condition == "complete" else release
        predictions = np.array([FROZEN.CLASSES.index(label) for label in labels])[indices]
        case["metrics"][CANDIDATE] = FROZEN.measures(FROZEN.confusion(truth, predictions))
        same = np.array_equal(np.asarray(labels)[indices], np.asarray(release)[indices])
        case["same_predictions_as_published"][CANDIDATE] = bool(same)
        if condition != "complete" and not same:
            raise ValueError(f"A complete-input candidate changed missing-input results in {name}/{condition}")
        references = {PUBLISHED: release, FROZEN.BASE: controls[condition][FROZEN.BASE],
                      **{arm: complete[arm] if condition == "complete" else release for arm in (INTENSITY, prior.WEAK, EVIDENCE)}}
        for column, reference in {**WEAK.REFERENCE_ARMS, "paired_vs_weak_intensity": prior.WEAK,
                                  "paired_vs_evidence_intensity": EVIDENCE}.items():
            baseline = references[reference]
            baseline_values = np.array([FROZEN.CLASSES.index(label) for label in baseline])[indices]
            delta = FROZEN.paired(truth, baseline_values, predictions, case["metrics"][reference], case["metrics"][CANDIDATE])
            if condition == "complete":
                checked = FROZEN.compare(rows, "full", baseline, labels, indices)
                if any(delta[key] != checked[key] for key in ("corrected", "regressed")):
                    raise ValueError("Independent paired counts disagree")
                key = "candidate_minus_reference_95_source_bootstrap"
                delta[key] = checked[key]
            case.setdefault(column, {})[CANDIDATE] = delta


def pooled(cohorts):
    summary = prior.summarize(cohorts)
    cases = [cohorts[group]["cases"]["complete"] for group in FROZEN.DISJOINT_GROUPS]
    measures = [case["metrics"][CANDIDATE] for case in cases]
    joined = FROZEN.measures(np.asarray([item["confusion"] for item in measures]).sum(0))
    joined["sample_weighted_macro_f1"] = float(np.average([item["macro_f1"] for item in measures],
                                                         weights=[case["n"] for case in cases]))
    summary["metrics"][CANDIDATE] = joined
    return summary


def release_gate(cohorts, aggregate):
    metrics = {name: item["cases"]["complete"]["metrics"] for name, item in cohorts.items()}
    comparisons = {name: EVIDENCE if name in ("official", "cmma_60") else PUBLISHED for name in metrics}
    by_cohort = {}
    for name, report in metrics.items():
        old, new = report[comparisons[name]], report[CANDIDATE]
        by_cohort[name] = {**{key + "_no_regression": new[key] >= old[key] - 1e-12 for key in ("accuracy", "macro_f1")},
                           **{label + "_recall_no_regression": new["recall"][label]["hits"] >= old["recall"][label]["hits"]
                              for label in FROZEN.LABELS}}
    pooled_metrics = aggregate["metrics"]
    checks = {
        "official_correct_at_least_810": metrics["official"][CANDIDATE]["correct"] >= 810,
        "cmma326_correct_at_least_95": metrics["cmma_326"][CANDIDATE]["correct"] >= 95,
        "independent_60_correct_at_least_34": metrics["cmma_60"][CANDIDATE]["correct"] >= 34,
        "nonoverlap_accuracy_improves": pooled_metrics[CANDIDATE]["correct"] > pooled_metrics[PUBLISHED]["correct"],
        "nonoverlap_macro_f1_improves": pooled_metrics[CANDIDATE]["macro_f1"] > pooled_metrics[PUBLISHED]["macro_f1"] + 1e-12,
        "nonoverlap_accuracy_maintains_evidence": pooled_metrics[CANDIDATE]["correct"] >= pooled_metrics[EVIDENCE]["correct"],
        "nonoverlap_macro_f1_maintains_evidence": pooled_metrics[CANDIDATE]["macro_f1"] >= pooled_metrics[EVIDENCE]["macro_f1"] - 1e-12,
        "missing_predictions_exact": all(case["same_predictions_as_published"][CANDIDATE] for item in cohorts.values()
                                         for condition, case in item["cases"].items() if condition != "complete"),
    }
    return {"passed": all(checks.values()) and all(all(flags.values()) for flags in by_cohort.values()),
            "checks": checks, "compared_to": comparisons, "per_cohort": by_cohort}


def evaluate(cache, meta, model_path, models, results, cmma_development, output):
    from scripts import chsims_teacher_cmma_review as confirmation

    frozen_path = cache / "missing-evidence/fusion-heads.json"
    scaffold = FROZEN.read_json(frozen_path)
    model = confirmation.load_model(model_path, models[EVIDENCE], frozen_path)
    config = model[0]
    metadata_hash = FROZEN.sha_file(meta)
    development_hashes = {split: FROZEN.sha_file(cache / f"evaluation-{split}.json") for split in ("train", "valid")}
    if (config["evidence_sha256"] != FROZEN.sha_file(models[EVIDENCE]) or config["metadata_sha256"] != metadata_hash
            or config["development_hashes"] != development_hashes):
        raise ValueError("The confirmation model must match the frozen evidence and official CH-SIMS labels")
    audited_development = {"feature_audit_sha256": cmma_development / "feature-audit.json",
                           "chsims_development_sha256": model_path.parent / confirmation.CH_DEV}
    if any(config[key] != FROZEN.sha_file(path) for key, path in audited_development.items()):
        raise ValueError("The CMMA feature audit or held-source CH-SIMS predictions changed after fitting")
    evidence_model = evidence.load_model(models[EVIDENCE], frozen_path)
    weak_model = weak.load_model(models[prior.WEAK], frozen_path)
    intensity_model = intensity.load_model(models[INTENSITY], frozen_path)
    references = {name: FROZEN.read_json(path) for name, path in results.items()}
    WEAK.validate_prior_results(references[INTENSITY], models[INTENSITY])
    prior.validate_weak_results(references[prior.WEAK], models[prior.WEAK], results[INTENSITY])
    verify_evidence_archive(references[EVIDENCE], models, results)
    protected = FROZEN.supported.load(cache)
    official = FROZEN.read_full_report(cache, "test")
    development = [row for split in ("train", "valid") for row in FROZEN.read_full_report(cache, split)["rows"]]
    if {row["id"] for row in development} & {row["id"] for row in official["rows"]}:
        raise ValueError("The official test includes a development clip")
    official_groups = FROZEN.group_ids(official["rows"])
    unseen = np.flatnonzero(~np.isin(official_groups, np.unique(FROZEN.group_ids(development))))
    if (len(official_groups), len(unseen)) != (1034, 190) or official["models"] != scaffold["models"]:
        raise ValueError("Expected the unchanged official and held-source cohorts")
    datasets = {"official": (cache, "chsims", official, None)}
    for group, (folder, prefix, count) in FROZEN.EXTERNAL.items():
        dataset = cache.parent / folder
        report, manifest = FROZEN.read_external(dataset, count)
        datasets[group] = (dataset, prefix, report, manifest)
    used_sources, used_media, development_signatures = development_exclusions(cmma_development)
    for split, manifest in development_signatures.items():
        if any(config["cmma"][split][key] != manifest[key] for key in ("manifest_sha256", "report_sha256")):
            raise ValueError(f"The CMMA {split} development manifest or report changed after fitting")
    if used_sources & set(official_groups):
        raise ValueError("CMMA development overlaps official CH-SIMS sources")
    used_sources.update(official_groups)
    cohorts, provenance = {}, {}
    strength = None
    for group, (dataset, prefix, report, manifest) in datasets.items():
        rows = report["rows"]
        if FROZEN.sha_file(FROZEN.ASSET) != report["models"]["baseline"]["classifier_sha256"]:
            raise ValueError("The no-large-model comparison must use the frozen desktop asset")
        if manifest is not None:
            source = set(FROZEN.group_ids(rows))
            media = {item["raw_sha256"] for item in manifest["rows"]}
            if len(source) != len(rows) or len(media) != len(rows) or source & used_sources or media & used_media:
                raise ValueError(f"Expect disjoint development and external evaluation examples in {group}")
            used_sources.update(source)
            used_media.update(media)
        archive, archive_hash = FROZEN.read_archive(dataset, report)
        tracked = FROZEN.tracked_reference(prefix, report)
        blocks, released = FROZEN.frozen_scores(dataset, report, archive, scaffold, protected)
        experts = protected["experts"]
        old, _ = intensity.infer_complete(blocks, released, intensity_model, experts)
        guarded, _ = weak.infer_complete(blocks, released, weak_model, experts)
        reviewed, full_scope = evidence.infer_complete(blocks, released, evidence_model, experts)
        candidate, scope = confirmation.infer_complete(blocks, released, model, experts)
        if set(candidate) != {CANDIDATE}:
            raise ValueError("Expected the frozen CMMA confirmation arm")
        # Confirmation matches its evidence input outside the reported decision scope.
        full = WEAK.validate_scope(blocks, reviewed[EVIDENCE], candidate, scope)
        if not np.array_equal(full_scope, full):
            raise ValueError("The prior evidence review must use the original physical complete mask")
        controls = FROZEN.replay(dataset, rows)
        probabilities = {PUBLISHED: released, INTENSITY: old["intensity"], **guarded, **reviewed, **candidate}
        complete = {name: FROZEN.labels(scores) for name, scores in probabilities.items() if name != PUBLISHED}
        groups = {group: np.arange(len(rows))}
        if group == "official":
            groups["unseen_sources"] = unseen
            target = intensity.read_strength(meta, "test", official)
            strength = FROZEN.summarize_strength(target, probabilities, full)
        for name, indices in groups.items():
            fingerprint = FROZEN.id_digest([rows[i] for i in indices])
            archived = {arm: document["cohorts"][name] for arm, document in references.items()}
            if any(cohort["test_ids_sha256"] != fingerprint or cohort["n"] != len(indices) for cohort in archived.values()):
                raise ValueError(f"The original comparisons used different video IDs in {name}")
            reference_group = name if group == "official" else "external"
            cases = WEAK.score_cases(rows, indices, archive, complete, controls, tracked, archived[INTENSITY], reference_group)
            prior.append_scores(cases, rows, indices, archive, complete, controls, archived[prior.WEAK]["cases"], name)
            append_candidate(cases, rows, indices, archive, complete, controls, archived[EVIDENCE]["cases"], name)
            cohorts[name] = {"n": len(indices), "sources": len(np.unique(FROZEN.group_ids(rows)[indices])),
                             "test_ids_sha256": fingerprint, "actual_complete": int(np.isin(indices, full).sum()),
                             "scope_rows": int(np.isin(indices, scope).sum()), "cases": cases}
        provenance[group] = {"prediction_archive_sha256": archive_hash, "tracked_metrics_verified": tracked is not None,
                             "all_previous_metrics_verified": True,
                             "report_sha256": FROZEN.sha_file(dataset / ("evaluation-test.json" if group == "official" else "report.json")),
                             "cohort_manifest_sha256": None if manifest is None else FROZEN.sha_file(dataset / "cohort.json")}
        print(f"Replayed {group} ({len(rows)} clips, {len(FROZEN.CASES)} conditions)", flush=True)
    aggregate = pooled(cohorts)
    gate = release_gate(cohorts, aggregate)
    development = {"before": config["development_before"], "after": config["development_after"],
                   "cmma_near_before": config["cmma_near_before"], "cmma_near_after": config["cmma_near_after"]}
    FROZEN.save_json(output, {"released_commit": intensity.RELEASE, "model_sha256": FROZEN.sha_file(model_path),
                             "predecessor_models_sha256": {arm: FROZEN.sha_file(path) for arm, path in models.items()},
                             "predecessor_results_sha256": {arm: FROZEN.sha_file(path) for arm, path in results.items()},
                             "metadata_sha256": metadata_hash, "provenance": provenance,
                             "cmma_development_manifests": development_signatures,
                             "feature_audit_sha256": config["feature_audit_sha256"],
                             "chsims_development_sha256": config["chsims_development_sha256"], "arms": list(ARMS),
                             "cases": list(FROZEN.CASES), "cohorts": cohorts, "development": development,
                             "development_counts": {split: item["counts"] for split, item in config["cmma"].items()},
                             "settings": {"regularization": config.get("regularization"), "selection": config["selection"]},
                             "rule": config.get("rule"), "model_config": config, "strength": strength,
                             "nonoverlap": aggregate, "release_gate": {CANDIDATE: gate}})
    print({CANDIDATE: gate["passed"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--evidence-model", type=Path, required=True)
    parser.add_argument("--weak-model", type=Path, required=True)
    parser.add_argument("--previous-model", type=Path, required=True)
    parser.add_argument("--evidence-results", type=Path, default=EVIDENCE_RESULTS)
    parser.add_argument("--weak-results", type=Path, default=prior.WEAK_RESULTS)
    parser.add_argument("--previous-results", type=Path, default=WEAK.PREVIOUS_RESULTS)
    parser.add_argument("--cmma-development", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = {EVIDENCE: args.evidence_model, prior.WEAK: args.weak_model, INTENSITY: args.previous_model}
    results = {EVIDENCE: args.evidence_results, prior.WEAK: args.weak_results, INTENSITY: args.previous_results}
    with threadpool_limits(limits=4, user_api="blas"):
        cmma_development = args.cmma_development or args.cache.parent / "cmma-review-development"
        evaluate(args.cache, args.meta, args.model, models, results, cmma_development, args.output)


if __name__ == "__main__":
    main()
