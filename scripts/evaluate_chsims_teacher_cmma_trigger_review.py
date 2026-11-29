"""Evaluate one frozen CMMA trigger review on the six registered cohorts."""

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_review as confirmation
from scripts import chsims_teacher_complete_evidence as evidence
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import chsims_teacher_complete_weak as weak
from scripts import evaluate_chsims_teacher_cmma_review as predecessor


CANDIDATE = "cmma_trigger_confirmed"
CONFIRMATION = predecessor.CANDIDATE
ARMS = (*predecessor.ARMS[:6], CANDIDATE, *predecessor.ARMS[6:])
FROZEN = predecessor.FROZEN
WEAK = predecessor.WEAK
EVIDENCE = predecessor.EVIDENCE
INTENSITY = predecessor.INTENSITY
PUBLISHED = predecessor.PUBLISHED
WEAK_ARM = predecessor.prior.WEAK
CONFIRMATION_RESULTS = ROOT / "docs/results/chsims-teacher-cmma-review.json"


def validate_confirmation(report, models, archives):
    if (report["released_commit"] != intensity.RELEASE or report["model_sha256"] != FROZEN.sha_file(models[CONFIRMATION])
            or set(report["cohorts"]) != set(FROZEN.TEST_GROUPS) or set(report["cases"]) != set(FROZEN.CASES)):
        raise ValueError("The first CMMA confirmation must match its earlier archived test replay")
    for arm in (EVIDENCE, WEAK_ARM, INTENSITY):
        if (report["predecessor_models_sha256"][arm] != FROZEN.sha_file(models[arm]) or
                report["predecessor_results_sha256"][arm] != FROZEN.sha_file(archives[arm])):
            raise ValueError("A predecessor of the existing CMMA confirmation changed")


def append_trigger(cases, rows, indices, archive, predicted, controls, old, group):
    truth = FROZEN.numbers(rows, "full")[indices]
    columns = {**WEAK.REFERENCE_ARMS, "paired_vs_weak_intensity": WEAK_ARM,
               "paired_vs_evidence_intensity": EVIDENCE, "paired_vs_cmma_confirmed": CONFIRMATION}
    for condition, case in cases.items():
        for arm in predecessor.ARMS:
            FROZEN.verify_measures(case["metrics"][arm], old[condition]["metrics"][arm],
                                   f"cmma-confirmation-results/{group}/{condition}/{arm}")
        released = archive[condition]["teacher"]
        labels = predicted[CANDIDATE] if condition == "complete" else released
        selected = np.array([FROZEN.CLASSES.index(label) for label in labels])[indices]
        metrics = FROZEN.measures(FROZEN.confusion(truth, selected))
        case["metrics"][CANDIDATE] = metrics
        same = np.array_equal(np.asarray(labels)[indices], np.asarray(released)[indices])
        case["same_predictions_as_published"][CANDIDATE] = bool(same)
        if condition != "complete" and not same:
            raise ValueError(f"Trigger review changed an archived missing-input replay in {group}/{condition}")
        references = {PUBLISHED: released, FROZEN.BASE: controls[condition][FROZEN.BASE],
                      **{arm: predicted[arm] if condition == "complete" else released
                         for arm in (INTENSITY, WEAK_ARM, EVIDENCE, CONFIRMATION)}}
        for name, ref in columns.items():
            baseline = references[ref]
            values = np.array([FROZEN.CLASSES.index(label) for label in baseline])[indices]
            output = FROZEN.paired(truth, values, selected, case["metrics"][ref], metrics)
            if condition == "complete":
                proof = FROZEN.compare(rows, "full", baseline, labels, indices)
                if any(output[k] != proof[k] for k in ("corrected", "regressed")):
                    raise ValueError("Paired correction totals disagree")
                interval = "candidate_minus_reference_95_source_bootstrap"
                output[interval] = proof[interval]
            case.setdefault(name, {})[CANDIDATE] = output


def pooled(cohorts):
    result = predecessor.pooled(cohorts)
    groups = [cohorts[name]["cases"]["complete"] for name in FROZEN.DISJOINT_GROUPS]
    values = [group["metrics"][CANDIDATE] for group in groups]
    joined = FROZEN.measures(np.asarray([item["confusion"] for item in values]).sum(0))
    joined["sample_weighted_macro_f1"] = float(np.average([item["macro_f1"] for item in values],
                                                         weights=[case["n"] for case in groups]))
    result["metrics"][CANDIDATE] = joined
    return result


def release_gate(cohorts, aggregate):
    metrics = {name: item["cases"]["complete"]["metrics"] for name, item in cohorts.items()}
    comparisons = {name: CONFIRMATION if name in ("official", "cmma_60") else PUBLISHED for name in metrics}
    by_cohort = {}
    for name, report in metrics.items():
        old, new = report[comparisons[name]], report[CANDIDATE]
        by_cohort[name] = {**{key + "_no_regression": new[key] >= old[key] - 1e-12 for key in ("accuracy", "macro_f1")},
                           **{label + "_recall_no_regression": new["recall"][label]["hits"] >= old["recall"][label]["hits"]
                              for label in FROZEN.LABELS}}
    totals = aggregate["metrics"]
    checks = {
        "official_correct_at_least_811": metrics["official"][CANDIDATE]["correct"] >= 811,
        "cmma326_correct_at_least_95": metrics["cmma_326"][CANDIDATE]["correct"] >= 95,
        "independent_60_correct_at_least_34": metrics["cmma_60"][CANDIDATE]["correct"] >= 34,
        "nonoverlap_accuracy_improves": totals[CANDIDATE]["correct"] > totals[PUBLISHED]["correct"],
        "nonoverlap_macro_f1_improves": totals[CANDIDATE]["macro_f1"] > totals[PUBLISHED]["macro_f1"] + 1e-12,
        "nonoverlap_accuracy_maintains_confirmation": totals[CANDIDATE]["correct"] >= totals[CONFIRMATION]["correct"],
        "nonoverlap_macro_f1_maintains_confirmation": totals[CANDIDATE]["macro_f1"] >= totals[CONFIRMATION]["macro_f1"] - 1e-12,
        "missing_predictions_exact": all(case["same_predictions_as_published"][CANDIDATE] for item in cohorts.values()
                                         for condition, case in item["cases"].items() if condition != "complete"),
    }
    return {"passed": all(checks.values()) and all(all(flags.values()) for flags in by_cohort.values()),
            "checks": checks, "compared_to": comparisons, "per_cohort": by_cohort}


def read_development(root, audit_path):
    audit = FROZEN.read_json(audit_path)
    overlap = audit.get("raw_or_source_overlap", audit.get("source_or_media_overlap"))
    if audit["phase"] != "complete" or overlap != 0:
        raise ValueError("Every trigger development set must retain its complete feature audit")
    sources, media, signatures = set(), set(), {}
    for split, phase in (("train", "train"), ("valid", "dev")):
        folder = root / split
        manifest = FROZEN.read_json(folder / "cohort.json")
        rows = manifest["rows"]
        groups = set(FROZEN.group_ids(rows))
        hashes = {row["raw_sha256"] for row in rows}
        if (manifest["author_split"] != phase or len(groups) != len(rows) or len(hashes) != len(rows)
                or groups & sources or hashes & media):
            raise ValueError(f"Overlapping or incompatible CMMA development sources in {folder}")
        sources.update(groups)
        media.update(hashes)
        metadata = {"manifest_sha256": FROZEN.sha_file(folder / "cohort.json"),
                    "report_sha256": FROZEN.sha_file(folder / "report.json")}
        pinned = audit["splits"][split]
        if (pinned["cohort_sha256"], pinned["report_sha256"]) != (metadata["manifest_sha256"], metadata["report_sha256"]):
            raise ValueError(f"The pinned feature audit does not match {folder}")
        signatures[split] = {"n": len(rows), "sources": len(groups), **metadata}
    return sources, media, signatures


def evaluate(cache, meta, model_path, models, archives, existing, trigger, feature_audit, extra, extra_audit, scan, output):
    from scripts import chsims_teacher_cmma_trigger_review as trigger_review

    frozen_path = cache / "missing-evidence/fusion-heads.json"
    frozen = FROZEN.read_json(frozen_path)
    model = trigger_review.load_model(model_path, models[CONFIRMATION], models[EVIDENCE], frozen_path)
    config = model[0]
    existing_audit = existing / "feature-audit.json"
    expected = {"confirmation_sha256": models[CONFIRMATION], "evidence_sha256": models[EVIDENCE], "scan_sha256": scan,
                "new_feature_audit_sha256": feature_audit, "existing_feature_audit_sha256": existing_audit}
    if config.get("extra_feature_audit_sha256") is not None:
        if extra is None:
            raise ValueError("Provide the extra CMMA development root used in the frozen trigger review")
        expected["extra_feature_audit_sha256"] = extra_audit or extra / "feature-audit.json"
    elif extra is not None or extra_audit is not None:
        raise ValueError("Extra development sources require a frozen extra feature audit fingerprint")
    if any(config[key] != FROZEN.sha_file(path) for key, path in expected.items()):
        raise ValueError("Frozen confirmation, input scan or new feature audit changed after fitting")
    if not FROZEN.read_json(scan)["label_free_screen"]:
        raise ValueError("The frozen trigger selection must be label free")
    confirmed = confirmation.load_model(models[CONFIRMATION], models[EVIDENCE], frozen_path)
    reviewed = evidence.load_model(models[EVIDENCE], frozen_path)
    adapted = weak.load_model(models[WEAK_ARM], frozen_path)
    earlier = intensity.load_model(models[INTENSITY], frozen_path)
    old_config = confirmed[0]
    if old_config["metadata_sha256"] != FROZEN.sha_file(meta):
        raise ValueError("The official intensity annotation differs from the frozen release")
    references = {arm: FROZEN.read_json(path) for arm, path in archives.items()}
    WEAK.validate_prior_results(references[INTENSITY], models[INTENSITY])
    predecessor.prior.validate_weak_results(references[WEAK_ARM], models[WEAK_ARM], archives[INTENSITY])
    predecessor.verify_evidence_archive(references[EVIDENCE], models, archives)
    validate_confirmation(references[CONFIRMATION], models, archives)

    used_sources, used_media, old_dev = read_development(existing, existing_audit)
    new_sources, new_media, new_dev = read_development(trigger, feature_audit)
    for split, values in old_dev.items():
        if any(old_config["cmma"][split][key] != values[key] for key in ("manifest_sha256", "report_sha256")):
            raise ValueError("The confirmed model was trained on different CMMA development files")
    if new_sources & used_sources or new_media & used_media:
        raise ValueError("The trigger-development inputs must be distinct from existing CMMA development")
    used_sources.update(new_sources)
    used_media.update(new_media)
    development = {"existing": old_dev, "trigger": new_dev}
    if extra is not None:
        extra_sources, extra_media, extra_dev = read_development(extra, expected["extra_feature_audit_sha256"])
        if extra_sources & used_sources or extra_media & used_media:
            raise ValueError("The trigger extension must be disjoint from both earlier CMMA development batches")
        used_sources.update(extra_sources)
        used_media.update(extra_media)
        development["extra"] = extra_dev
    protected = FROZEN.supported.load(cache)
    official = FROZEN.read_full_report(cache, "test")
    previous_rows = [row for split in ("train", "valid") for row in FROZEN.read_full_report(cache, split)["rows"]]
    official_groups = FROZEN.group_ids(official["rows"])
    unseen = np.flatnonzero(~np.isin(official_groups, np.unique(FROZEN.group_ids(previous_rows))))
    if ((len(official_groups), len(unseen)) != (1034, 190) or official["models"] != frozen["models"]
            or used_sources & set(official_groups) or {r["id"] for r in official["rows"]} & {r["id"] for r in previous_rows}):
        raise ValueError("Expected the frozen official and held-source cohorts")
    used_sources.update(official_groups)
    datasets = {"official": (cache, "chsims", official, None)}
    for group, (folder, prefix, count) in FROZEN.EXTERNAL.items():
        dataset = cache.parent / folder
        report, manifest = FROZEN.read_external(dataset, count)
        datasets[group] = (dataset, prefix, report, manifest)
    cohorts, provenance = {}, {}
    strength = None
    for group, (dataset, prefix, report, manifest) in datasets.items():
        rows = report["rows"]
        if FROZEN.sha_file(FROZEN.ASSET) != report["models"]["baseline"]["classifier_sha256"]:
            raise ValueError("Expected the pinned no-large-model desktop controls")
        if manifest is not None:
            source = set(FROZEN.group_ids(rows))
            media = {row["raw_sha256"] for row in manifest["rows"]}
            if len(source) != len(rows) or len(media) != len(rows) or used_sources & source or used_media & media:
                raise ValueError(f"The trigger development overlaps an evaluation source or mirror in {group}")
            used_sources.update(source)
            used_media.update(media)
        archive, archive_hash = FROZEN.read_archive(dataset, report)
        tracked = FROZEN.tracked_reference(prefix, report)
        blocks, released = FROZEN.frozen_scores(dataset, report, archive, frozen, protected)
        experts = protected["experts"]
        r1, _ = intensity.infer_complete(blocks, released, earlier, experts)
        r2, _ = weak.infer_complete(blocks, released, adapted, experts)
        r3, _ = evidence.infer_complete(blocks, released, reviewed, experts)
        r4, confirmed_rows = confirmation.infer_complete(blocks, released, confirmed, experts)
        r5, active = trigger_review.infer_complete(blocks, released, model, experts)
        if set(r5) != {CANDIDATE}:
            raise ValueError("Expected the frozen trigger-confirmed method")
        full = WEAK.validate_scope(blocks, r4[CONFIRMATION], r5, active)
        if not np.array_equal(confirmed_rows, full):
            raise ValueError("The prior CMMA confirmation used a different physical input mask")
        controls = FROZEN.replay(dataset, rows)
        scores = {PUBLISHED: released, INTENSITY: r1["intensity"], **r2, **r3, **r4, **r5}
        complete = {arm: FROZEN.labels(vals) for arm, vals in scores.items() if arm != PUBLISHED}
        slices = {group: np.arange(len(rows))}
        if group == "official":
            slices["unseen_sources"] = unseen
            strength = FROZEN.summarize_strength(intensity.read_strength(meta, "test", official), scores, full)
        for name, indices in slices.items():
            ids = FROZEN.id_digest([rows[i] for i in indices])
            earlier_cohorts = {arm: score["cohorts"][name] for arm, score in references.items()}
            if any(values["test_ids_sha256"] != ids or values["n"] != len(indices) for values in earlier_cohorts.values()):
                raise ValueError(f"The original replay report used different IDs in {name}")
            reference_group = name if group == "official" else "external"
            cases = WEAK.score_cases(rows, indices, archive, complete, controls, tracked, earlier_cohorts[INTENSITY], reference_group)
            predecessor.prior.append_scores(cases, rows, indices, archive, complete, controls, earlier_cohorts[WEAK_ARM]["cases"], name)
            predecessor.append_candidate(cases, rows, indices, archive, complete, controls, earlier_cohorts[EVIDENCE]["cases"], name)
            append_trigger(cases, rows, indices, archive, complete, controls, earlier_cohorts[CONFIRMATION]["cases"], name)
            cohorts[name] = {"n": len(indices), "sources": len(np.unique(FROZEN.group_ids(rows)[indices])),
                             "test_ids_sha256": ids, "actual_complete": int(np.isin(indices, full).sum()),
                             "scope_rows": int(np.isin(indices, active).sum()), "cases": cases}
        provenance[group] = {"prediction_archive_sha256": archive_hash, "tracked_metrics_verified": tracked is not None,
                             "all_previous_metrics_verified": True,
                             "report_sha256": FROZEN.sha_file(dataset / ("evaluation-test.json" if group == "official" else "report.json")),
                             "cohort_manifest_sha256": None if manifest is None else FROZEN.sha_file(dataset / "cohort.json")}
        print(f"Replayed {group} ({len(rows)} videos, {len(FROZEN.CASES)} conditions)", flush=True)
    aggregate = pooled(cohorts)
    gate = release_gate(cohorts, aggregate)
    FROZEN.save_json(output, {"released_commit": intensity.RELEASE, "model_sha256": FROZEN.sha_file(model_path),
                             "predecessor_models_sha256": {arm: FROZEN.sha_file(path) for arm, path in models.items()},
                             "predecessor_results_sha256": {arm: FROZEN.sha_file(path) for arm, path in archives.items()},
                             "metadata_sha256": FROZEN.sha_file(meta), "provenance": provenance,
                             "cmma_development_manifests": development,
                             "trigger_scan_sha256": config["scan_sha256"], "trigger_feature_audit_sha256": config["new_feature_audit_sha256"],
                             "existing_feature_audit_sha256": config["existing_feature_audit_sha256"],
                             "extra_feature_audit_sha256": config.get("extra_feature_audit_sha256"),
                             "arms": list(ARMS), "cases": list(FROZEN.CASES), "cohorts": cohorts,
                             "rule": config.get("rule"), "model_config": config, "strength": strength,
                             "nonoverlap": aggregate, "release_gate": {CANDIDATE: gate}})
    print({CANDIDATE: gate["passed"]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--confirmation-model", type=Path, required=True)
    parser.add_argument("--evidence-model", type=Path, required=True)
    parser.add_argument("--weak-model", type=Path, required=True)
    parser.add_argument("--previous-model", type=Path, required=True)
    parser.add_argument("--confirmation-results", type=Path, default=CONFIRMATION_RESULTS)
    parser.add_argument("--evidence-results", type=Path, default=predecessor.EVIDENCE_RESULTS)
    parser.add_argument("--weak-results", type=Path, default=predecessor.prior.WEAK_RESULTS)
    parser.add_argument("--previous-results", type=Path, default=WEAK.PREVIOUS_RESULTS)
    parser.add_argument("--existing-development", type=Path)
    parser.add_argument("--trigger-development", type=Path)
    parser.add_argument("--trigger-feature-audit", type=Path)
    parser.add_argument("--extra-development", type=Path)
    parser.add_argument("--extra-feature-audit", type=Path)
    parser.add_argument("--trigger-scan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = {CONFIRMATION: args.confirmation_model, EVIDENCE: args.evidence_model,
              WEAK_ARM: args.weak_model, INTENSITY: args.previous_model}
    archives = {CONFIRMATION: args.confirmation_results, EVIDENCE: args.evidence_results,
                WEAK_ARM: args.weak_results, INTENSITY: args.previous_results}
    existing = args.existing_development or args.cache.parent / "cmma-review-development-expanded"
    trigger = args.trigger_development or args.cache.parent / "cmma-trigger-development"
    feature_audit = args.trigger_feature_audit or trigger / "feature-audit.json"
    with threadpool_limits(limits=4, user_api="blas"):
        evaluate(args.cache, args.meta, args.model, models, archives, existing, trigger, feature_audit,
                 args.extra_development, args.extra_feature_audit, args.trigger_scan, args.output)
