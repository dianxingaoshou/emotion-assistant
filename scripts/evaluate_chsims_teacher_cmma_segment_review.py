"""Request label-free window observations, then replay a frozen complete-input review."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_review as confirmation
from scripts import chsims_teacher_cmma_segment_review as segment
from scripts import chsims_teacher_complete_evidence as evidence
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import chsims_teacher_complete_weak as weak
from scripts import evaluate_chsims_teacher_cmma_review as previous
from scripts import evaluate_chsims_teacher_cmma_trigger_review as replay


CANDIDATE = segment.ARM
PARENT = replay.CONFIRMATION
FROZEN = replay.FROZEN
BASELINES = (replay.INTENSITY, replay.WEAK_ARM, replay.EVIDENCE, PARENT)
ARMS = (*previous.ARMS[:6], CANDIDATE, *previous.ARMS[6:])


def cohort_paths(cache):
    yield "official", cache, "chsims", cache / "evaluation-test.json", 1034
    for group, (folder, prefix, count) in FROZEN.EXTERNAL.items():
        dataset = cache.parent / folder
        yield group, dataset, prefix, dataset / "report.json", count


def feature_report(path, size):
    report = FROZEN.read_json(path)
    rows = [{key: row[key] for key in ("id", "baseline", "teacher")} for row in report["rows"]]
    if len(rows) != size or FROZEN.id_digest(rows) != report["selected_ids_sha256"]:
        raise ValueError(f"The frozen feature-report membership changed in {path}")
    return {"models": report["models"], "selected_ids_sha256": report["selected_ids_sha256"], "rows": rows}


def verify_features(report, frozen):
    if report["models"] != frozen["models"]:
        raise ValueError("Inference requires the same feature extraction identity as the published teacher")
    if report["models"]["baseline"]["classifier_sha256"] != FROZEN.sha_file(FROZEN.ASSET):
        raise ValueError("Inference requires the pinned no-large-model desktop scorer")


def development_lineage(cache, model_path, config):
    screen = model_path.parent / segment.SCREEN
    if config["scan_sha256"] != FROZEN.sha_file(screen):
        raise ValueError("The development screen differs from the frozen policy")
    manifest = FROZEN.read_json(screen)
    if not manifest["label_free"] or manifest["audits"] != config["audits"]:
        raise ValueError("The development screen has a different feature lineage")
    seen_sources = {"train": set(), "valid": set()}
    seen_media, seen_ids = set(), set()
    sessions = {}
    for name, digest in config["audits"].items():
        root = cache.parent / name
        audit = root / "feature-audit.json"
        if digest != FROZEN.sha_file(audit):
            raise ValueError(f"The development feature audit changed in {name}")
        _, _, files = replay.read_development(root, audit)
        for split in files:
            detail = FROZEN.read_json(root / split / "cohort.json")
            rows = detail["rows"]
            sources = set(FROZEN.group_ids(rows))
            hashes = {row["raw_sha256"] for row in rows}
            ids = {row["id"] for row in rows}
            opposite = "valid" if split == "train" else "train"
            if ids & seen_ids or hashes & seen_media or sources & seen_sources[opposite]:
                raise ValueError("Development clips overlap or a source crossed author train and validation")
            files[split]["previous_same_partition_sources"] = len(sources & seen_sources[split])
            files[split]["label_enriched"] = bool(detail.get("label_enriched"))
            files[split]["author_split"] = detail["author_split"]
            seen_ids.update(ids)
            seen_media.update(hashes)
            seen_sources[split].update(sources)
        sessions[name] = files
    return sessions, seen_sources["train"] | seen_sources["valid"], seen_media


def make_jobs(cache, model_path, models):
    frozen_path = cache / "missing-evidence/fusion-heads.json"
    model = segment.load_model(model_path, models[PARENT], models[replay.EVIDENCE], frozen_path)
    config, predecessor = model
    protected = FROZEN.supported.load(cache)
    frozen = FROZEN.read_json(frozen_path)
    cohorts, jobs = {}, []
    for group, dataset, _, report_path, count in cohort_paths(cache):
        report = feature_report(report_path, count)
        verify_features(report, frozen)
        archive, archive_hash = FROZEN.read_archive(dataset, report)
        blocks, released = FROZEN.frozen_scores(dataset, report, archive, frozen, protected)
        view, active = segment.inspect(blocks, released, predecessor, protected["experts"])
        required = np.asarray(segment.needed(view, config))
        if required.shape != (len(active),) or required.dtype != np.bool_:
            raise ValueError("The frozen screen must return one Boolean value per eligible example")
        ids = [report["rows"][index]["id"] for index in active[required]]
        key = dataset.relative_to(cache.parent).as_posix()
        cohorts[group] = {"feature_report_sha256": FROZEN.sha_file(report_path), "prediction_archive_sha256": archive_hash,
                          "test_ids_sha256": report["selected_ids_sha256"], "n": count, "actual_complete": len(active),
                          "requested_windows": len(ids)}
        if ids:
            jobs.append({"path": key, "ids": ids})
    return {"selection_uses_labels": False, "frozen_policy_sha256": FROZEN.sha_file(model_path),
            "cohorts": cohorts, "datasets": jobs}


def window_rows(cache, jobs_path, receipt_path, model_path, protocol, expected):
    jobs, receipt = (FROZEN.read_json(path) for path in (jobs_path, receipt_path))
    if jobs != expected:
        raise ValueError("Window request is different from the frozen label-free replay")
    if receipt["jobs_sha256"] != FROZEN.sha_file(jobs_path) or receipt["frozen_policy_sha256"] != FROZEN.sha_file(model_path):
        raise ValueError("Window observations must correspond to this request and the frozen policy")
    if receipt["protocol"] != protocol or receipt["model_identity"]["protocol"] != protocol:
        raise ValueError("Held-out windows must use the same time protocol as development")
    requested = {part["path"]: part["ids"] for part in jobs["datasets"]}
    observed = {part["path"]: part["rows"] for part in receipt["datasets"]}
    if set(requested) != set(observed) or len(observed) != len(receipt["datasets"]):
        raise ValueError("Window receipt dataset names do not match the frozen request")
    result = {}
    for name, rows in observed.items():
        if [row["id"] for row in rows] != requested[name]:
            raise ValueError(f"Window receipt membership or ordering differs in {name}")
        dataset = cache.parent / name
        manifest = {} if dataset == cache else {
            row["id"]: row["raw_sha256"] for row in FROZEN.read_json(dataset / "cohort.json")["rows"]
        }
        for row in rows:
            identifier = row["id"]
            path = dataset / "media" / f"{identifier}.npz"
            if row["media_sha256"] != FROZEN.sha_file(path):
                raise ValueError(f"Prepared source changed after local extraction for {name}/{identifier}")
            with np.load(path, allow_pickle=False) as prepared:
                info = json.loads(prepared["info"].item())
            if row["raw_sha256"] != info["source_sha256"] or (manifest and row["raw_sha256"] != manifest[identifier]):
                raise ValueError(f"Window evidence originated from different media for {name}/{identifier}")
            duration = row["duration"]
            windows = row["windows"]
            if (not math.isfinite(duration) or duration <= 0 or duration != info["duration_s"] or len(windows) != 2
                    or any(not math.isclose(window["start"], start, abs_tol=1e-6)
                           or not math.isclose(window["end"], end, abs_tol=1e-6)
                           or not math.isclose(window["duration"], end - start, abs_tol=1e-6)
                           for window, (start, end) in zip(windows, ((0., duration / 2), (duration / 2, duration)), strict=True))):
                raise ValueError(f"Invalid timing in window receipt for {name}/{identifier}")
        result[name] = {row["id"]: row for row in rows}
    return result, receipt


def attach_candidate(cases, rows, indices, archive, complete, controls, old, cohort):
    truth = FROZEN.numbers(rows, "full")[indices]
    references = {**replay.WEAK.REFERENCE_ARMS, "paired_vs_character_desktop": FROZEN.CHARACTER,
                  "paired_vs_weak_intensity": replay.WEAK_ARM,
                  "paired_vs_evidence_intensity": replay.EVIDENCE, "paired_vs_cmma_confirmed": PARENT}
    for condition, detail in cases.items():
        released = archive[condition]["teacher"]
        predicted = complete[CANDIDATE] if condition == "complete" else released
        encoded = np.asarray([FROZEN.CLASSES.index(label) for label in predicted])[indices]
        metrics = detail["metrics"]
        for arm in previous.ARMS:
            FROZEN.verify_measures(metrics[arm], old[condition]["metrics"][arm], f"{cohort}/{condition}/{arm}")
        metrics[CANDIDATE] = FROZEN.measures(FROZEN.confusion(truth, encoded))
        detail["same_predictions_as_published"][CANDIDATE] = bool(
            np.array_equal(np.asarray(predicted)[indices], np.asarray(released)[indices]))
        for label, arm in references.items():
            if arm in controls[condition]:
                baseline = controls[condition][arm]
            else:
                baseline = complete.get(arm, released) if condition == "complete" else released
            before = np.asarray([FROZEN.CLASSES.index(value) for value in baseline])[indices]
            paired = FROZEN.paired(truth, before, encoded, metrics[arm], metrics[CANDIDATE])
            if condition == "complete":
                proof = FROZEN.compare(rows, "full", baseline, predicted, indices)
                if any(proof[key] != paired[key] for key in ("corrected", "regressed")):
                    raise ValueError("Independent paired correction counts disagree")
                key = "candidate_minus_reference_95_source_bootstrap"
                paired[key] = proof[key]
                if arm == PARENT:
                    changes = Counter((FROZEN.CLASSES[earlier], FROZEN.CLASSES[later], FROZEN.LABELS[actual])
                                      for earlier, later, actual in zip(before, encoded, truth, strict=True) if earlier != later)
                    paired["transitions"] = [{"from": source, "to": target, "truth": label, "count": count}
                                             for (source, target, label), count in sorted(changes.items())]
            detail.setdefault(label, {})[CANDIDATE] = paired


def aggregate_results(cohorts):
    result = previous.pooled(cohorts)
    complete = [cohorts[name]["cases"]["complete"] for name in FROZEN.DISJOINT_GROUPS]
    values = [case["metrics"][CANDIDATE] for case in complete]
    combined = FROZEN.measures(np.asarray([value["confusion"] for value in values]).sum(0))
    combined["sample_weighted_macro_f1"] = float(np.average([value["macro_f1"] for value in values],
                                                             weights=[case["n"] for case in complete]))
    result["metrics"][CANDIDATE] = combined
    return result


def release_gate(cohorts, aggregate):
    metrics = {name: result["cases"]["complete"]["metrics"] for name, result in cohorts.items()}
    comparisons = {name: PARENT if name in ("official", "cmma_60") else replay.PUBLISHED for name in metrics}
    by_cohort = {}
    for name, values in metrics.items():
        current, baseline = values[CANDIDATE], values[comparisons[name]]
        by_cohort[name] = {key + "_no_regression": current[key] >= baseline[key] - 1e-12 for key in ("accuracy", "macro_f1")}
        by_cohort[name].update({
            label + "_recall_no_regression": current["recall"][label]["hits"] >= baseline["recall"][label]["hits"]
            for label in FROZEN.LABELS
        })
    combined = aggregate["metrics"]
    checks = {
        "official_correct_at_least_811": metrics["official"][CANDIDATE]["correct"] >= 811,
        "cmma326_correct_at_least_95": metrics["cmma_326"][CANDIDATE]["correct"] >= 95,
        "independent_60_correct_at_least_34": metrics["cmma_60"][CANDIDATE]["correct"] >= 34,
        "nonoverlap_accuracy_improves": combined[CANDIDATE]["correct"] > combined[replay.PUBLISHED]["correct"],
        "nonoverlap_macro_f1_improves": combined[CANDIDATE]["macro_f1"] > combined[replay.PUBLISHED]["macro_f1"] + 1e-12,
        "nonoverlap_accuracy_maintains_confirmation": combined[CANDIDATE]["correct"] >= combined[PARENT]["correct"],
        "nonoverlap_macro_f1_maintains_confirmation": combined[CANDIDATE]["macro_f1"] >= combined[PARENT]["macro_f1"] - 1e-12,
        "missing_predictions_exact": all(detail["same_predictions_as_published"][CANDIDATE]
                                         for result in cohorts.values() for condition, detail in result["cases"].items()
                                         if condition != "complete"),
    }
    return {"passed": all(checks.values()) and all(all(flags.values()) for flags in by_cohort.values()),
            "checks": checks, "compared_to": comparisons, "per_cohort": by_cohort}


def evaluate(cache, meta, model_path, models, archive_paths, jobs, receipt, development_receipt, output):
    frozen_path = cache / "missing-evidence/fusion-heads.json"
    frozen = FROZEN.read_json(frozen_path)
    model = segment.load_model(model_path, models[PARENT], models[replay.EVIDENCE], frozen_path)
    config, prior = model
    if config["metadata_sha256"] != FROZEN.sha_file(meta) or prior[0]["metadata_sha256"] != config["metadata_sha256"]:
        raise ValueError("Official intensity labels differ from the frozen metadata")
    if FROZEN.sha_file(development_receipt) != config["windows_sha256"]:
        raise ValueError("Window extraction must match the locked development receipt")
    development_windows = FROZEN.read_json(development_receipt)
    expected = make_jobs(cache, model_path, models)
    windows, window_receipt = window_rows(cache, jobs, receipt, model_path, config["window_protocol"], expected)
    if window_receipt["model_identity"] != development_windows["model_identity"]:
        raise ValueError("Development and held-out windows differ in feature extraction identity")
    development, seen_sources, seen_media = development_lineage(cache, model_path, config)
    earlier = intensity.load_model(models[replay.INTENSITY], frozen_path)
    adapted = weak.load_model(models[replay.WEAK_ARM], frozen_path)
    reviewed = evidence.load_model(models[replay.EVIDENCE], frozen_path)
    archives = {arm: FROZEN.read_json(path) for arm, path in archive_paths.items()}
    replay.WEAK.validate_prior_results(archives[replay.INTENSITY], models[replay.INTENSITY])
    previous.prior.validate_weak_results(archives[replay.WEAK_ARM], models[replay.WEAK_ARM], archive_paths[replay.INTENSITY])
    previous.verify_evidence_archive(archives[replay.EVIDENCE], models, archive_paths)
    replay.validate_confirmation(archives[PARENT], models, archive_paths)
    protected = FROZEN.supported.load(cache)
    development_sources = {source for split in ("train", "valid")
                           for source in FROZEN.group_ids(FROZEN.read_full_report(cache, split)["rows"])}
    cohorts, provenance = {}, {}
    strength = None
    for group, dataset, prefix, report_path, size in cohort_paths(cache):
        if group == "official":
            report, manifest = FROZEN.read_full_report(cache, "test"), None
        else:
            report, manifest = FROZEN.read_external(dataset, size)
        rows = report["rows"]
        sources = FROZEN.group_ids(rows)
        if seen_sources.intersection(sources):
            raise ValueError(f"Evaluation conversation was already used for development or a duplicate test in {group}")
        seen_sources.update(sources)
        if manifest is not None:
            media = {row["raw_sha256"] for row in manifest["rows"]}
            if len(media) != size or seen_media & media:
                raise ValueError(f"Evaluation video bytes overlap with a prior partition in {group}")
            seen_media.update(media)
        slices = {group: np.arange(len(rows))}
        if group == "official":
            unseen = np.flatnonzero(~np.isin(sources, tuple(development_sources)))
            if len(unseen) != 190:
                raise ValueError("The official held-source subgroup must contain the registered 190 clips")
            slices["unseen_sources"] = unseen
        archive, archive_hash = FROZEN.read_archive(dataset, report)
        tracked = FROZEN.tracked_reference(prefix, report)
        blocks, released = FROZEN.frozen_scores(dataset, report, archive, frozen, protected)
        experts = protected["experts"]
        first, _ = intensity.infer_complete(blocks, released, earlier, experts)
        second, _ = weak.infer_complete(blocks, released, adapted, experts)
        third, _ = evidence.infer_complete(blocks, released, reviewed, experts)
        fourth, confirmation_rows = confirmation.infer_complete(blocks, released, prior, experts)
        key = dataset.relative_to(cache.parent).as_posix()
        local = windows.get(key, {})
        final, active = segment.infer_complete(blocks, released, model, experts, [row["id"] for row in rows], local)
        if set(final) != {CANDIDATE}:
            raise ValueError("Unexpected inference arm")
        full = replay.WEAK.validate_scope(blocks, fourth[PARENT], final, active)
        if not (np.array_equal(confirmation_rows, full) and np.array_equal(active, full)):
            raise ValueError("Complete-review comparison used different eligible media rows")
        controls = FROZEN.replay(dataset, rows)
        scores = {replay.PUBLISHED: released, replay.INTENSITY: first["intensity"], **second, **third, **fourth, **final}
        complete = {arm: FROZEN.labels(values) for arm, values in scores.items() if arm != replay.PUBLISHED}
        if group == "official":
            strength = FROZEN.summarize_strength(intensity.read_strength(meta, "test", report), scores, full)
        for name, indices in slices.items():
            ids = FROZEN.id_digest([rows[index] for index in indices])
            prior_cohorts = {arm: results["cohorts"][name] for arm, results in archives.items()}
            if any(data["n"] != len(indices) or data["test_ids_sha256"] != ids for data in prior_cohorts.values()):
                raise ValueError(f"Prior comparison refers to different videos in {name}")
            tag = name if group == "official" else "external"
            cases = replay.WEAK.score_cases(rows, indices, archive, complete, controls, tracked, prior_cohorts[replay.INTENSITY], tag)
            previous.prior.append_scores(cases, rows, indices, archive, complete, controls,
                                         prior_cohorts[replay.WEAK_ARM]["cases"], name)
            previous.append_candidate(cases, rows, indices, archive, complete, controls, prior_cohorts[replay.EVIDENCE]["cases"], name)
            attach_candidate(cases, rows, indices, archive, complete, controls, prior_cohorts[PARENT]["cases"], name)
            cohorts[name] = {"n": len(indices), "sources": len(np.unique(sources[indices])), "test_ids_sha256": ids,
                             "actual_complete": int(np.isin(indices, full).sum()), "scope_rows": int(np.isin(indices, active).sum()),
                             "window_rows": sum(rows[index]["id"] in local for index in indices), "cases": cases}
        provenance[group] = {"prediction_archive_sha256": archive_hash, "tracked_metrics_verified": tracked is not None,
                             "all_previous_metrics_verified": True, "report_sha256": FROZEN.sha_file(report_path),
                             "cohort_manifest_sha256": None if manifest is None else FROZEN.sha_file(dataset / "cohort.json")}
        print(f"Replayed {group} ({len(rows)} videos, {len(FROZEN.CASES)} conditions)", flush=True)
    aggregate = aggregate_results(cohorts)
    gate = release_gate(cohorts, aggregate)
    FROZEN.save_json(output, {"released_commit": intensity.RELEASE, "model_sha256": FROZEN.sha_file(model_path),
                             "predecessor_models_sha256": {arm: FROZEN.sha_file(path) for arm, path in models.items()},
                             "predecessor_results_sha256": {arm: FROZEN.sha_file(path) for arm, path in archive_paths.items()},
                             "metadata_sha256": FROZEN.sha_file(meta), "provenance": provenance,
                             "cmma_development_manifests": development,
                             "window_job_sha256": FROZEN.sha_file(jobs), "window_receipt_sha256": FROZEN.sha_file(receipt),
                             "window_model_identity": window_receipt["model_identity"], "arms": list(ARMS),
                             "cases": list(FROZEN.CASES), "cohorts": cohorts, "rule": config["rules"],
                             "model_config": config, "strength": strength, "nonoverlap": aggregate,
                             "release_gate": {CANDIDATE: gate}})
    print({CANDIDATE: gate["passed"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--confirmation-model", type=Path, required=True)
    parser.add_argument("--evidence-model", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--window-receipt", type=Path)
    parser.add_argument("--development-window-receipt", type=Path)
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--weak-model", type=Path)
    parser.add_argument("--previous-model", type=Path)
    parser.add_argument("--confirmation-results", type=Path, default=replay.CONFIRMATION_RESULTS)
    parser.add_argument("--evidence-results", type=Path, default=previous.EVIDENCE_RESULTS)
    parser.add_argument("--weak-results", type=Path, default=previous.prior.WEAK_RESULTS)
    parser.add_argument("--previous-results", type=Path, default=replay.WEAK.PREVIOUS_RESULTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    models = {PARENT: args.confirmation_model, replay.EVIDENCE: args.evidence_model}
    with threadpool_limits(limits=4, user_api="blas"):
        if args.window_receipt is None:
            request = make_jobs(args.cache, args.model, models)
            FROZEN.save_json(args.jobs, request)
            print({group: values["requested_windows"] for group, values in request["cohorts"].items()}, flush=True)
            return
        if not all((args.meta, args.weak_model, args.previous_model, args.output)):
            parser.error("--window-receipt also requires --meta, --weak-model, --previous-model and --output")
        models.update({replay.WEAK_ARM: args.weak_model, replay.INTENSITY: args.previous_model})
        archives = dict(zip(BASELINES, (args.previous_results, args.weak_results, args.evidence_results, args.confirmation_results),
                            strict=True))
        development = args.development_window_receipt or args.model.with_name("local-window-evidence.json")
        evaluate(args.cache, args.meta, args.model, models, archives, args.jobs, args.window_receipt, development, args.output)


if __name__ == "__main__":
    main()
