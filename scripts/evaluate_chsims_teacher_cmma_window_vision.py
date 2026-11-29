"""Prepare frozen visual-window jobs and replay the six-cohort complete review."""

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
from scripts import chsims_teacher_cmma_window_vision as visual
from scripts import chsims_teacher_complete_evidence as evidence
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import chsims_teacher_complete_weak as weak
from scripts import evaluate_chsims_teacher_cmma_segment_review as prior
from scripts import prepare_chsims_teacher_cmma_window_vision as extractor


FROZEN = prior.FROZEN
REPLAY = prior.replay
PARENT = prior.PARENT
CANDIDATE = "cmma_visual_segment_confirmed"
ARMS = (*prior.previous.ARMS[:6], CANDIDATE, *prior.previous.ARMS[6:])


def load_stack(cache, model_path, models):
    fusion = cache / "missing-evidence/fusion-heads.json"
    model = visual.load_model(model_path, models[PARENT], models[REPLAY.EVIDENCE], fusion)
    return fusion, model, FROZEN.supported.load(cache), FROZEN.read_json(fusion)


def source_output(cache, group, dataset, report_path, count, report, stack):
    _, (config, previous), protected, frozen = stack
    prior.verify_features(report, frozen)
    archive, archive_hash = FROZEN.read_archive(dataset, report)
    blocks, released = FROZEN.frozen_scores(dataset, report, archive, frozen, protected)
    view, active = visual.inspect(blocks, released, previous, protected["experts"])
    eligible = np.asarray(visual.needed(view, config))
    if eligible.shape != (len(active),) or eligible.dtype != np.bool_:
        raise ValueError(f"Invalid frozen visual extraction mask in {group}")
    path = dataset.relative_to(cache.parent).as_posix()
    ids = [report["rows"][index]["id"] for index in active[eligible]]
    receipt = {"feature_report_sha256": FROZEN.sha_file(report_path), "prediction_archive_sha256": archive_hash,
               "test_ids_sha256": report["selected_ids_sha256"], "n": count, "actual_complete": len(active),
               "requested_windows": len(ids)}
    return path, ids, receipt, archive, blocks, released


def make_jobs(cache, args, stack):
    cohorts, requests = {}, []
    for group, dataset, _, report_path, count in prior.cohort_paths(cache):
        report = prior.feature_report(report_path, count)
        path, ids, stamp, *_ = source_output(cache, group, dataset, report_path, count, report, stack)
        cohorts[group] = stamp
        if ids:
            requests.append({"path": path, "ids": ids})
    request = {"selection_uses_labels": False, "frozen_policy_sha256": FROZEN.sha_file(args.model),
               "cohorts": cohorts, "datasets": requests}
    FROZEN.save_json(args.jobs, request)
    print({name: result["requested_windows"] for name, result in cohorts.items()}, flush=True)


def read_receipts(args, config):
    jobs, development, heldout = map(FROZEN.read_json, (args.jobs, args.development_window_receipt, args.window_receipt))
    digest = FROZEN.sha_file(args.model)
    if jobs["selection_uses_labels"] is not False or jobs["frozen_policy_sha256"] != digest:
        raise ValueError("The held-out observations require a frozen label-free job request")
    if heldout["jobs_sha256"] != FROZEN.sha_file(args.jobs) or heldout["frozen_policy_sha256"] != digest:
        raise ValueError("The held-out observations differ from the authorized frozen job request")
    if (development["frozen_policy_sha256"] is not None
            or not (development["protocol"] == heldout["protocol"] == extractor.PROTOCOL == config["window_protocol"])
            or not (development["model_identity"] == heldout["model_identity"] == config["window_model_identity"])
            or development["jobs_sha256"] != config["jobs_sha256"]):
        raise ValueError("Visual window generation diverged between development and test")
    if FROZEN.sha_file(args.development_window_receipt) != config["windows_sha256"]:
        raise ValueError("The visual development window receipt differs from the frozen model")
    requested = {item["path"]: item["ids"] for item in jobs["datasets"]}
    evidence_rows = {item["path"]: item["rows"] for item in heldout["datasets"]}
    if (set(requested) != set(evidence_rows) or len(requested) != len(jobs["datasets"])
            or len(evidence_rows) != len(heldout["datasets"])
            or any([row["id"] for row in rows] != requested[name] for name, rows in evidence_rows.items())):
        raise ValueError("Visual window receipt changed registered dataset names, IDs or order")
    return jobs, requested, evidence_rows, heldout["model_identity"]


def verify_development(cache, args, config):
    path = args.model.with_name(visual.SCREEN)
    if FROZEN.sha_file(path) != config["screen_sha256"]:
        raise ValueError("Visual review screen differs from the frozen development evidence")
    screen = FROZEN.read_json(path)
    if (screen["source_screen_sha256"] != config["source_screen_sha256"]
            or FROZEN.sha_file(args.model.with_name(visual.JOBS)) != config["jobs_sha256"]):
        raise ValueError("The broader visual source screen or its frozen job list changed")
    source = args.source_screen or cache.parent / "cmma-positive-trigger-development" / prior.segment.SCREEN
    inherited = FROZEN.read_json(source)
    lineage = {"scan_sha256": config["source_screen_sha256"], "audits": inherited["audits"]}
    return prior.development_lineage(cache, source, lineage)


def check_visual_windows(dataset, report_manifest, rows):
    input_hashes = {} if report_manifest is None else {r["id"]: r["raw_sha256"] for r in report_manifest["rows"]}
    result = {}
    for row in rows:
        clip = row["id"]
        path = dataset / "media" / f"{clip}.npz"
        with np.load(path, allow_pickle=False) as asset:
            info = json.loads(asset["info"].item())
        if (row["media_sha256"] != FROZEN.sha_file(path) or row["raw_sha256"] != info["source_sha256"]
                or (input_hashes and row["raw_sha256"] != input_hashes[clip])
                or row["masking_implementation_sha256"] != info["identity"]["source_code"]):
            raise ValueError(f"Visual window has inconsistent video provenance for {clip}")
        total = info["duration_s"]
        if row["duration"] != total or len(row["windows"]) != 2:
            raise ValueError(f"Visual timeline does not match its prepared video for {clip}")
        for stamp, span in zip(row["windows"], ((0., total / 2), (total / 2, total)), strict=True):
            start, end = span
            times = stamp["frame_times"]
            original = {time for time in info["frame_times"] if start <= time < end}
            score = stamp["scores"]
            dwell = np.minimum(np.diff(np.r_[times, end]), extractor.FRAME_PERIOD).sum() / (end - start)
            if ((stamp["start"], stamp["end"], stamp["duration"]) != (start, end, end - start)
                    or stamp["frame_count"] != len(original) or stamp["usable_frames"] != len(times)
                    or times != sorted(set(times)) or not set(times) <= original
                    or (score is None) != (not times)
                    or not math.isclose(stamp["coverage"], dwell, abs_tol=1e-9)
                    or not all(-1e-9 <= stamp[key] <= 1. + 1e-9 for key in ("coverage", "quality"))
                    or (score is not None and (set(score) != set(FROZEN.LABELS)
                        or any(not 0. <= value <= 1. for value in score.values())
                        or not math.isclose(sum(score.values()), 1., abs_tol=1e-6)))):
                raise ValueError(f"Invalid disjoint visual observations in {clip}")
        result[clip] = row
    return result


def add_arm(cases, rows, indices, archive, complete, controls, anchor, group):
    true = FROZEN.numbers(rows, "full")[indices]
    refs = {**REPLAY.WEAK.REFERENCE_ARMS, "paired_vs_character_desktop": FROZEN.CHARACTER,
            "paired_vs_weak_intensity": REPLAY.WEAK_ARM, "paired_vs_evidence_intensity": REPLAY.EVIDENCE,
            "paired_vs_cmma_confirmed": PARENT}
    for name, detail in cases.items():
        scores = detail["metrics"]
        for arm in prior.previous.ARMS:
            FROZEN.verify_measures(scores[arm], anchor[name]["metrics"][arm], f"{group}/{name}/{arm}")
        released = archive[name]["teacher"]
        predicted = complete[CANDIDATE] if name == "complete" else released
        selected = np.asarray([FROZEN.CLASSES.index(value) for value in predicted])[indices]
        scores[CANDIDATE] = FROZEN.measures(FROZEN.confusion(true, selected))
        detail["same_predictions_as_published"][CANDIDATE] = bool(
            np.array_equal(np.asarray(released)[indices], np.asarray(predicted)[indices]))
        for column, arm in refs.items():
            baseline = controls[name].get(arm, complete.get(arm, released) if name == "complete" else released)
            before = np.asarray([FROZEN.CLASSES.index(value) for value in baseline])[indices]
            pair = FROZEN.paired(true, before, selected, scores[arm], scores[CANDIDATE])
            if name == "complete":
                bootstrap = FROZEN.compare(rows, "full", baseline, predicted, indices)
                if any(bootstrap[key] != pair[key] for key in ("corrected", "regressed")):
                    raise ValueError("Independent paired correction totals disagree")
                key = "candidate_minus_reference_95_source_bootstrap"
                pair[key] = bootstrap[key]
                if arm == PARENT:
                    changes = Counter((old, new, label) for old, new, label in zip(before, selected, true, strict=True) if old != new)
                    pair["transitions"] = [{"from": FROZEN.CLASSES[old], "to": FROZEN.CLASSES[new], "truth": FROZEN.LABELS[label],
                                            "count": count} for (old, new, label), count in sorted(changes.items())]
            detail.setdefault(column, {})[CANDIDATE] = pair


def gate(cohorts):
    aggregate = prior.previous.pooled(cohorts)
    pairs = [cohorts[group]["cases"]["complete"]["metrics"][CANDIDATE] for group in FROZEN.DISJOINT_GROUPS]
    grouped = FROZEN.measures(np.asarray([value["confusion"] for value in pairs]).sum(0))
    grouped["sample_weighted_macro_f1"] = float(np.average([value["macro_f1"] for value in pairs],
                                                           weights=[cohorts[group]["n"] for group in FROZEN.DISJOINT_GROUPS]))
    aggregate["metrics"][CANDIDATE] = grouped
    values = {name: cohort["cases"]["complete"]["metrics"] for name, cohort in cohorts.items()}
    by_cohort = {}
    comparisons = {name: PARENT if name in ("official", "cmma_60") else REPLAY.PUBLISHED for name in values}
    for name, arms in values.items():
        candidate, baseline = arms[CANDIDATE], arms[comparisons[name]]
        by_cohort[name] = {key + "_no_regression": candidate[key] >= baseline[key] - 1e-12
                           for key in ("accuracy", "macro_f1")}
        by_cohort[name].update({f"{label}_recall_no_regression": candidate["recall"][label]["hits"] >= baseline["recall"][label]["hits"]
                                for label in FROZEN.LABELS})
    official = values["official"][CANDIDATE]
    published, previous = (aggregate["metrics"][arm] for arm in (REPLAY.PUBLISHED, PARENT))
    checks = {"official_correct_at_least_811": official["correct"] >= 811,
              "official_negative_recall_hits_at_least_423": official["recall"]["negative"]["hits"] >= 423,
              "independent60_correct_at_least_34": values["cmma_60"][CANDIDATE]["correct"] >= 34,
              "cmma326_correct_at_least_95": values["cmma_326"][CANDIDATE]["correct"] >= 95,
              "nonoverlap_accuracy_improves": grouped["correct"] > published["correct"],
              "nonoverlap_macro_f1_improves": grouped["macro_f1"] > published["macro_f1"] + 1e-12,
              "nonoverlap_accuracy_maintains_confirmation": grouped["correct"] >= previous["correct"],
              "nonoverlap_macro_f1_maintains_confirmation": grouped["macro_f1"] >= previous["macro_f1"] - 1e-12,
              "missing_predictions_exact": all(detail["same_predictions_as_published"][CANDIDATE] for cohort in cohorts.values()
                                               for name, detail in cohort["cases"].items() if name != "complete")}
    return aggregate, {"passed": all(checks.values()) and all(all(check.values()) for check in by_cohort.values()),
                       "checks": checks, "compared_to": comparisons, "per_cohort": by_cohort}


def evaluate(cache, args, models, stack):
    fusion, model, protected, _ = stack
    config, previous = model
    job, requested, observations, visual_identity = read_receipts(args, config)
    if set(job["cohorts"]) != {key for key, *_ in prior.cohort_paths(cache)}:
        raise ValueError("The frozen physical-input job omitted an evaluation cohort")
    development, sources_seen, media_seen = verify_development(cache, args, config)
    if previous[0]["metadata_sha256"] != FROZEN.sha_file(args.meta):
        raise ValueError("Official intensity annotations differ from the prior evaluation")
    archive_paths = dict(zip(prior.BASELINES, (args.previous_results, args.weak_results, args.evidence_results,
                                             args.confirmation_results), strict=True))
    references = {arm: FROZEN.read_json(path) for arm, path in archive_paths.items()}
    REPLAY.WEAK.validate_prior_results(references[REPLAY.INTENSITY], models[REPLAY.INTENSITY])
    prior.previous.prior.validate_weak_results(references[REPLAY.WEAK_ARM], models[REPLAY.WEAK_ARM], archive_paths[REPLAY.INTENSITY])
    prior.previous.verify_evidence_archive(references[REPLAY.EVIDENCE], models, archive_paths)
    REPLAY.validate_confirmation(references[PARENT], models, archive_paths)
    old_intensity = intensity.load_model(models[REPLAY.INTENSITY], fusion)
    old_weak = weak.load_model(models[REPLAY.WEAK_ARM], fusion)
    old_evidence = evidence.load_model(models[REPLAY.EVIDENCE], fusion)
    known = {source for split in ("train", "valid") for source in FROZEN.group_ids(FROZEN.read_full_report(cache, split)["rows"])}
    cohorts, provenance = {}, {}
    strength = None
    for group, dataset, prefix, report_path, count in prior.cohort_paths(cache):
        report, manifest = ((FROZEN.read_full_report(cache, "test"), None) if group == "official"
                            else FROZEN.read_external(dataset, count))
        rows = report["rows"]
        sources = FROZEN.group_ids(rows)
        if sources_seen.intersection(sources):
            raise ValueError(f"Evaluation {group} contains a conversation already used elsewhere")
        sources_seen.update(sources)
        if manifest is not None:
            hashes = {row["raw_sha256"] for row in manifest["rows"]}
            if len(hashes) != count or media_seen & hashes:
                raise ValueError(f"Evaluation {group} contains duplicated video bytes")
            media_seen.update(hashes)
        path, needed, stamp, archive, blocks, released = source_output(cache, group, dataset, report_path, count, report, stack)
        if job["cohorts"][group] != stamp or requested.get(path, []) != needed:
            raise ValueError(f"The frozen replay selected different physical inputs in {group}")
        visual_rows = check_visual_windows(dataset, manifest, observations.get(path, []))
        experts = protected["experts"]
        first, _ = intensity.infer_complete(blocks, released, old_intensity, experts)
        second, _ = weak.infer_complete(blocks, released, old_weak, experts)
        third, _ = evidence.infer_complete(blocks, released, old_evidence, experts)
        fourth, parent_active = confirmation.infer_complete(blocks, released, previous, experts)
        candidate, active = visual.infer_complete(blocks, released, model, experts, [row["id"] for row in rows], visual_rows)
        if set(candidate) != {CANDIDATE}:
            raise ValueError("Visual model returned an unexpected arm")
        full = REPLAY.WEAK.validate_scope(blocks, fourth[PARENT], candidate, active)
        if not (np.array_equal(parent_active, full) and np.array_equal(full, active)):
            raise ValueError(f"Changed complete input eligibility in {group}")
        controls = FROZEN.replay(dataset, rows)
        scores = {REPLAY.PUBLISHED: released, REPLAY.INTENSITY: first["intensity"], **second, **third, **fourth, **candidate}
        complete = {arm: FROZEN.labels(value) for arm, value in scores.items() if arm != REPLAY.PUBLISHED}
        slices = {group: np.arange(len(rows))}
        if group == "official":
            unseen = np.flatnonzero(~np.isin(sources, tuple(known)))
            if len(unseen) != 190:
                raise ValueError("The registered held-source group must keep the original 190 clips")
            slices["unseen_sources"] = unseen
            strength = FROZEN.summarize_strength(intensity.read_strength(args.meta, "test", report), scores, full)
        tracked = FROZEN.tracked_reference(prefix, report)
        for name, indices in slices.items():
            ids = FROZEN.id_digest([rows[i] for i in indices])
            previous_scores = {arm: val["cohorts"][name] for arm, val in references.items()}
            if any(value["n"] != len(indices) or value["test_ids_sha256"] != ids for value in previous_scores.values()):
                raise ValueError(f"Previous arms used different clips in {name}")
            reference_name = name if group == "official" else "external"
            cases = REPLAY.WEAK.score_cases(rows, indices, archive, complete, controls, tracked,
                                           previous_scores[REPLAY.INTENSITY], reference_name)
            prior.previous.prior.append_scores(cases, rows, indices, archive, complete, controls,
                                               previous_scores[REPLAY.WEAK_ARM]["cases"], name)
            prior.previous.append_candidate(cases, rows, indices, archive, complete, controls,
                                            previous_scores[REPLAY.EVIDENCE]["cases"], name)
            add_arm(cases, rows, indices, archive, complete, controls, previous_scores[PARENT]["cases"], name)
            chosen = [visual_rows[rows[i]["id"]] for i in indices if rows[i]["id"] in visual_rows]
            cohorts[name] = {"n": len(indices), "sources": len(np.unique(sources[indices])), "test_ids_sha256": ids,
                             "actual_complete": int(np.isin(indices, full).sum()), "window_rows": len(chosen),
                             "scored_visual_windows": sum(window["scores"] is not None for row in chosen
                                                          for window in row["windows"]), "cases": cases}
        provenance[group] = {**stamp, "reference_metrics_verified": tracked is not None,
                             "all_previous_metrics_verified": True,
                             "cohort_manifest_sha256": FROZEN.sha_file(dataset / "cohort.json") if manifest else None}
        print(f"Replayed {group} ({len(rows)} videos, {len(FROZEN.CASES)} conditions)", flush=True)
    aggregate, release = gate(cohorts)
    FROZEN.save_json(args.output, {"released_commit": intensity.RELEASE, "model_sha256": FROZEN.sha_file(args.model),
                                  "predecessor_models_sha256": {arm: FROZEN.sha_file(path) for arm, path in models.items()},
                                  "predecessor_results_sha256": {arm: FROZEN.sha_file(path) for arm, path in archive_paths.items()},
                                  "metadata_sha256": FROZEN.sha_file(args.meta), "provenance": provenance,
                                  "cmma_development_manifests": development,
                                  "window_job_sha256": FROZEN.sha_file(args.jobs),
                                  "window_receipt_sha256": FROZEN.sha_file(args.window_receipt),
                                  "visual_model_identity": visual_identity, "arms": list(ARMS), "cases": list(FROZEN.CASES),
                                  "cohorts": cohorts, "model_config": config, "strength": strength, "nonoverlap": aggregate,
                                  "release_gate": {CANDIDATE: release}})
    print({CANDIDATE: release["passed"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--confirmation-model", type=Path, required=True)
    parser.add_argument("--evidence-model", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--window-receipt", type=Path)
    parser.add_argument("--development-window-receipt", type=Path)
    parser.add_argument("--source-screen", type=Path)
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--weak-model", type=Path)
    parser.add_argument("--previous-model", type=Path)
    parser.add_argument("--confirmation-results", type=Path, default=REPLAY.CONFIRMATION_RESULTS)
    parser.add_argument("--evidence-results", type=Path, default=prior.previous.EVIDENCE_RESULTS)
    parser.add_argument("--weak-results", type=Path, default=prior.previous.prior.WEAK_RESULTS)
    parser.add_argument("--previous-results", type=Path, default=REPLAY.WEAK.PREVIOUS_RESULTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    models = {PARENT: args.confirmation_model, REPLAY.EVIDENCE: args.evidence_model}
    with threadpool_limits(limits=4, user_api="blas"):
        stack = load_stack(args.cache, args.model, models)
        if args.window_receipt is None:
            return make_jobs(args.cache, args, stack)
        if not all((args.development_window_receipt, args.meta, args.weak_model, args.previous_model, args.output)):
            parser.error("Final replay requires the development-window receipt, annotations, predecessor models and output")
        models.update({REPLAY.WEAK_ARM: args.weak_model, REPLAY.INTENSITY: args.previous_model})
        evaluate(args.cache, args, models, stack)


if __name__ == "__main__":
    main()
