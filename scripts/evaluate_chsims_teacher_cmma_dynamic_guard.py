"""Replay the frozen dynamic guards on the six registered video cohorts."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_dynamic_guard as guard
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import evaluate_chsims_teacher_cmma_desktop_neutral as fixed
from scripts import prepare_chsims_teacher_dynamic_neutral_windows as supplemental


F = fixed.F
PREVIOUS = fixed.previous
PRIOR = fixed.PRIOR
PUBLISHED = fixed.PUBLISHED
FIXED = fixed.review.ARM
ARMS = (*fixed.ARMS, *guard.MODES)
REFERENCES = {
    "paired_vs_published": PUBLISHED,
    "paired_vs_predecessor_visual": PRIOR,
    "paired_vs_predecessor_fixed_guard": FIXED,
    "paired_vs_desktop": F.BASE,
    "paired_vs_character_desktop": F.CHARACTER,
    "paired_vs_original_desktop": "desktop_fixed_v1",
}


def verify_identity(args, config, archived, visual_results, fixed_policy):
    supplement = F.sha_file(args.supplemental_development) if args.supplemental_development else None
    if (config["prior_model_sha256"] != F.sha_file(args.model)
            or config["development_sha256"] != F.sha_file(args.development)
            or config.get("supplemental_development_sha256") != supplement
            or config["implementation"] != F.sha_file(Path(guard.__file__))
            or config["preparation_sha256"] != F.sha_file(Path(fixed.prepared.__file__))
            or set(config["arms"]) != set(guard.MODES)):
        raise ValueError("Guard policies do not match the frozen development inputs or implementation")
    if (archived["model_sha256"] != F.sha_file(args.fixed_policy)
            or archived["model_config"] != fixed_policy
            or archived["prior_results_sha256"] != F.sha_file(args.visual_results)
            or fixed_policy["implementation"] != F.sha_file(Path(fixed.review.__file__))
            or fixed_policy["prior_model_sha256"] != config["prior_model_sha256"]
            or visual_results["model_sha256"] != config["prior_model_sha256"]
            or visual_results["window_job_sha256"] != F.sha_file(args.jobs)
            or visual_results["window_receipt_sha256"] != F.sha_file(args.window_receipt)
            or visual_results["metadata_sha256"] != F.sha_file(args.meta)
            or archived["released_commit"] != visual_results["released_commit"]
            or archived["released_commit"] != intensity.RELEASE
            or tuple(archived["arms"]) != fixed.ARMS
            or set(archived["cohorts"]) != set(F.TEST_GROUPS)
            or set(archived["cases"]) != set(F.CASES)):
        raise ValueError("Re-evaluation requires the matched archived results and six frozen cohorts")


def supplemental_windows(args, identity):
    if not args.supplemental_jobs and not args.supplemental_window_receipt:
        if args.supplemental_development:
            raise ValueError("The expanded development window protocol requires matched evaluation windows")
        return {}, {}
    if not args.supplemental_jobs or not args.supplemental_window_receipt:
        raise ValueError("Supplemental extraction requires a paired jobs file and window receipt")
    if not args.supplemental_development:
        raise ValueError("The frozen policy did not train with the expanded development window protocol")
    jobs = F.read_json(args.supplemental_jobs)
    receipt = F.read_json(args.supplemental_window_receipt)
    policy_digest = F.sha_file(args.policy)
    jobs_digest = F.sha_file(args.supplemental_jobs)
    if (jobs.get("selection_uses_labels") is not False or jobs.get("protocol") != supplemental.PROTOCOL
            or jobs.get("frozen_policy_sha256") != policy_digest
            or jobs.get("source_visual_policy_sha256") != F.sha_file(args.model)
            or jobs.get("source_visual_receipt_sha256") != F.sha_file(args.window_receipt)
            or receipt.get("frozen_policy_sha256") != policy_digest
            or receipt.get("jobs_sha256") != jobs_digest
            or receipt["protocol"] != identity["protocol"]
            or receipt["model_identity"] != identity):
        raise ValueError("Supplemental observations must match the label-free frozen policy and vision encoder")
    observed = {path: list(members.values()) for path, members in supplemental.merge_windows(jobs, receipt).items()}
    registered = {name: dataset.relative_to(args.cache.parent).as_posix()
                  for name, dataset, *_ in PREVIOUS.prior.cohort_paths(args.cache)}
    if not set(observed) <= set(registered.values()) or set(jobs["cohorts"]) != set(registered):
        raise ValueError("Supplemental extraction includes unexpected evaluation cohorts")
    return observed, {"jobs_sha256": jobs_digest, "receipt_sha256": F.sha_file(args.supplemental_window_receipt),
                      "requested_by_dataset": {path: len(rows) for path, rows in observed.items()},
                      "cohorts": jobs["cohorts"]}


def score_group(rows, indices, cases, archive, predictions, controls, modes):
    truth = F.numbers(rows, "full")[indices]
    for case, detail in cases.items():
        archived = archive[case]["teacher"]
        baseline = {PUBLISHED: archived, **controls[case]}
        for arm in (PRIOR, FIXED):
            baseline[arm] = predictions[arm] if case == "complete" else archived
        measured_reference = {key: fixed.encoded(value)[indices] for key, value in baseline.items()}
        metrics = detail["metrics"]
        for arm, measured in measured_reference.items():
            F.verify_measures(F.measures(F.confusion(truth, measured)), metrics[arm], f"{case}/{arm}")
        for arm in modes:
            labels = predictions[arm] if case == "complete" else archived
            measured = fixed.encoded(labels)[indices]
            metrics[arm] = F.measures(F.confusion(truth, measured))
            detail["same_predictions_as_published"][arm] = bool(np.array_equal(measured, measured_reference[PUBLISHED]))
            for key, reference in REFERENCES.items():
                old = measured_reference[reference]
                paired = F.paired(truth, old, measured, metrics[reference], metrics[arm])
                if case == "complete":
                    independent = F.compare(rows, "full", baseline[reference], labels, indices)
                    if any(paired[field] != independent[field] for field in ("corrected", "regressed")):
                        raise ValueError(f"Independent source-paired metrics disagree with {reference}/{arm}")
                    field = "candidate_minus_reference_95_source_bootstrap"
                    paired[field] = independent[field]
                    if reference in (PRIOR, FIXED):
                        transitions = Counter((a, b, y) for a, b, y in zip(old, measured, truth, strict=True) if a != b)
                        paired["transitions"] = [
                            {"from": F.CLASSES[a], "to": F.CLASSES[b], "truth": F.LABELS[y], "count": n}
                            for (a, b, y), n in sorted(transitions.items())
                        ]
                detail.setdefault(key, {})[arm] = paired


def checked_guard_outputs(streams, config):
    prior = streams["prior"]
    outside = ~streams["eligible"]
    output = {arm: guard.infer(streams, config["arms"][arm]["policy"]) for arm in guard.MODES}
    for arm, values in output.items():
        if values.shape != prior.shape or not np.array_equal(values[outside], prior[outside], equal_nan=True):
            raise ValueError(f"{arm} would change an ineligible row or the probability layout")
        usable = values[streams["eligible"]]
        if not (np.isfinite(usable).all() and (usable >= 0.).all() and np.allclose(usable.sum(1), 1.)):
            raise ValueError(f"{arm} emitted invalid full-input probabilities")
    return output


def full_evaluation(args):
    config, archived, visual_results, fixed_policy = map(F.read_json, (
        args.policy, args.prior_results, args.visual_results, args.fixed_policy))
    verify_identity(args, config, archived, visual_results, fixed_policy)
    visual_stack = PREVIOUS.load_stack(
        args.cache, args.model, {PREVIOUS.PARENT: args.confirmation_model, PREVIOUS.REPLAY.EVIDENCE: args.evidence_model})
    _, visual_model, supported, _ = visual_stack
    visual_config, _ = visual_model
    jobs, requested, observations, identity = PREVIOUS.read_receipts(args, visual_config)
    additional_observations, additional_receipt = supplemental_windows(args, identity)
    development, source_seen, media_seen = PREVIOUS.verify_development(args.cache, args, visual_config)
    known = {source for key in ("train", "valid") for source in F.group_ids(F.read_full_report(args.cache, key)["rows"])}
    cohorts, provenance, diagnostics = archived["cohorts"], {}, {}
    for name, dataset, _, report_path, count in PREVIOUS.prior.cohort_paths(args.cache):
        report, manifest = (F.read_full_report(args.cache, "test"), None) if name == "official" else F.read_external(dataset, count)
        rows = report["rows"]
        sources = F.group_ids(rows)
        distinct = set(sources)
        if source_seen & distinct:
            raise ValueError(f"{name} overlaps a development or another evaluation source")
        source_seen.update(distinct)
        if manifest is not None:
            hashes = {row["raw_sha256"] for row in manifest["rows"]}
            if len(hashes) != count or media_seen & hashes:
                raise ValueError(f"{name} overlaps a development or another evaluation video")
            media_seen.update(hashes)
        path, needed, stamp, archive, blocks, released = PREVIOUS.source_output(
            args.cache, name, dataset, report_path, count, report, visual_stack)
        if jobs["cohorts"][name] != stamp or requested.get(path, []) != needed or archived["provenance"][name] != stamp:
            raise ValueError(f"{name} differs from the frozen visual job and archive")
        windows = PREVIOUS.check_visual_windows(dataset, manifest, observations.get(path, []))
        extra = PREVIOUS.check_visual_windows(dataset, manifest, additional_observations.get(path, []))
        if set(windows) & set(extra) or not set(extra) <= {row["id"] for row in rows}:
            raise ValueError(f"{name} duplicates a frozen window or requests an unregistered clip")
        unlabeled = {**report, "rows": [{"id": row["id"]} for row in rows]}
        old_streams = fixed.prepared.current_cohort(
            dataset, unlabeled, blocks, released, visual_model, supported["experts"], windows)
        if additional_receipt:
            mask = supplemental.scope(old_streams["prior"], old_streams["eligible"])
            selected = [row["id"] for row, enabled in zip(rows, mask, strict=True) if enabled]
            supplemental_ids = [identifier for identifier in selected if identifier not in windows]
            expected = {**stamp, "selected": len(selected), "cached_in_previous_heldout": len(selected) - len(extra),
                        "supplemental_requested": len(extra)}
            if supplemental_ids != list(extra) or additional_receipt["cohorts"][name] != expected:
                raise ValueError(f"Supplemental windows differ from the frozen input-only scope in {name}")
        streams = old_streams
        if extra:
            streams = fixed.prepared.current_cohort(
                dataset, unlabeled, blocks, released, visual_model, supported["experts"], {**windows, **extra})
            if not np.array_equal(streams["prior"], old_streams["prior"], equal_nan=True):
                raise ValueError(f"Additional windows changed the frozen predecessor in {name}")
        probabilities = checked_guard_outputs(streams, config)
        old_fixed = fixed.review.infer(fixed.review.adapt(old_streams, visual_config), fixed_policy["arms"][FIXED]["policies"])
        predictions = {arm: F.labels(values) for arm, values in {
            PRIOR: old_streams["prior"], FIXED: old_fixed, **probabilities}.items()}
        controls = F.replay(dataset, rows)
        if controls["complete"][F.BASE] != streams["base_labels"].tolist():
            raise ValueError(f"Basic desktop features differ from independent replay in {name}")
        for case in controls:
            controls[case]["desktop_fixed_v1"] = archive[case]["desktop_fixed_v1"]
        slices = {name: np.arange(count)}
        if name == "official":
            slices["unseen_sources"] = np.flatnonzero(~np.isin(sources, tuple(known)))
            targets = intensity.read_strength(args.meta, "test", report)
            values = F.summarize_strength(targets, probabilities, np.flatnonzero(streams["eligible"]))
            for key, entry in values.items():
                archived["strength"][key].update(entry)
        for cohort, indices in slices.items():
            stored = cohorts[cohort]
            if len(indices) != stored["n"] or F.id_digest([rows[i] for i in indices]) != stored["test_ids_sha256"]:
                raise ValueError(f"{cohort} differs from previously registered test membership")
            score_group(rows, indices, stored["cases"], archive, predictions, controls, guard.MODES)
        diagnostics[name] = []
        for i, row in enumerate(rows):
            prior, fixed_choice = predictions[PRIOR][i], predictions[FIXED][i]
            changed = {arm: predictions[arm][i] for arm in guard.MODES if predictions[arm][i] != prior}
            if changed or fixed_choice != prior:
                diagnostics[name].append({"id": row["id"], "truth": row["truth"]["full"], "prior": prior,
                                          "previous_fixed_guard": fixed_choice,
                                          "basic_desktop": str(streams["base_labels"][i]), "updated": changed})
        provenance[name] = stamp
        print("Replayed", name, count, "videos,", len(F.CASES), "conditions,", len(extra), "supplemental windows", flush=True)

    pooled = archived["nonoverlap"]
    for arm in guard.MODES:
        complete = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in F.DISJOINT_GROUPS]
        aggregate = F.measures(np.asarray([entry["confusion"] for entry in complete]).sum(0))
        aggregate["sample_weighted_macro_f1"] = float(np.average(
            [entry["macro_f1"] for entry in complete], weights=[cohorts[group]["n"] for group in F.DISJOINT_GROUPS]))
        pooled["metrics"][arm] = aggregate
    gates = {arm: fixed.release_gate(cohorts, pooled, arm) for arm in guard.MODES}
    F.save_json(args.output, {"released_commit": archived["released_commit"], "arms": list(ARMS),
                              "cases": archived["cases"], "cohorts": cohorts, "nonoverlap": pooled,
                              "release_gate": gates, "model_config": config, "model_sha256": F.sha_file(args.policy),
                              "prior_results_sha256": F.sha_file(args.prior_results),
                              "visual_results_sha256": F.sha_file(args.visual_results), "provenance": provenance,
                              "cmma_development_manifests": development, "visual_model_identity": identity,
                              "supplemental_observation": additional_receipt, "strength": archived["strength"],
                              "changed_rows": diagnostics})
    print({arm: result["passed"] for arm, result in gates.items()}, flush=True)


def main():
    argument = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "model", "policy", "development", "prior-results", "visual-results", "fixed-policy",
                "confirmation-model", "evidence-model", "jobs", "window-receipt", "development-window-receipt",
                "meta", "output"):
        argument.add_argument("--" + key, type=Path, required=True)
    for key in ("source-screen", "supplemental-development", "supplemental-jobs", "supplemental-window-receipt"):
        argument.add_argument("--" + key, type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        full_evaluation(argument.parse_args())


if __name__ == "__main__":
    main()
