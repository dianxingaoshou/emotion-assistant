"""Replay a frozen corroboration policy on the unchanged six-cohort evidence protocol."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_corroborated_guard as candidate
from scripts import evaluate_chsims_teacher_cmma_dynamic_guard as dynamic


F = dynamic.F
VIS = dynamic.PREVIOUS
DYNAMIC = dynamic.guard.DYNAMIC
REFERENCES = {
    "paired_vs_predecessor_dynamic": DYNAMIC,
    "paired_vs_predecessor_dynamic_without_desktop": dynamic.guard.WITHOUT_DESKTOP,
    "paired_vs_predecessor_symmetric_fixed": dynamic.guard.FIXED,
}


def verify_identity(args, config, archived, dynamic_config, fixed_result, visual_result, fixed_config):
    dynamic_input = SimpleNamespace(**{**vars(args), "policy": args.dynamic_policy})
    dynamic.verify_identity(dynamic_input, dynamic_config, fixed_result, visual_result, fixed_config)
    if (config["implementation"] != F.sha_file(Path(candidate.__file__))
            or config["prior_model_sha256"] != F.sha_file(args.model)
            or config["previous_dynamic_model_sha256"] != F.sha_file(args.dynamic_policy)
            or config["development_sha256"] != F.sha_file(args.development)
            or config["supplemental_development_sha256"] != F.sha_file(args.supplemental_development)
            or config["preparation_sha256"] != F.sha_file(Path(dynamic.fixed.prepared.__file__))
            or config["original_dynamic_implementation_sha256"] != F.sha_file(Path(dynamic.guard.__file__))
            or set(config["arms"]) != set(candidate.MODES)):
        raise ValueError("The corroboration policy differs from its frozen source inputs")
    if (archived["model_sha256"] != config["previous_dynamic_model_sha256"]
            or archived["model_config"] != dynamic_config
            or archived["prior_results_sha256"] != F.sha_file(args.fixed_results)
            or archived["visual_results_sha256"] != F.sha_file(args.visual_results)
            or tuple(archived["arms"]) != dynamic.ARMS
            or archived["released_commit"] != fixed_result["released_commit"]
            or set(archived["cohorts"]) != set(F.TEST_GROUPS)
            or set(archived["cases"]) != set(F.CASES)):
        raise ValueError("The prior results do not match the frozen dynamic evaluation")
    return dynamic_input


def compare_previous(rows, indices, cases, archive, predictions):
    truth = F.numbers(rows, "full")[indices]
    for condition, detail in cases.items():
        published = archive[condition]["teacher"]
        for arm in candidate.MODES:
            labels = predictions[arm] if condition == "complete" else published
            current = dynamic.fixed.encoded(labels)[indices]
            for column, baseline in REFERENCES.items():
                before = predictions[baseline] if condition == "complete" else published
                previous = dynamic.fixed.encoded(before)[indices]
                metrics = detail["metrics"]
                paired = F.paired(truth, previous, current, metrics[baseline], metrics[arm])
                if condition == "complete":
                    independent = F.compare(rows, "full", before, labels, indices)
                    if any(paired[field] != independent[field] for field in ("corrected", "regressed")):
                        raise ValueError(f"The paired prior dynamic comparison disagrees for {arm}/{baseline}")
                    field = "candidate_minus_reference_95_source_bootstrap"
                    paired[field] = independent[field]
                    if baseline == DYNAMIC:
                        transitions = Counter((a, b, c) for a, b, c in zip(previous, current, truth, strict=True) if a != b)
                        paired["transitions"] = [
                            {"from": F.CLASSES[a], "to": F.CLASSES[b], "truth": F.LABELS[c], "count": n}
                            for (a, b, c), n in sorted(transitions.items())
                        ]
                detail.setdefault(column, {})[arm] = paired


def checked_predictions(streams, config):
    prior = streams["prior"]
    eligible = streams["eligible"]
    output = {arm: candidate.infer(streams, config["arms"][arm]["policy"]) for arm in candidate.MODES}
    for arm, values in output.items():
        if values.shape != prior.shape or not np.array_equal(values[~eligible], prior[~eligible], equal_nan=True):
            raise ValueError(f"{arm} changed the shape or an ineligible row")
        usable = values[eligible]
        if not (np.isfinite(usable).all() and (usable >= 0.).all() and np.allclose(usable.sum(1), 1.)):
            raise ValueError(f"{arm} emitted invalid full-input probabilities")
    return output


def release_checks(cohorts, pooled, arm):
    result = dynamic.fixed.release_gate(cohorts, pooled, arm)
    for cohort, flags in result["per_cohort"].items():
        values = cohorts[cohort]["cases"]["complete"]["metrics"]
        flags.update({"accuracy_at_least_prior_dynamic": values[arm]["correct"] >= values[DYNAMIC]["correct"],
                      "macro_f1_at_least_prior_dynamic": values[arm]["macro_f1"] >= values[DYNAMIC]["macro_f1"] - 1e-12})
        result["compared_to"][cohort] = (*result["compared_to"][cohort], DYNAMIC)
    aggregate, previous = (pooled["metrics"][key] for key in (arm, DYNAMIC))
    result["checks"].update({"pooled_correct_at_least_prior_dynamic": aggregate["correct"] >= previous["correct"],
                             "pooled_macro_f1_at_least_prior_dynamic": aggregate["macro_f1"] >= previous["macro_f1"] - 1e-12})
    result["passed"] = all(result["checks"].values()) and all(all(v.values()) for v in result["per_cohort"].values())
    return result


def score_pool(cohorts, pooled):
    for arm in candidate.MODES:
        sizes = [cohorts[group]["n"] for group in F.DISJOINT_GROUPS]
        results = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in F.DISJOINT_GROUPS]
        summary = F.measures(np.asarray([entry["confusion"] for entry in results]).sum(0))
        summary["sample_weighted_macro_f1"] = float(np.average([entry["macro_f1"] for entry in results], weights=sizes))
        pooled["metrics"][arm] = summary


def full_evaluation(args):
    config, archived, dynamic_config, fixed_result, visual_result, fixed_config = map(F.read_json, (
        args.policy, args.dynamic_results, args.dynamic_policy, args.fixed_results, args.visual_results, args.fixed_policy))
    reference_args = verify_identity(args, config, archived, dynamic_config, fixed_result, visual_result, fixed_config)
    stack = VIS.load_stack(args.cache, args.model, {
        VIS.PARENT: args.confirmation_model, VIS.REPLAY.EVIDENCE: args.evidence_model})
    _, vision_model, supported, _ = stack
    visual_config, _ = vision_model
    jobs, requested, original, identity = VIS.read_receipts(args, visual_config)
    supplemental, receipt = dynamic.supplemental_windows(reference_args, identity)
    if receipt != archived["supplemental_observation"]:
        raise ValueError("The dynamic and corroboration experiments must use the same previously frozen windows")
    development, source_seen, media_seen = VIS.verify_development(args.cache, args, visual_config)
    known = {source for phase in ("train", "valid") for source in F.group_ids(F.read_full_report(args.cache, phase)["rows"])}
    cohorts, diagnostics = archived["cohorts"], {}
    for name, dataset, _, report_path, count in VIS.prior.cohort_paths(args.cache):
        report, manifest = (F.read_full_report(args.cache, "test"), None) if name == "official" else F.read_external(dataset, count)
        rows = report["rows"]
        sources = F.group_ids(rows)
        distinct = set(sources)
        if source_seen & distinct:
            raise ValueError(f"{name} overlaps a registered development or another test source")
        source_seen.update(distinct)
        if manifest is not None:
            hashes = {row["raw_sha256"] for row in manifest["rows"]}
            if len(hashes) != count or media_seen & hashes:
                raise ValueError(f"{name} overlaps development or another test clip")
            media_seen.update(hashes)
        path, needed, stamp, archive, blocks, released = VIS.source_output(args.cache, name, dataset, report_path, count, report, stack)
        if jobs["cohorts"][name] != stamp or requested.get(path, []) != needed or archived["provenance"][name] != stamp:
            raise ValueError(f"{name} no longer matches the frozen input and prediction archive")
        windows = VIS.check_visual_windows(dataset, manifest, original.get(path, []))
        extra = VIS.check_visual_windows(dataset, manifest, supplemental.get(path, []))
        if set(windows) & set(extra):
            raise ValueError(f"Duplicate windows in {name}")
        unlabeled = {**report, "rows": [{"id": row["id"]} for row in rows]}
        fixed_streams = dynamic.fixed.prepared.current_cohort(dataset, unlabeled, blocks, released, vision_model,
                                                               supported["experts"], windows)
        streams = dynamic.fixed.prepared.current_cohort(dataset, unlabeled, blocks, released, vision_model,
                                                         supported["experts"], {**windows, **extra})
        if not np.array_equal(fixed_streams["prior"], streams["prior"], equal_nan=True):
            raise ValueError(f"{name} enlarged windows changed the original teacher")
        expected_extra = [row["id"] for row, use in zip(rows, dynamic.supplemental.scope(
            streams["prior"], streams["eligible"]), strict=True) if use and row["id"] not in windows]
        if expected_extra != list(extra):
            raise ValueError(f"{name} changed the frozen label-free supplemental scope")
        spec = fixed_config["arms"][dynamic.FIXED]["policies"]
        fixed = dynamic.fixed.review.infer(dynamic.fixed.review.adapt(fixed_streams, visual_config), spec)
        previous = dynamic.checked_guard_outputs(streams, dynamic_config)
        result = checked_predictions(streams, config)
        predictions = {arm: F.labels(values) for arm, values in {
            dynamic.PRIOR: streams["prior"], dynamic.FIXED: fixed, **previous, **result}.items()}
        controls = F.replay(dataset, rows)
        if controls["complete"][F.BASE] != streams["base_labels"].tolist():
            raise ValueError(f"{name} changed baseline desktop feature lineage")
        for case in controls:
            controls[case]["desktop_fixed_v1"] = archive[case]["desktop_fixed_v1"]
            controls[case].update({arm: predictions[arm] if case == "complete" else archive[case]["teacher"]
                                   for arm in dynamic.guard.MODES})
        slices = {name: np.arange(count)}
        if name == "official":
            slices["unseen_sources"] = np.flatnonzero(~np.isin(sources, tuple(known)))
            target = dynamic.intensity.read_strength(args.meta, "test", report)
            strength = F.summarize_strength(target, result, np.flatnonzero(streams["eligible"]))
            for key, entry in strength.items():
                archived["strength"][key].update(entry)
        for cohort, indices in slices.items():
            record = cohorts[cohort]
            if len(indices) != record["n"] or F.id_digest([rows[i] for i in indices]) != record["test_ids_sha256"]:
                raise ValueError(f"{cohort} changed frozen clip membership or order")
            dynamic.score_group(rows, indices, record["cases"], archive, predictions, controls, candidate.MODES)
            compare_previous(rows, indices, record["cases"], archive, predictions)
        diagnostics[name] = []
        for i, row in enumerate(rows):
            before = predictions[DYNAMIC][i]
            updates = {arm: predictions[arm][i] for arm in candidate.MODES if predictions[arm][i] != before}
            if updates:
                diagnostics[name].append({"id": row["id"], "truth": row["truth"]["full"], "prior": before,
                                          "prior_visual": predictions[dynamic.PRIOR][i],
                                          "basic_desktop": str(streams["base_labels"][i]), "updated": updates})
        print("Replayed", name, count, "videos across", len(F.CASES), "conditions", flush=True)
    pooled = archived["nonoverlap"]
    score_pool(cohorts, pooled)
    gates = {arm: release_checks(cohorts, pooled, arm) for arm in candidate.MODES}
    F.save_json(args.output, {"released_commit": archived["released_commit"], "arms": [*archived["arms"], *candidate.MODES],
                              "cases": archived["cases"], "cohorts": cohorts, "nonoverlap": pooled, "release_gate": gates,
                              "model_config": config, "model_sha256": F.sha_file(args.policy),
                              "prior_results_sha256": F.sha_file(args.dynamic_results),
                              "fixed_results_sha256": F.sha_file(args.fixed_results),
                              "visual_results_sha256": F.sha_file(args.visual_results),
                              "provenance": archived["provenance"], "cmma_development_manifests": development,
                              "supplemental_observation": receipt, "visual_model_identity": identity,
                              "strength": archived["strength"], "changed_rows": diagnostics})
    print({arm: value["passed"] for arm, value in gates.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("cache", "model", "policy", "development", "dynamic-results", "dynamic-policy", "fixed-results",
                   "fixed-policy", "visual-results", "confirmation-model", "evidence-model", "jobs", "window-receipt",
                   "meta", "development-window-receipt", "supplemental-development", "supplemental-jobs",
                   "supplemental-window-receipt", "output"):
        parser.add_argument("--" + source, type=Path, required=True)
    parser.add_argument("--source-screen", type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        full_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
