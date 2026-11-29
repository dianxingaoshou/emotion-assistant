"""Replay frozen two-half acoustic review on the six registered video cohorts."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_segment_acoustic as candidate
from scripts import evaluate_chsims_teacher_cmma_corroborated_guard as corroborated
from scripts import prepare_chsims_teacher_segment_acoustics as audio


F, VIS, dynamic = corroborated.F, corroborated.VIS, corroborated.dynamic
ANCHOR = corroborated.candidate.REPAIR
NO_LOCAL = "cmma_segment_acoustic_without_local"
REFERENCES = {
    **corroborated.REFERENCES,
    "paired_vs_predecessor_corroboration": corroborated.candidate.ARM,
    "paired_vs_predecessor_minimum_repair": ANCHOR,
    "paired_vs_predecessor_corroboration_without_desktop": corroborated.candidate.WITHOUT_DESKTOP,
}


def verify_identity(args, config, archived, cor_policy, dynamic_results, dynamic_policy, fixed_result, visual_result, fixed_policy):
    prior_args = SimpleNamespace(**{**vars(args), "policy": args.corroborated_policy})
    dynamic_args = corroborated.verify_identity(prior_args, cor_policy, dynamic_results, dynamic_policy,
                                                 fixed_result, visual_result, fixed_policy)
    if (config["implementation"] != F.sha_file(Path(candidate.__file__))
            or config["prior_model_sha256"] != F.sha_file(args.model)
            or config["previous_dynamic_model_sha256"] != F.sha_file(args.dynamic_policy)
            or config["previous_corroborated_model_sha256"] != F.sha_file(args.corroborated_policy)
            or config["development_sha256"] != F.sha_file(args.development)
            or config["supplemental_development_sha256"] != F.sha_file(args.supplemental_development)
            or config["acoustic_development_sha256"] != F.sha_file(args.acoustic_development)
            or config["acoustic_model_identity"] != F.read_json(args.acoustic_development)["model_identity"]
            or set(config["arms"]) != set(candidate.MODES)):
        raise ValueError("The acoustic review policy differs from its frozen source inputs")
    if (archived["model_sha256"] != config["previous_corroborated_model_sha256"]
            or archived["model_config"] != cor_policy
            or tuple(archived["arms"]) != (*dynamic.ARMS, *corroborated.candidate.MODES)
            or archived["prior_results_sha256"] != F.sha_file(args.dynamic_results)
            or archived["fixed_results_sha256"] != F.sha_file(args.fixed_results)
            or archived["visual_results_sha256"] != F.sha_file(args.visual_results)
            or archived["supplemental_observation"] != dynamic_results["supplemental_observation"]
            or archived["released_commit"] != dynamic_results["released_commit"]
            or set(archived["cohorts"]) != set(F.TEST_GROUPS)
            or set(archived["cases"]) != set(F.CASES)):
        raise ValueError("The prior results do not match the frozen corroboration evaluation")
    return dynamic_args


def check_predictions(stream, config, anchor_probabilities, repair_policy):
    eligible = stream["eligible"]
    results = {arm: candidate.infer(stream, config["arms"][arm]["policy"], repair_policy) for arm in candidate.MODES}
    for arm, values in results.items():
        if (values.shape != anchor_probabilities.shape
                or not np.array_equal(values[~eligible], anchor_probabilities[~eligible], equal_nan=True)):
            raise ValueError(f"{arm} changed the shape or ineligible rows")
        usable = values[eligible]
        if not (np.isfinite(usable).all() and (usable >= 0.).all() and np.allclose(usable.sum(1), 1.)):
            raise ValueError(f"{arm} emitted invalid full-input probabilities")
    return results


def compare_anchor(rows, indices, cases, archive, predictions):
    truth = F.numbers(rows, "full")[indices]
    for condition, detail in cases.items():
        published = archive[condition]["teacher"]
        for arm in candidate.MODES:
            labels = predictions[arm] if condition == "complete" else published
            current = dynamic.fixed.encoded(labels)[indices]
            references = {**REFERENCES, "paired_vs_matched_without_local": NO_LOCAL} if arm != NO_LOCAL else REFERENCES
            for column, baseline in references.items():
                before = predictions[baseline] if condition == "complete" else published
                old = dynamic.fixed.encoded(before)[indices]
                metrics = detail["metrics"]
                paired = F.paired(truth, old, current, metrics[baseline], metrics[arm])
                if condition == "complete":
                    independent = F.compare(rows, "full", before, labels, indices)
                    if any(paired[key] != independent[key] for key in ("corrected", "regressed")):
                        raise ValueError(f"Independent source pairing differs for {arm}/{baseline}")
                    key = "candidate_minus_reference_95_source_bootstrap"
                    paired[key] = independent[key]
                    if baseline == ANCHOR:
                        changes = Counter((a, b, c) for a, b, c in zip(old, current, truth, strict=True) if a != b)
                        paired["transitions"] = [
                            {"from": F.CLASSES[a], "to": F.CLASSES[b], "truth": F.LABELS[c], "count": n}
                            for (a, b, c), n in sorted(changes.items())
                        ]
                detail.setdefault(column, {})[arm] = paired


def release_gate(cohorts, pooled, arm):
    gate = corroborated.release_checks(cohorts, pooled, arm)
    gate["checks"]["official_correct_at_least_814"] = cohorts["official"]["cases"]["complete"]["metrics"][arm]["correct"] >= 814
    for name, flags in gate["per_cohort"].items():
        values = cohorts[name]["cases"]["complete"]["metrics"]
        score, anchor = values[arm], values[ANCHOR]
        flags.update({"accuracy_at_least_minimum_repair": score["correct"] >= anchor["correct"],
                      "macro_f1_at_least_minimum_repair": score["macro_f1"] >= anchor["macro_f1"] - 1e-12,
                      **{f"{label}_recall_at_least_minimum_repair": score["recall"][label]["hits"] >= anchor["recall"][label]["hits"]
                         for label in F.LABELS}})
        gate["compared_to"][name] = (*gate["compared_to"][name], ANCHOR)
    score, anchor = pooled["metrics"][arm], pooled["metrics"][ANCHOR]
    gate["checks"].update({"pooled_correct_at_least_minimum_repair": score["correct"] >= anchor["correct"],
                           "pooled_macro_f1_at_least_minimum_repair": score["macro_f1"] >= anchor["macro_f1"] - 1e-12})
    gate["passed"] = all(gate["checks"].values()) and all(all(check.values()) for check in gate["per_cohort"].values())
    return gate


def score_pool(cohorts, pooled):
    sizes = [cohorts[group]["n"] for group in F.DISJOINT_GROUPS]
    for arm in candidate.MODES:
        results = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in F.DISJOINT_GROUPS]
        summary = F.measures(np.asarray([entry["confusion"] for entry in results]).sum(0))
        summary["sample_weighted_macro_f1"] = float(np.average([entry["macro_f1"] for entry in results], weights=sizes))
        pooled["metrics"][arm] = summary


def acoustic_coverage(records):
    records = list(records)
    windows = [window for record in records for window in record["windows"]]
    return {"clips": len(records), "windows": len(windows),
            "cue_windows": sum(window["cue_scores"] is not None for window in windows),
            "learned_windows": sum(window["emotion2vec_scores"] is not None for window in windows),
            "clips_with_two_cue_windows": sum(all(window["cue_scores"] is not None for window in record["windows"])
                                               for record in records),
            "clips_with_two_learned_windows": sum(all(window["emotion2vec_scores"] is not None for window in record["windows"])
                                                   for record in records)}


def full_evaluation(args):
    config, archived, cor_policy, dynamic_results, dynamic_policy, fixed_result, visual_result, fixed_policy = map(
        F.read_json, (args.policy, args.corroborated_results, args.corroborated_policy, args.dynamic_results, args.dynamic_policy,
                      args.fixed_results, args.visual_results, args.fixed_policy))
    old_args = verify_identity(args, config, archived, cor_policy, dynamic_results, dynamic_policy, fixed_result,
                               visual_result, fixed_policy)
    stack = VIS.load_stack(args.cache, args.model, {
        VIS.PARENT: args.confirmation_model, VIS.REPLAY.EVIDENCE: args.evidence_model})
    _, vision_model, supported, _ = stack
    visual_config, _ = vision_model
    jobs, requested, original, identity = VIS.read_receipts(args, visual_config)
    supplemental, vision_receipt = dynamic.supplemental_windows(old_args, identity)
    if vision_receipt != archived["supplemental_observation"]:
        raise ValueError("The acoustic study requires exact original/supplemental visual evidence")
    acoustic = audio.verify_receipt(args.acoustic_jobs, args.acoustic_receipt, args.policy, config["acoustic_model_identity"])
    acoustic_cohorts = F.read_json(args.acoustic_jobs)["cohorts"]
    if set(acoustic_cohorts) != set(archived["provenance"]):
        raise ValueError("Acoustic authorization differs from the registered cohorts")
    development, source_seen, media_seen = VIS.verify_development(args.cache, args, visual_config)
    known = {source for phase in ("train", "valid") for source in F.group_ids(F.read_full_report(args.cache, phase)["rows"])}
    cohorts, diagnostics, coverage = archived["cohorts"], {}, {}
    seen_acoustic_paths = set()
    repair_policy = cor_policy["arms"][ANCHOR]["policy"]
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
        old = dynamic.fixed.prepared.current_cohort(dataset, unlabeled, blocks, released, vision_model,
                                                      supported["experts"], windows)
        stream = dynamic.fixed.prepared.current_cohort(dataset, unlabeled, blocks, released, vision_model,
                                                         supported["experts"], {**windows, **extra})
        if not np.array_equal(old["prior"], stream["prior"], equal_nan=True):
            raise ValueError(f"{name} enlarged windows changed the original teacher")
        selected = [row["id"] for row, use in zip(rows, stream["eligible"], strict=True) if use]
        received = acoustic.get(path, {})
        seen_acoustic_paths.add(path)
        acoustic_scope = {"n": count, "actual_complete": len(selected), "source_feature_report_sha256": F.sha_file(report_path),
                          "test_ids_sha256": report["selected_ids_sha256"]}
        if selected != list(received) or acoustic_cohorts[name] != acoustic_scope:
            raise ValueError(f"{name} changed the frozen physically complete acoustic scope")
        if manifest is not None:
            expected = {row["id"]: row["raw_sha256"] for row in manifest["rows"]}
            if any(row["raw_sha256"] != expected[clip] for clip, row in received.items()):
                raise ValueError(f"{name} changed the registered raw acoustic input")
        audio.verify_physical(dataset, received, {**windows, **extra})
        stream["acoustic_window_records"] = [received.get(row["id"]) for row in rows]
        coverage[name] = acoustic_coverage(received.values())
        fixed = dynamic.fixed.review.infer(dynamic.fixed.review.adapt(old, visual_config),
                                           fixed_policy["arms"][dynamic.FIXED]["policies"])
        old_dynamic = dynamic.checked_guard_outputs(stream, dynamic_policy)
        old_cor = corroborated.checked_predictions(stream, cor_policy)
        result = check_predictions(stream, config, old_cor[ANCHOR], repair_policy)
        predictions = {arm: F.labels(values) for arm, values in {
            dynamic.PRIOR: stream["prior"], dynamic.FIXED: fixed, **old_dynamic, **old_cor, **result}.items()}
        controls = F.replay(dataset, rows)
        if controls["complete"][F.BASE] != stream["base_labels"].tolist():
            raise ValueError(f"{name} changed baseline desktop feature lineage")
        for case in controls:
            controls[case]["desktop_fixed_v1"] = archive[case]["desktop_fixed_v1"]
            controls[case].update({arm: predictions[arm] if case == "complete" else archive[case]["teacher"]
                                   for arm in (*old_dynamic, *old_cor)})
        slices = {name: np.arange(count)}
        if name == "official":
            slices["unseen_sources"] = np.flatnonzero(~np.isin(sources, tuple(known)))
            target = dynamic.intensity.read_strength(args.meta, "test", report)
            strength = F.summarize_strength(target, result, np.flatnonzero(stream["eligible"]))
            for key, entry in strength.items():
                archived["strength"][key].update(entry)
            sub_ids = [rows[i]["id"] for i in slices["unseen_sources"] if rows[i]["id"] in received]
            coverage["unseen_sources"] = acoustic_coverage(received[key] for key in sub_ids)
        for cohort, indices in slices.items():
            record = cohorts[cohort]
            if len(indices) != record["n"] or F.id_digest([rows[i] for i in indices]) != record["test_ids_sha256"]:
                raise ValueError(f"{cohort} changed frozen clip membership or order")
            dynamic.score_group(rows, indices, record["cases"], archive, predictions, controls, candidate.MODES)
            compare_anchor(rows, indices, record["cases"], archive, predictions)
        diagnostics[name] = []
        for i, row in enumerate(rows):
            before = predictions[ANCHOR][i]
            updates = {arm: predictions[arm][i] for arm in candidate.MODES if predictions[arm][i] != before}
            if updates:
                diagnostics[name].append({"id": row["id"], "truth": row["truth"]["full"], "prior": before,
                                          "prior_visual": predictions[dynamic.PRIOR][i],
                                          "basic_desktop": str(stream["base_labels"][i]), "updated": updates})
        print("Replayed", name, count, "videos,", len(selected), "physical acoustic clips,", len(F.CASES), "conditions", flush=True)
    if set(acoustic) != seen_acoustic_paths:
        raise ValueError("Acoustic receipt includes unexpected evaluation cohorts")
    pooled = archived["nonoverlap"]
    score_pool(cohorts, pooled)
    gates = {arm: release_gate(cohorts, pooled, arm) for arm in candidate.MODES}
    F.save_json(args.output, {"released_commit": archived["released_commit"], "arms": [*archived["arms"], *candidate.MODES],
                              "cases": archived["cases"], "cohorts": cohorts, "nonoverlap": pooled, "release_gate": gates,
                              "model_config": config, "model_sha256": F.sha_file(args.policy),
                              "prior_results_sha256": F.sha_file(args.corroborated_results),
                              "dynamic_results_sha256": F.sha_file(args.dynamic_results),
                              "provenance": archived["provenance"], "cmma_development_manifests": development,
                              "supplemental_observation": vision_receipt, "visual_model_identity": identity,
                              "acoustic_observation": {"jobs_sha256": F.sha_file(args.acoustic_jobs),
                                                       "receipt_sha256": F.sha_file(args.acoustic_receipt),
                                                       "model_identity": config["acoustic_model_identity"],
                                                       "cohorts": coverage},
                              "strength": archived["strength"], "changed_rows": diagnostics})
    print({arm: value["passed"] for arm, value in gates.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("cache", "model", "policy", "development", "corroborated-results", "corroborated-policy",
                   "dynamic-results", "dynamic-policy", "fixed-results", "fixed-policy", "visual-results",
                   "confirmation-model", "evidence-model", "jobs", "window-receipt", "development-window-receipt",
                   "meta", "supplemental-development", "supplemental-jobs", "supplemental-window-receipt",
                   "acoustic-development", "acoustic-jobs", "acoustic-receipt", "output"):
        parser.add_argument("--" + source, type=Path, required=True)
    parser.add_argument("--source-screen", type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        full_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
