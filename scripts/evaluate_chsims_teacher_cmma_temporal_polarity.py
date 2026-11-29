"""Replay the polarity-protected temporal models on seven frozen cohorts."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_temporal_polarity as candidate
from scripts import evaluate_chsims_teacher_cmma_temporal_head as temporal


F, VIS, DYNAMIC = temporal.F, temporal.VIS, temporal.DYNAMIC
SEGMENT, COR = temporal.segment, temporal.COR
ANCHOR, RESERVE = temporal.ANCHOR, temporal.RESERVE
ORDERED, POOLED = temporal.candidate.MODES
PROTECT_ONLY = "cmma_temporal_polarity_protect_only"
WITHOUT_LATE = "cmma_temporal_polarity_without_late"
REFERENCES = {**temporal.REFERENCES, "paired_vs_predecessor_temporal": ORDERED,
              "paired_vs_predecessor_temporal_pooled": POOLED}
TRACKED = {"official": ("video_0036/0023", "test15/00001", "test12/00017", "aqgy5_0011/00014", "test14/00011"),
           "cmma_326": ("C_2582/C_2582_U_2",)}


def load_ancestry(args):
    new, archive, prior, ac_report, ac_config = map(F.read_json, (
        args.policy, args.previous_temporal_results, args.previous_temporal_policy, args.segment_results, args.segment_policy))
    earlier = tuple(F.read_json(path) for path in (args.corroborated_results, args.corroborated_policy, args.dynamic_results,
                    args.dynamic_policy, args.fixed_results, args.visual_results, args.fixed_policy))
    old_args = SimpleNamespace(**{**vars(args), "policy": args.previous_temporal_policy})
    previous_audio, previous_dynamic = temporal.verify_identity(old_args, prior, ac_report, ac_config, earlier)
    hashes = {"implementation": F.sha_file(Path(candidate.__file__)),
              "previous_temporal_model_sha256": F.sha_file(args.previous_temporal_policy),
              "development_sha256": F.sha_file(args.development),
              "additional_development_sha256": F.sha_file(args.additional_development),
              "visual_development_sha256": F.sha_file(args.supplemental_development),
              "acoustic_development_sha256": F.sha_file(args.acoustic_development),
              "repair_model_sha256": F.sha_file(args.corroborated_policy)}
    if (any(new.get(k) != value for k, value in hashes.items()) or set(new["arms"]) != set(candidate.MODES)
            or new["additional_development"] != prior["additional_development"]):
        raise ValueError("The temporal polarity policy differs from its frozen model and development evidence")
    if (archive["model_sha256"] != hashes["previous_temporal_model_sha256"] or archive["model_config"] != prior
            or archive["prior_results_sha256"] != F.sha_file(args.segment_results)
            or archive["acoustic_observation"] != ac_report["acoustic_observation"]
            or archive["supplemental_observation"] != ac_report["supplemental_observation"]
            or archive["released_commit"] != ac_report["released_commit"]
            or tuple(archive["arms"]) != (*ac_report["arms"], *temporal.candidate.MODES)
            or set(archive["cases"]) != set(F.CASES)
            or set(archive["cohorts"]) != {*F.TEST_GROUPS, RESERVE}):
        raise ValueError("The seven-group prior archive does not match the original temporal replay")
    _, repair, _, dynamic, _, _, fixed = earlier
    return new, archive, prior, (fixed, dynamic, repair, ac_config, prior), old_args, previous_audio, previous_dynamic


def compare_experiments(rows, indices, cases, predictions, archive):
    truth = F.numbers(rows, "full")[indices]
    for condition, entry in cases.items():
        metrics = entry["metrics"]
        old_missing = archive[condition]["teacher"]
        for arm in candidate.MODES:
            labels = predictions[arm] if condition == "complete" else old_missing
            values = DYNAMIC.fixed.encoded(labels)[indices]
            references = {**REFERENCES}
            if arm not in (WITHOUT_LATE, PROTECT_ONLY):
                references.update({"paired_vs_matched_without_late": WITHOUT_LATE,
                                   "paired_vs_protection_only": PROTECT_ONLY})
            for column, arm_before in references.items():
                before = predictions[arm_before] if condition == "complete" else old_missing
                old = DYNAMIC.fixed.encoded(before)[indices]
                paired = F.paired(truth, old, values, metrics[arm_before], metrics[arm])
                if condition == "complete":
                    independent = F.compare(rows, "full", before, labels, indices)
                    if any(paired[k] != independent[k] for k in ("corrected", "regressed")):
                        raise ValueError(f"Paired rewrites disagree for {arm}/{arm_before}")
                    key = "candidate_minus_reference_95_source_bootstrap"
                    paired[key] = independent[key]
                    if arm_before == ORDERED:
                        trans = Counter((a, b, label) for a, b, label in zip(old, values, truth, strict=True) if a != b)
                        paired["transitions"] = [
                            {"from": F.CLASSES[a], "to": F.CLASSES[b], "truth": F.LABELS[label], "count": n}
                            for (a, b, label), n in sorted(trans.items())
                        ]
                entry.setdefault(column, {})[arm] = paired


def current_outputs(stream, config, prior, repair):
    eligible = stream["eligible"]
    anchor = COR.candidate.infer(stream, repair)
    outputs = {arm: candidate.infer(stream, config["arms"][arm]["policy"], repair, prior) for arm in candidate.MODES}
    for arm, value in outputs.items():
        if value.shape != anchor.shape or not np.array_equal(value[~eligible], anchor[~eligible], equal_nan=True):
            raise ValueError(f"{arm} changed incomplete-scope rows or the probability shape")
        selected = value[eligible]
        if not (np.isfinite(selected).all() and (selected >= 0.).all() and np.allclose(selected.sum(1), 1.)):
            raise ValueError(f"{arm} emitted unnormalized full-input probabilities")
    return outputs


def score_group(rows, indices, record, archive, prior, controls, outputs):
    if len(indices) != record["n"] or F.id_digest([rows[i] for i in indices]) != record["test_ids_sha256"]:
        raise ValueError("The current partition changed frozen clip membership or order")
    decoded = {**prior, **{arm: F.labels(value) for arm, value in outputs.items()}}
    for scenario, variants in controls.items():
        variants.update({arm: prior[arm] if scenario == "complete" else archive[scenario]["teacher"]
                         for arm in temporal.candidate.MODES})
    DYNAMIC.score_group(rows, indices, record["cases"], archive, decoded, controls, candidate.MODES)
    compare_experiments(rows, indices, record["cases"], decoded, archive)
    if "available_arms" in record:
        record["available_arms"].extend(candidate.MODES)
    return decoded


def changed_rows(rows, predictions, archive):
    changes = []
    for i, row in enumerate(rows):
        comparison = predictions[ORDERED][i]
        revised = {arm: predictions[arm][i] for arm in candidate.MODES if predictions[arm][i] != comparison}
        if revised:
            changes.append({"id": row["id"], "truth": row["truth"]["full"], "prior": comparison,
                            "minimum_repair": predictions[ANCHOR][i], "published": archive["complete"]["teacher"][i],
                            "updated": revised})
    return changes


def tracked_predictions(name, rows, decoded, archive, outputs):
    watched = set(TRACKED.get(name, ()))
    records = {}
    for i, row in enumerate(rows):
        identifier = row["id"]
        if identifier in watched:
            records[identifier] = {"truth": row["truth"]["full"],
                                   "minimum_repair": decoded[ANCHOR][i], "published": archive["complete"]["teacher"][i],
                                   "preceding_temporal": decoded[ORDERED][i],
                                   "candidate_labels": {arm: decoded[arm][i] for arm in candidate.MODES},
                                   "candidate_scores": {arm: dict(zip(F.LABELS, values[i].tolist(), strict=True))
                                                        for arm, values in outputs.items()}}
    if set(records) != watched:
        raise ValueError("Missing clip in a registered posthoc audit")
    return records


def release_gate(cohorts, pooled, arm):
    gate = SEGMENT.release_gate(cohorts, pooled, arm)
    cmma = cohorts["cmma_326"]["cases"]["complete"]["metrics"]
    score, prior = cmma[arm], cmma[ORDERED]
    gate["checks"].update({
        "preserves_cmma326_last_ordered_correct": score["correct"] >= prior["correct"],
        "preserves_cmma326_last_ordered_macro_f1": score["macro_f1"] >= prior["macro_f1"] - 1e-12,
        "preserves_cmma326_last_ordered_neutral_recall": score["recall"]["neutral"]["hits"] >= prior["recall"]["neutral"]["hits"],
        "preserves_cmma326_last_ordered_negative_recall": score["recall"]["negative"]["hits"] >= prior["recall"]["negative"]["hits"],
        "new_source_reserve_correct_at_least_43": cohorts[RESERVE]["cases"]["complete"]["metrics"][arm]["correct"] >= 43,
    })
    gate["passed"] = all(gate["checks"].values()) and all(all(check.values()) for check in gate["per_cohort"].values())
    return gate


def replay_inputs(args, archived, previous, policies, reserve_args, old_audio, old_dynamic):
    stack = VIS.load_stack(args.cache, args.model, {
        VIS.PARENT: args.confirmation_model, VIS.REPLAY.EVIDENCE: args.evidence_model})
    jobs, requested, original, vision_identity = VIS.read_receipts(args, stack[1][0])
    supplemental, visual_receipt = DYNAMIC.supplemental_windows(old_dynamic, vision_identity)
    if visual_receipt != archived["supplemental_observation"]:
        raise ValueError("This study requires the unchanged prior visual evidence")
    acoustic = SEGMENT.audio.verify_receipt(args.acoustic_jobs, args.acoustic_receipt, old_audio.policy,
                                            previous["acoustic_model_identity"])
    development, source_seen, media_seen = VIS.verify_development(args.cache, args, stack[1][0])
    known = {source for phase in ("train", "valid") for source in F.group_ids(F.read_full_report(args.cache, phase)["rows"])}
    def registered_cohorts():
        for name, dataset, _, report_path, count in VIS.prior.cohort_paths(args.cache):
            report, manifest = (F.read_full_report(args.cache, "test"), None) if name == "official" else F.read_external(dataset, count)
            rows = report["rows"]
            temporal.lineage(args.cache, dataset, manifest, rows, source_seen, media_seen)
            path, needed, stamp, archive, blocks, released = VIS.source_output(
                args.cache, name, dataset, report_path, count, report, stack)
            if jobs["cohorts"][name] != stamp or requested.get(path, []) != needed or archived["provenance"][name] != stamp:
                raise ValueError(f"{name} changed the prior physical feature scope")
            windows = VIS.check_visual_windows(dataset, manifest, original.get(path, []))
            extra = VIS.check_visual_windows(dataset, manifest, supplemental.get(path, []))
            if set(windows) & set(extra):
                raise ValueError(f"{name} overlaps the original and additional visual observations")
            streams, prior, _ = temporal.engine(stack, dataset, path, report, manifest, blocks, released, windows,
                                                 {**windows, **extra}, acoustic[path], policies)
            controls = temporal.control_predictions(dataset, rows, streams, archive, prior)
            slices = {name: np.arange(count)}
            if name == "official":
                slices["unseen_sources"] = np.flatnonzero(~np.isin(F.group_ids(rows), tuple(known)))
            yield name, report, rows, streams, prior, archive, controls, slices
        reserve, rows, streams, prior, archive, controls = temporal.reserve_inputs(
            reserve_args, stack, previous, vision_identity, policies, source_seen, media_seen)
        if any(value != archived["cohorts"][RESERVE][key] for key, value in reserve.items()):
            raise ValueError("The fresh 90-source replay changed registration or evidence from the previous study")
        yield RESERVE, None, rows, streams, prior, archive, controls, {RESERVE: np.arange(len(rows))}
    return development, visual_receipt, vision_identity, registered_cohorts()


def full_evaluation(args):
    settings, archived, previous, policies, reserve_args, old_audio, old_dynamic = load_ancestry(args)
    repair = policies[2]["arms"][ANCHOR]["policy"]
    original_head = previous["arms"][ORDERED]["policy"]
    development, visual_receipt, vision_identity, groups = replay_inputs(
        args, archived, previous, policies, reserve_args, old_audio, old_dynamic)
    cohorts, diagnostics, raw_state = archived["cohorts"], {}, {}
    for name, report, rows, streams, prior, archive, controls, slices in groups:
        outputs = current_outputs(streams, settings, original_head, repair)
        if report is not None and name == "official":
            target = DYNAMIC.intensity.read_strength(args.meta, "test", report)
            statistics = F.summarize_strength(target, outputs, np.flatnonzero(streams["eligible"]))
            for key, value in statistics.items():
                archived["strength"][key].update(value)
        for cohort, index in slices.items():
            decoded = score_group(rows, index, cohorts[cohort], archive, prior, controls, outputs)
        diagnostics[name] = changed_rows(rows, decoded, archive)
        if name in TRACKED:
            raw_state[name] = tracked_predictions(name, rows, decoded, archive, outputs)
        print("Replayed", name, len(rows), "videos across", len(F.CASES), "conditions", flush=True)
    pooled = archived["nonoverlap"]
    sizes = [cohorts[group]["n"] for group in F.DISJOINT_GROUPS]
    for arm in candidate.MODES:
        values = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in F.DISJOINT_GROUPS]
        summary = F.measures(np.asarray([value["confusion"] for value in values]).sum(0))
        summary["sample_weighted_macro_f1"] = float(np.average([v["macro_f1"] for v in values], weights=sizes))
        pooled["metrics"][arm] = summary
    gate = {arm: release_gate(cohorts, pooled, arm) for arm in candidate.MODES}
    for arm, result in gate.items():
        result["tracked_cases"] = {identifier: row["candidate_labels"][arm] == row["truth"]
                                   for items in raw_state.values() for identifier, row in items.items()}
    F.save_json(args.output, {"released_commit": archived["released_commit"], "arms": [*archived["arms"], *candidate.MODES],
                              "cases": archived["cases"], "cohorts": cohorts, "nonoverlap": pooled,
                              "release_gate": gate, "model_config": settings, "model_sha256": F.sha_file(args.policy),
                              "prior_results_sha256": F.sha_file(args.previous_temporal_results),
                              "provenance": archived["provenance"], "cmma_development_manifests": development,
                              "acoustic_observation": archived["acoustic_observation"], "supplemental_observation": visual_receipt,
                              "visual_model_identity": vision_identity, "strength": archived["strength"], "changed_rows": diagnostics,
                              "tracked_predictions": raw_state})
    print({arm: value["passed"] for arm, value in gate.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "model", "policy", "previous-temporal-results", "previous-temporal-policy", "development",
                "segment-results", "segment-policy", "corroborated-results", "corroborated-policy", "dynamic-results",
                "dynamic-policy", "fixed-results", "fixed-policy", "visual-results", "confirmation-model", "evidence-model",
                "jobs", "window-receipt", "development-window-receipt", "meta", "supplemental-development",
                "supplemental-jobs", "supplemental-window-receipt", "acoustic-development", "acoustic-jobs", "acoustic-receipt",
                "additional-development", "reserve", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--source-screen", type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        full_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
