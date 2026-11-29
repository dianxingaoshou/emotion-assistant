"""Replay the frozen temporal head on registered full and missing-input cohorts."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_temporal_head as candidate
from scripts import evaluate_chsims_teacher_cmma_segment_acoustic as segment


F, VIS, DYNAMIC = segment.F, segment.VIS, segment.dynamic
COR = segment.corroborated
ANCHOR = segment.ANCHOR
RESERVE = "cmma_new_source_90"
POOLED = "cmma_temporal_weak_affect_pooled"
REFERENCES = {**segment.REFERENCES, "paired_vs_segment_acoustics": segment.candidate.ARM,
              "paired_vs_segment_acoustics_no_local": segment.candidate.WITHOUT_LOCAL}


def verify_identity(args, config, prior, previous, earlier):
    old_args = SimpleNamespace(**{**vars(args), "policy": args.segment_policy})
    dynamic_args = segment.verify_identity(old_args, previous, *earlier)
    hashes = {
        "implementation": F.sha_file(Path(candidate.__file__)),
        "prior_model_sha256": F.sha_file(args.model),
        "development_sha256": F.sha_file(args.development),
        "supplemental_development_sha256": F.sha_file(args.supplemental_development),
        "acoustic_development_sha256": F.sha_file(args.acoustic_development),
        "previous_corroborated_model_sha256": F.sha_file(args.corroborated_policy),
        "previous_dynamic_model_sha256": F.sha_file(args.dynamic_policy),
        "previous_acoustic_model_sha256": F.sha_file(args.segment_policy),
        "additional_development_sha256": F.sha_file(args.additional_development) if args.additional_development else None,
    }
    if (any(config.get(key) != value for key, value in hashes.items())
            or config["acoustic_model_identity"] != previous["acoustic_model_identity"]
            or set(config["arms"]) != set(candidate.MODES)):
        raise ValueError("The temporal head does not match the frozen policy and development evidence")
    if (prior["model_sha256"] != hashes["previous_acoustic_model_sha256"] or prior["model_config"] != previous
            or prior["prior_results_sha256"] != F.sha_file(args.corroborated_results)
            or prior["dynamic_results_sha256"] != F.sha_file(args.dynamic_results)
            or prior["acoustic_observation"]["jobs_sha256"] != F.sha_file(args.acoustic_jobs)
            or prior["acoustic_observation"]["receipt_sha256"] != F.sha_file(args.acoustic_receipt)
            or tuple(prior["arms"]) != (*DYNAMIC.ARMS, *COR.candidate.MODES, *segment.candidate.MODES)
            or set(prior["cohorts"]) != set(F.TEST_GROUPS)
            or set(prior["cases"]) != set(F.CASES)):
        raise ValueError("The prior report does not match the frozen segment-acoustic evaluation")
    return old_args, dynamic_args


def compare_experiments(rows, indices, cases, prediction, missing):
    truth = F.numbers(rows, "full")[indices]
    for condition, summary in cases.items():
        metrics = summary["metrics"]
        for arm in candidate.MODES:
            values = prediction[arm] if condition == "complete" else missing[condition]["teacher"]
            new = DYNAMIC.fixed.encoded(values)[indices]
            refs = {**REFERENCES, "paired_vs_matched_temporal_pooled": POOLED} if arm != POOLED else REFERENCES
            for name, reference in refs.items():
                old = prediction[reference] if condition == "complete" else missing[condition]["teacher"]
                old_labels = DYNAMIC.fixed.encoded(old)[indices]
                paired = F.paired(truth, old_labels, new, metrics[reference], metrics[arm])
                if condition == "complete":
                    independent = F.compare(rows, "full", old, values, indices)
                    if any(paired[key] != independent[key] for key in ("corrected", "regressed")):
                        raise ValueError(f"Independent paired metrics disagree for {arm}/{reference}")
                    key = "candidate_minus_reference_95_source_bootstrap"
                    paired[key] = independent[key]
                summary.setdefault(name, {})[arm] = paired


def engine(stack, dataset, path, report, manifest, blocks, released, window_original, window_all, sound, policies):
    _, model, supported, _ = stack
    unlabeled = {**report, "rows": [{"id": row["id"]} for row in report["rows"]]}
    prep = DYNAMIC.fixed.prepared.current_cohort
    old = prep(dataset, unlabeled, blocks, released, model, supported["experts"], window_original)
    streams = prep(dataset, unlabeled, blocks, released, model, supported["experts"], window_all)
    if not np.array_equal(old["prior"], streams["prior"], equal_nan=True):
        raise ValueError(f"Shared windows changed the original teacher's decisions in {path}")
    identifiers = [row["id"] for row in report["rows"]]
    selected = [identifier for identifier, keep in zip(identifiers, streams["eligible"], strict=True) if keep]
    if selected != list(sound):
        raise ValueError(f"Acoustic windows do not match the full physical mask in {path}")
    segment.audio.verify_physical(dataset, sound, window_all)
    if manifest is not None:
        source = {row["id"]: row["raw_sha256"] for row in manifest["rows"]}
        if any(row["raw_sha256"] != source[key] for key, row in sound.items()):
            raise ValueError(f"Acoustic windows do not match the registered originals in {path}")
    streams["acoustic_window_records"] = [sound.get(identifier) for identifier in identifiers]
    fixed_policy, dynamic_policy, cor_policy, segment_policy, settings = policies
    fixed = DYNAMIC.fixed.review.infer(DYNAMIC.fixed.review.adapt(old, model[0]),
                                       fixed_policy["arms"][DYNAMIC.FIXED]["policies"])
    old_dynamic = DYNAMIC.checked_guard_outputs(streams, dynamic_policy)
    cor = COR.checked_predictions(streams, cor_policy)
    repair = cor_policy["arms"][ANCHOR]["policy"]
    prior = segment.check_predictions(streams, segment_policy, cor[ANCHOR], repair)
    after = {arm: candidate.infer(streams, settings["arms"][arm]["policy"], repair) for arm in candidate.MODES}
    reference = cor[ANCHOR]
    eligibility = streams["eligible"]
    for arm, probabilities in after.items():
        if probabilities.shape != reference.shape or not np.array_equal(probabilities[~eligibility],
                                                                        reference[~eligibility], equal_nan=True):
            raise ValueError(f"{arm} changed invalid or incomplete predictions in {path}")
        verified = probabilities[eligibility]
        if not (np.isfinite(verified).all() and (verified >= 0.).all() and np.allclose(verified.sum(1), 1.)):
            raise ValueError(f"{arm} emitted invalid probabilities in {path}")
    decoded = {arm: F.labels(v) for arm, v in {
        DYNAMIC.PRIOR: old["prior"], DYNAMIC.FIXED: fixed, **old_dynamic, **cor, **prior, **after}.items()}
    return streams, decoded, after


def control_predictions(dataset, rows, stream, archive, predictions):
    choices = F.replay(dataset, rows)
    if choices["complete"][F.BASE] != stream["base_labels"].tolist():
        raise ValueError(f"{dataset.name} changed the independent basic-desktop replay")
    frozen_full_only = set(predictions) - {DYNAMIC.PRIOR, DYNAMIC.FIXED, *candidate.MODES}
    for name, controls in choices.items():
        tape = archive[name]
        controls.update({arm: tape[arm] for arm in ("desktop_fixed_v1", "minicpm_audio_hybrid")})
        controls.update({arm: predictions[arm] if name == "complete" else tape["teacher"] for arm in frozen_full_only})
    return choices


def changes(rows, predictions):
    output = []
    for i, row in enumerate(rows):
        before = predictions[ANCHOR][i]
        updated = {arm: predictions[arm][i] for arm in candidate.MODES if predictions[arm][i] != before}
        if updated:
            output.append({"id": row["id"], "truth": row["truth"]["full"], "prior": before, "updated": updated})
    return output


def lineage(cache, dataset, manifest, rows, source_seen, media_seen):
    sources = set(F.group_ids(rows))
    previous_fingerprints = []
    if sources & source_seen:
        raise ValueError(f"{dataset.name} overlaps a registered development or another test source")
    source_seen.update(sources)
    if manifest is not None:
        hashes = {row["raw_sha256"] for row in manifest["rows"]}
        if len(hashes) != len(rows) or media_seen & hashes:
            raise ValueError(f"{dataset.name} overlaps a development or another evaluation video")
        media_seen.update(hashes)
    if dataset.name == "cmma-temporal-fresh-test":
        if (manifest is None or manifest.get("author_split") != "train" or manifest.get("experimental_split") != "heldout"
                or len(sources) != len(rows)):
            raise ValueError("Reserve must be a labeled, never-used author-train conversation per row")
        selection_path = dataset / "selection.json"
        selection = F.read_json(selection_path)
        if (manifest["selection_sha256"] != F.sha_file(selection_path)
                or manifest["selection_uses_model_predictions"] is not False
                or manifest["verified_distinct_sources_and_raw"] is not True
                or manifest["quota"] != dict.fromkeys(F.LABELS, 30)
                or Counter(row["truth"]["full"] for row in rows) != manifest["quota"]
                or any(not all(observed[key] == value for key, value in registered.items())
                       for observed, registered in zip(manifest["rows"], selection["rows"], strict=True))):
            raise ValueError("Reserve recording and annotation lineage differ from the locked source selection")
        known = {cache.parent / relative for relative in ("cmma-timeline", "cmma-source-review", "cmma-all-unseen", "cmma-untouched")}
        for pattern in ("cmma-*/cohort.json", "cmma-*/*/cohort.json"):
            known.update(path.parent for path in cache.parent.glob(pattern))
        for prior in sorted(known - {dataset}):
            path = prior / "cohort.json"
            if not path.is_file():
                continue
            register = F.read_json(path)
            previous_sources = set(F.group_ids(register["rows"]))
            previous_hashes = {row["raw_sha256"] for row in register["rows"] if row.get("raw_sha256")}
            if sources & previous_sources or hashes & previous_hashes:
                raise ValueError(f"Reserve overlaps the independently checked prior manifest {prior.name}")
            previous_fingerprints.append({"path": path.relative_to(cache.parent).as_posix(), "sha256": F.sha_file(path)})
    return previous_fingerprints


def reserve_receipts(args, dataset, report, manifest, visual_identity, acoustic_identity):
    path = dataset.name
    window_jobs, window_observations = (
        dataset / "temporal-visual-jobs.json", dataset / "temporal-visual-evidence.json")
    sound_jobs, sound_observations = (
        dataset / "temporal-acoustic-jobs.json", dataset / "temporal-acoustic-evidence.json")
    wj, wr, sj = map(F.read_json, (window_jobs, window_observations, sound_jobs))
    digest = F.sha_file(args.policy)
    for request in (wj, sj):
        if (request["feature_report_sha256"] != F.sha_file(dataset / "report.json")
                or request["cohort_sha256"] != F.sha_file(dataset / "cohort.json")
                or request["registered_ids_sha256"] != report["selected_ids_sha256"]
                or request["selection_uses_labels"] is not False or request["frozen_policy_sha256"] != digest):
            raise ValueError("Reserve extraction is not bound to the registered raw cohort and frozen policy")
    if (wr["model_identity"] != visual_identity or wr["jobs_sha256"] != F.sha_file(window_jobs)
            or wr["frozen_policy_sha256"] != digest or wr["protocol"] != visual_identity["protocol"]
            or wj["protocol"] != wr["protocol"]):
        raise ValueError("Reserve visual evidence did not use the matched extraction identity")
    seen = DYNAMIC.supplemental.merge_windows(wj, wr)
    sound = segment.audio.verify_receipt(sound_jobs, sound_observations, args.policy, acoustic_identity)
    if set(seen) != {path} or set(sound) != {path} or list(seen[path]) != list(sound[path]):
        raise ValueError("Reserve visual and acoustic jobs are not aligned")
    verified = VIS.check_visual_windows(dataset, manifest, list(seen[path].values()))
    return verified, sound[path], {"visual_jobs_sha256": F.sha_file(window_jobs), "visual_receipt_sha256": F.sha_file(window_observations),
                                    "acoustic_jobs_sha256": F.sha_file(sound_jobs), "acoustic_receipt_sha256": F.sha_file(sound_observations)}


def reserve_inputs(args, stack, settings, vision_identity, policies, source_seen, media_seen):
    dataset = args.reserve.resolve()
    manifest = F.read_json(dataset / "cohort.json")
    count = len(manifest["rows"])
    if dataset.name != "cmma-temporal-fresh-test" or count != 90:
        raise ValueError("Expected the frozen 90-clip source reserve")
    selection_sha = F.sha_file(dataset / "selection.json")
    if (settings.get("additional_development") or {}).get("reserve_selection_sha256") != selection_sha:
        raise ValueError("The reserve selection differs from the independent sources sealed before fitting")
    report, manifest = F.read_external(dataset, count)
    rows = report["rows"]
    exclusions = lineage(args.cache, dataset, manifest, rows, source_seen, media_seen)
    path, required, stamp, archive, blocks, released = VIS.source_output(
        args.cache, RESERVE, dataset, dataset / "report.json", count, report, stack)
    all_windows, sound, digests = reserve_receipts(args, dataset, report, manifest, vision_identity, settings["acoustic_model_identity"])
    old_windows = {identifier: all_windows[identifier] for identifier in required}
    frozen, active = VIS.visual.infer_complete(blocks, released, stack[1], stack[2]["experts"],
                                                [row["id"] for row in rows], old_windows)
    physical = np.zeros(count, dtype=bool)
    physical[active] = True
    need = DYNAMIC.supplemental.scope(frozen[VIS.visual.ARM], physical)
    window_scope = set(required) | {row["id"] for row, keep in zip(rows, need, strict=True) if keep}
    stream, predicted, _ = engine(stack, dataset, path, report, manifest, blocks, released, old_windows,
                                  {clip: row for clip, row in all_windows.items() if clip in window_scope}, sound, policies)
    controls = control_predictions(dataset, rows, stream, archive, predicted)
    record = {"n": count, "test_ids_sha256": report["selected_ids_sha256"], "selection": manifest["selection"],
              "source": manifest["source"], "author_split": manifest["author_split"],
              "experiment_split": manifest["experimental_split"], "source_count": len(set(F.group_ids(rows))),
              "selection_sha256": selection_sha,
              "manifest_sha256": F.sha_file(dataset / "cohort.json"), "prior_manifests_verified": exclusions,
              "encoder_receipts": digests, "acoustic_coverage": segment.acoustic_coverage(sound.values()), "provenance": stamp}
    return record, rows, stream, predicted, archive, controls


def reserve_benchmark(args, stack, settings, vision_identity, policies, source_seen, media_seen):
    record, rows, _, predicted, archive, controls = reserve_inputs(
        args, stack, settings, vision_identity, policies, source_seen, media_seen)
    count = record["n"]
    label = F.numbers(rows, "full")
    cases = {}
    previous = {DYNAMIC.PRIOR, DYNAMIC.FIXED}
    for condition in F.CASES:
        published = archive[condition]["teacher"]
        references = {DYNAMIC.PUBLISHED: published, **controls[condition],
                      **{key: predicted[key] if condition == "complete" else published for key in previous}}
        cases[condition] = {"n": count, "same_predictions_as_published": {},
                            "metrics": {key: F.measures(F.confusion(label, DYNAMIC.fixed.encoded(value)))
                                        for key, value in references.items()}}
    indices = np.arange(count)
    DYNAMIC.score_group(rows, indices, cases, archive, predicted, controls, candidate.MODES)
    compare_experiments(rows, indices, cases, predicted, archive)
    record.update({"cases": cases, "available_arms": list(cases["complete"]["metrics"])})
    print("Replayed source reserve", count, "videos across", len(cases), "conditions", flush=True)
    return record, changes(rows, predicted)


def full_evaluation(args):
    config, archived, previous = map(F.read_json, (args.policy, args.segment_results, args.segment_policy))
    earlier = tuple(F.read_json(path) for path in (args.corroborated_results, args.corroborated_policy, args.dynamic_results,
                    args.dynamic_policy, args.fixed_results, args.visual_results, args.fixed_policy))
    old_args, dynamic_args = verify_identity(args, config, archived, previous, earlier)
    _, cor_policy, _, dynamic_policy, _, _, fixed_policy = earlier
    policies = (fixed_policy, dynamic_policy, cor_policy, previous, config)
    stack = VIS.load_stack(args.cache, args.model, {
        VIS.PARENT: args.confirmation_model, VIS.REPLAY.EVIDENCE: args.evidence_model})
    jobs, requested, original, vision_identity = VIS.read_receipts(args, stack[1][0])
    supplemental, receipt = DYNAMIC.supplemental_windows(dynamic_args, vision_identity)
    if receipt != archived["supplemental_observation"]:
        raise ValueError("The temporal study requires the unchanged visual windows")
    acoustic = segment.audio.verify_receipt(args.acoustic_jobs, args.acoustic_receipt, old_args.policy,
                                            config["acoustic_model_identity"])
    development, source_seen, media_seen = VIS.verify_development(args.cache, args, stack[1][0])
    known = {source for phase in ("train", "valid") for source in F.group_ids(F.read_full_report(args.cache, phase)["rows"])}
    diagnostics, cohorts = {}, archived["cohorts"]
    for name, dataset, _, report_path, count in VIS.prior.cohort_paths(args.cache):
        report, manifest = (F.read_full_report(args.cache, "test"), None) if name == "official" else F.read_external(dataset, count)
        rows = report["rows"]
        lineage(args.cache, dataset, manifest, rows, source_seen, media_seen)
        path, needed, stamp, archive, blocks, released = VIS.source_output(
            args.cache, name, dataset, report_path, count, report, stack)
        if jobs["cohorts"][name] != stamp or requested.get(path, []) != needed or archived["provenance"][name] != stamp:
            raise ValueError(f"{name} no longer matches the frozen evidence")
        windows = VIS.check_visual_windows(dataset, manifest, original.get(path, []))
        extra = VIS.check_visual_windows(dataset, manifest, supplemental.get(path, []))
        if set(windows) & set(extra):
            raise ValueError(f"Duplicate supplemental windows in {name}")
        stream, predictions, probabilities = engine(stack, dataset, path, report, manifest, blocks, released, windows,
                                                      {**windows, **extra}, acoustic[path], policies)
        controls = control_predictions(dataset, rows, stream, archive, predictions)
        slices = {name: np.arange(count)}
        if name == "official":
            slices["unseen_sources"] = np.flatnonzero(~np.isin(F.group_ids(rows), tuple(known)))
            target = DYNAMIC.intensity.read_strength(args.meta, "test", report)
            strength = F.summarize_strength(target, probabilities, np.flatnonzero(stream["eligible"]))
            for key, entry in strength.items():
                archived["strength"][key].update(entry)
        for cohort, indices in slices.items():
            original_group = cohorts[cohort]
            if F.id_digest([rows[i] for i in indices]) != original_group["test_ids_sha256"] or len(indices) != original_group["n"]:
                raise ValueError(f"{cohort} changed frozen clip membership or order")
            cases = original_group["cases"]
            DYNAMIC.score_group(rows, indices, cases, archive, predictions, controls, candidate.MODES)
            compare_experiments(rows, indices, cases, predictions, archive)
        diagnostics[name] = changes(rows, predictions)
        print("Replayed", name, count, "videos across", len(F.CASES), "conditions", flush=True)
    if args.reserve:
        cohorts[RESERVE], diagnostics[RESERVE] = reserve_benchmark(
            args, stack, config, vision_identity, policies, source_seen, media_seen)
    pooled = archived["nonoverlap"]
    pooled["includes_new_source_reserve"] = False
    for arm in candidate.MODES:
        results = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in F.DISJOINT_GROUPS]
        summary = F.measures(np.asarray([value["confusion"] for value in results]).sum(0))
        summary["sample_weighted_macro_f1"] = float(np.average([v["macro_f1"] for v in results],
                                                                weights=[cohorts[group]["n"] for group in F.DISJOINT_GROUPS]))
        pooled["metrics"][arm] = summary
    gates = {arm: segment.release_gate(cohorts, pooled, arm) for arm in candidate.MODES}
    for arm, gate in gates.items():
        complete = RESERVE in cohorts
        gate["checks"]["independent_reserve_replayed"] = complete
        gate["passed"] = gate["passed"] and complete
    F.save_json(args.output, {"released_commit": archived["released_commit"], "arms": [*archived["arms"], *candidate.MODES],
                              "cases": archived["cases"], "cohorts": cohorts, "nonoverlap": pooled, "release_gate": gates,
                              "model_config": config, "model_sha256": F.sha_file(args.policy),
                              "prior_results_sha256": F.sha_file(args.segment_results),
                              "provenance": archived["provenance"], "cmma_development_manifests": development,
                              "acoustic_observation": archived["acoustic_observation"], "supplemental_observation": receipt,
                              "visual_model_identity": vision_identity, "strength": archived["strength"], "changed_rows": diagnostics})
    print({arm: flag["passed"] for arm, flag in gates.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "model", "policy", "development", "segment-results", "segment-policy", "corroborated-results",
                "corroborated-policy", "dynamic-results", "dynamic-policy", "fixed-results", "fixed-policy", "visual-results",
                "confirmation-model", "evidence-model", "jobs", "window-receipt", "development-window-receipt", "meta",
                "supplemental-development", "supplemental-jobs", "supplemental-window-receipt", "acoustic-development",
                "acoustic-jobs", "acoustic-receipt", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("source-screen", "additional-development", "reserve"):
        parser.add_argument("--" + key, type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        full_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
