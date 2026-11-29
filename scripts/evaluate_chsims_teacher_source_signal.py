"""Replay a development-frozen source signal head on the seven registered cohorts."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_chsims_teacher_cmma_transition_review as previous

F, DYNAMIC = previous.F, previous.DYNAMIC
PRIOR = previous.candidate.ARM
RESERVE = previous.polarity.RESERVE
PUBLISHED = DYNAMIC.PUBLISHED
REFERENCES = (PRIOR, PUBLISHED, F.BASE, F.CHARACTER)
PRIOR_SHA256 = "a1ccc05ce3c78b20878ef0523ff5dc08cf7376e03a12c43fc0f9aaebdbd8417b"
REPORT_SHA256 = "5db8959edb1bd1733b2d2a5685cbe48b011f5ea262d19f3b230e5ff280e99fa5"


def registered_paths(runtime, meta):
    reports = ROOT / "docs/results"
    paths = {
        "cache": runtime / "full", "reserve": runtime / "cmma-temporal-fresh-test",
        "model": runtime / "cmma-window-vision/visual-confirmation.json",
        "policy": runtime / "cmma-transition-review/transition-policy.json",
        "previous_polarity_policy": runtime / "cmma-temporal-polarity/temporal-polarity-policy.json",
        "previous_temporal_policy": runtime / "cmma-temporal-head/temporal-head-policy.json",
        "segment_policy": runtime / "cmma-segment-acoustic/segment-acoustic-policy.json",
        "corroborated_policy": runtime / "cmma-corroborated-guard/corroborated-policy.json",
        "dynamic_policy": runtime / "cmma-dynamic-guard/dynamic-policy.json",
        "fixed_policy": runtime / "cmma-desktop-neutral/neutral-policy.json",
        "confirmation_model": runtime / "cmma-review-development-expanded/calibration/cmma-confirmation.json",
        "evidence_model": runtime / "complete-evidence-review/complete-evidence.npz",
        "development": runtime / "cmma-desktop-visual-development/development.json",
        "transition_development": runtime / "cmma-temporal-polarity-development/transition-supplement.json",
        "jobs": runtime / "cmma-window-vision/heldout-visual-jobs.json",
        "window_receipt": runtime / "cmma-window-vision/heldout-visual-evidence.json",
        "development_window_receipt": runtime / "cmma-window-vision/development-visual-evidence.json",
        "supplemental_development": runtime / "cmma-dynamic-neutral-development/development-visual-evidence.json",
        "supplemental_jobs": runtime / "cmma-dynamic-guard/heldout-visual-jobs.json",
        "supplemental_window_receipt": runtime / "cmma-dynamic-guard/heldout-visual-evidence.json",
        "acoustic_development": runtime / "cmma-segment-acoustic-development/development-acoustic-evidence.json",
        "acoustic_jobs": runtime / "cmma-segment-acoustic/heldout-acoustic-jobs.json",
        "acoustic_receipt": runtime / "cmma-segment-acoustic/heldout-acoustic-evidence.json",
        "additional_development": runtime / "cmma-temporal-development/temporal-development.json",
        "meta": meta,
    }
    for key, name in {
        "previous_polarity_results": "temporal-polarity", "previous_temporal_results": "temporal-head",
        "segment_results": "segment-acoustic", "corroborated_results": "corroborated-guard",
        "dynamic_results": "dynamic-guard", "fixed_results": "desktop-neutral", "visual_results": "window-vision",
    }.items():
        paths[key] = reports / f"chsims-teacher-cmma-{name}.json"
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(missing)
    return SimpleNamespace(**paths, source_screen=None)


def complete_predictions(prior, output, eligible):
    if output.shape != prior.shape or not np.array_equal(output[~eligible], prior[~eligible], equal_nan=True):
        raise ValueError("The source-signal head changed the shape or an ineligible clip")
    observed = output[eligible]
    if not (np.isfinite(observed).all() and (observed >= 0).all() and np.allclose(observed.sum(1), 1.)):
        raise ValueError("Invalid probability from the source-signal head")
    return F.labels(output)


def evaluate_group(rows, indices, record, archive, controls, previous_outputs, new_outputs, output_tape):
    selected = [rows[i] for i in indices]
    if len(indices) != record["n"] or F.id_digest(selected) != record["test_ids_sha256"]:
        raise ValueError("The test group changed membership or order")
    truth = F.numbers(rows, "full")[indices]
    for case, entry in record["cases"].items():
        released = archive[case]["teacher"]
        labels = {PUBLISHED: released, F.BASE: controls[case][F.BASE], F.CHARACTER: controls[case][F.CHARACTER]}
        labels[PRIOR] = previous_outputs if case == "complete" else released
        labels.update(new_outputs if case == "complete" else dict.fromkeys(new_outputs, released))
        encoded = {arm: DYNAMIC.fixed.encoded(predictions)[indices] for arm, predictions in labels.items()}
        if case == "no_evidence" and any(np.any(array != 3) for array in encoded.values()):
            raise ValueError("A model assigned a polarity to a clip with no evidence")
        for arm, values in encoded.items():
            measured = F.measures(F.confusion(truth, values))
            if arm in REFERENCES:
                F.verify_measures(measured, entry["metrics"][arm], f"{case}/{arm}")
            else:
                entry["metrics"][arm] = measured
                entry["same_predictions_as_published"][arm] = bool(np.array_equal(values, encoded[PUBLISHED]))
        for arm in new_outputs:
            contrasts = {ref for ref in REFERENCES if ref != arm}
            if arm == next(iter(new_outputs)):
                contrasts.update(set(new_outputs) - {arm})
            for ref in sorted(contrasts):
                pair = F.paired(truth, encoded[ref], encoded[arm], entry["metrics"][ref], entry["metrics"][arm])
                if case == "complete":
                    boot = F.compare(rows, "full", labels[ref], labels[arm], indices)
                    assert (pair["corrected"], pair["regressed"]) == (boot["corrected"], boot["regressed"])
                    key = "candidate_minus_reference_95_source_bootstrap"
                    pair[key] = boot[key]
                entry.setdefault("source_signal_paired", {}).setdefault(arm, {})[ref] = pair
        output_tape[case] = {arm: values.tolist() for arm, values in encoded.items()}
    if "available_arms" in record:
        record["available_arms"].extend(new_outputs)


def run(args):
    from scripts import chsims_teacher_source_signal as model
    from scripts import chsims_teacher_source_lexical as lexical
    paths = registered_paths(args.runtime, args.meta)
    old_path = ROOT / "docs/results/chsims-teacher-cmma-transition-review.json"
    if F.sha_file(paths.policy) != PRIOR_SHA256 or F.sha_file(old_path) != REPORT_SHA256:
        raise ValueError("The preceding registered model or results changed")
    frozen = F.read_json(args.policy)
    if F.sha_file(args.policy) != args.policy_sha256 or set(frozen["arms"]) != set(model.MODES):
        raise ValueError("The candidate differs from its pre-evaluation freeze")
    if frozen["implementation"] != F.sha_file(Path(model.__file__)):
        raise ValueError("The frozen candidate used a different implementation")
    if F.sha_file(args.lexical_policy) != args.lexical_sha256:
        raise ValueError("The lexical control differs from its development freeze")
    lexical_policy = F.read_json(args.lexical_policy)
    lexical_arm = "cmma_source_lexical"
    modes = (*model.MODES, lexical_arm)
    reference = F.read_json(args.release_replay)
    if reference["cases"] != list(F.CASES):
        raise ValueError("The independently repeated published inference omitted a condition")
    config, polarity_config, preceding, replay, repair, temporal = previous.load_inputs(paths)
    prior_result = F.read_json(old_path)
    if prior_result["model_config"] != config or prior_result["prior_results_sha256"] != F.sha_file(paths.previous_polarity_results):
        raise ValueError("The previous results differ from the replayed ancestry")
    cohorts = prior_result["cohorts"]
    tape = {"encoding": list(F.CLASSES), "policy_sha256": args.policy_sha256,
            "lexical_policy_sha256": args.lexical_sha256, "cohorts": {}}
    changed, tracked = {}, {}
    for name, report, rows, streams, old, archive, controls, slices in replay[-1]:
        _, transitions = previous.infer(streams, config, polarity_config, repair, temporal)
        prior = transitions[PRIOR]
        prior_labels = F.labels(prior)
        location = (paths.cache if name == "official" else paths.reserve if name == RESERVE
                    else args.runtime / F.EXTERNAL[name][0])
        ids = [r["id"] for r in rows]
        repeated = reference["groups"][name]
        if repeated["ids_sha256"] != F.id_digest(rows) or any(repeated["cases"][case] != archive[case]["teacher"] for case in F.CASES):
            raise ValueError("Independent, condition-specific teacher inference differs from archived predictions")
        archive = {case: {**data, "teacher": repeated["cases"][case]} for case, data in archive.items()}
        features = model.load_features(ids, [location])
        outputs = {arm: model.infer(frozen["arms"][arm]["policy"], streams, prior, features) for arm in model.MODES}
        transcripts = []
        for clip in ids:
            with np.load(location / "media" / f"{clip}.npz", allow_pickle=False) as raw:
                transcripts.append(json.loads(str(raw["info"].item()))["text"])
        outputs[lexical_arm] = lexical.predict(lexical_policy, transcripts, prior, streams["eligible"])
        labels = {arm: complete_predictions(prior, out, streams["eligible"]) for arm, out in outputs.items()}
        for key, ix in slices.items():
            item = {"id": [ids[i] for i in ix], "truth": F.numbers(rows, "full")[ix].tolist(), "cases": {}}
            tape["cohorts"][key] = item
            evaluate_group(rows, ix, cohorts[key], archive, controls, prior_labels, labels, item["cases"])
        changes = []
        for i, row in enumerate(rows):
            updated = {arm: lab[i] for arm, lab in labels.items() if lab[i] != prior_labels[i]}
            data = {"id": row["id"], "truth": row["truth"]["full"], "prior": prior_labels[i],
                    "candidate_labels": {arm: lab[i] for arm, lab in labels.items()}}
            if updated:
                changes.append({**data, "updated": updated})
            if row["id"] in previous.TRACKED.get(name, ()):
                tracked.setdefault(name, {})[row["id"]] = data
        changed[name] = changes
        print(f"Verified {name} ({len(rows)} clips, {len(F.CASES)} conditions)", flush=True)
    if set(tape["cohorts"]) != {*F.TEST_GROUPS, RESERVE}:
        raise ValueError("Did not restore all registered test groups")
    pooled = prior_result["nonoverlap"]
    for arm in modes:
        members = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in F.DISJOINT_GROUPS]
        total = F.measures(np.sum([record["confusion"] for record in members], axis=0))
        total["sample_weighted_macro_f1"] = float(np.average([record["macro_f1"] for record in members],
            weights=[cohorts[group]["n"] for group in F.DISJOINT_GROUPS]))
        pooled["metrics"][arm] = total
    gates = {arm: previous.polarity.release_gate(cohorts, pooled, arm) for arm in modes}
    for arm, gate in gates.items():
        new, old = pooled["metrics"][arm], pooled["metrics"][PRIOR]
        gate["checks"]["pooled_correct_exceeds_previous"] = new["correct"] > old["correct"]
        gate["checks"]["pooled_macro_f1_exceeds_previous"] = new["macro_f1"] > old["macro_f1"] + 1e-12
        gate["passed"] = all(gate["checks"].values()) and all(all(v.values()) for v in gate["per_cohort"].values())
        gate["tracked_cases"] = {clip: e["candidate_labels"][arm] == e["truth"] for group in tracked.values() for clip, e in group.items()}
    F.save_json(args.predictions, tape)
    F.save_json(args.output, {"arms": [*prior_result["arms"], *modes], "new_arms": modes,
        "released_commit": prior_result["released_commit"], "cases": prior_result["cases"], "cohorts": cohorts,
        "model_sha256": args.policy_sha256, "prior_model_sha256": PRIOR_SHA256, "prior_results_sha256": REPORT_SHA256,
        "lexical_sha256": args.lexical_sha256, "release_replay_sha256": F.sha_file(args.release_replay),
        "predictions_sha256": F.sha_file(args.predictions), "changed_rows": changed, "tracked_predictions": tracked,
        "release_gate": gates, "nonoverlap": pooled, "provenance": preceding["provenance"]})
    print({arm: gate["passed"] for arm, gate in gates.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("runtime", "meta", "policy", "output", "predictions", "lexical-policy", "release-replay"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--lexical-sha256", required=True)
    with threadpool_limits(limits=4, user_api="blas"):
        run(parser.parse_args())
