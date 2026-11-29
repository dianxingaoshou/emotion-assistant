"""Evaluate frozen segment supervision and its controls on seven registered video cohorts."""

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chsims_teacher_source_signal as source_model
from scripts import evaluate_chsims_teacher_source_signal as source_eval


F = source_eval.F
DYNAMIC = source_eval.DYNAMIC
TRANSITION = source_eval.PRIOR
PRIOR = source_model.ARM
PUBLISHED = source_eval.PUBLISHED
RESERVE = source_eval.RESERVE
REFERENCE_ARMS = (PUBLISHED, F.BASE, F.CHARACTER, TRANSITION, PRIOR, source_model.WITHOUT_TEXT)
PRIOR_MODEL_HASH = "07126cec66bb119794742c140a327f4bf8e44b2b715ba6c279235ef9bea5d06b"
PRIOR_RESULT_HASH = "33cfeaaf718ff4b313a70a591b8541936458559ac21842a52ed5989a5f8d8b52"
PRIOR_TAPE_HASH = "f0d31cfe24b8c834f0cb5ab2e44fbce374bbd9e68e1fab9a6a0a21e788e0a63c"


def verified_json(path, digest):
    if F.sha_file(path) != digest:
        raise ValueError(f"{path.name} changed after registration")
    return F.read_json(path)


def score_cohort(rows, indices, cohort, archived, desktop, outputs, modes, prior_tape):
    selected = [rows[i] for i in indices]
    truth = F.numbers(rows, "full")[indices]
    ids = [r["id"] for r in selected]
    if (len(indices) != cohort["n"] or F.id_digest(selected) != cohort["test_ids_sha256"]
            or ids != prior_tape["id"] or truth.tolist() != prior_tape["truth"]):
        raise ValueError("The cohort membership, order or labels differ from the frozen predictions")
    result = {"id": ids, "truth": truth.tolist(), "cases": {}}
    for condition, entry in cohort["cases"].items():
        fallback = archived[condition]["teacher"]
        labels = {PUBLISHED: fallback, F.BASE: desktop[condition][F.BASE], F.CHARACTER: desktop[condition][F.CHARACTER]}
        labels.update(outputs if condition == "complete" else dict.fromkeys(outputs, fallback))
        encoded = {arm: DYNAMIC.fixed.encoded(label)[indices] for arm, label in labels.items()}
        if condition == "no_evidence" and any((values != len(F.LABELS)).any() for values in encoded.values()):
            raise ValueError("A candidate supplied a label where all inputs were absent")
        for arm, values in encoded.items():
            metric = F.measures(F.confusion(truth, values))
            if arm in modes:
                entry["metrics"][arm] = metric
                same = bool(np.array_equal(encoded[PUBLISHED], values))
                if condition != "complete" and not same:
                    raise ValueError(f"{arm} reused full evidence under the {condition} mask")
                entry["same_predictions_as_published"][arm] = same
            else:
                if values.tolist() != prior_tape["cases"][condition][arm]:
                    raise ValueError(f"{arm} changed its registered individual labels under {condition}")
                F.verify_measures(metric, entry["metrics"][arm], f"{condition}/{arm}")
        for arm in modes:
            paired = entry.setdefault("segment_supervision_paired", {}).setdefault(arm, {})
            controls = REFERENCE_ARMS + tuple(other for other in modes if other != arm)
            for ref in controls:
                pair = F.paired(truth, encoded[ref], encoded[arm], entry["metrics"][ref], entry["metrics"][arm])
                if condition == "complete":
                    boot = F.compare(rows, "full", labels[ref], labels[arm], indices)
                    if any(pair[key] != boot[key] for key in ("corrected", "regressed")):
                        raise ValueError("Source bootstrap and direct comparison disagree on corrected clips")
                    key = "candidate_minus_reference_95_source_bootstrap"
                    pair[key] = boot[key]
                paired[ref] = pair
        result["cases"][condition] = {arm: values.tolist() for arm, values in encoded.items()}
    if "available_arms" in cohort:
        cohort["available_arms"].extend(modes)
    return result


def pooled_metrics(cohorts, groups, arms):
    sizes = [cohorts[group]["n"] for group in groups]
    pooled = {}
    for arm in arms:
        members = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in groups]
        measured = F.measures(np.sum([item["confusion"] for item in members], axis=0))
        measured["sample_weighted_macro_f1"] = float(np.average(
            [item["macro_f1"] for item in members], weights=sizes))
        pooled[arm] = measured
    return pooled


def release_gates(cohorts, pooled, all_unique, candidate, tracked):
    gate = source_eval.previous.polarity.release_gate(cohorts, pooled, candidate)
    older, new = (pooled["metrics"][arm] for arm in (PRIOR, candidate))
    old_extended, new_extended = (all_unique["metrics"][arm] for arm in (PRIOR, candidate))
    gate["checks"].update({
        "pooled_correct_exceeds_previous": new["correct"] > older["correct"],
        "pooled_macro_f1_exceeds_previous": new["macro_f1"] > older["macro_f1"] + 1e-12,
    })
    gate["all_unique_comparison"] = {
        "all_unique_correct_exceeds_previous": new_extended["correct"] > old_extended["correct"],
        "all_unique_macro_f1_exceeds_previous": new_extended["macro_f1"] > old_extended["macro_f1"] + 1e-12,
    }
    gate["tracked_cases"] = {clip: row["candidate_labels"][candidate] == row["truth"]
                             for group in tracked.values() for clip, row in group.items()}
    for clip in ("C_2582/C_2582_U_2",):
        gate["checks"][f"protected_case_{clip}"] = gate["tracked_cases"][clip]
    gate["passed"] = all(gate["checks"].values()) and all(all(checks.values()) for checks in gate["per_cohort"].values())
    return gate


def trace_tracked(candidate, settings, streams, prior, indices):
    """Record probabilities from the frozen heads for interpretation after scoring."""
    info = candidate.observations(streams)
    traces = {i: {} for i in indices}
    for arm in candidate.MODES:
        policy = settings[arm]["policy"]
        values = candidate.normalize(candidate.design(info, policy["mode"], policy["local"], policy["pair"]),
                                     policy["scaling"])
        raw = source_model.head_scores(values, policy["head"])
        local = (candidate.local_posterior(info["windows"], policy["local"]) if policy["local"] is not None else None)
        for i in indices:
            before = int(prior[i].argmax()) if np.isfinite(prior[i]).all() else -1
            rules = [rule for rule in policy["rules"] if rule["from"] == before]
            traces[i][arm] = {
                "eligible": bool(info["eligible"][i]),
                "timed": bool(info["timed"][i]),
                "audio_observed_per_window": info["audio"][i].tolist(),
                "visual_observed_per_window": info["visual"][i].tolist(),
                "raw_head": dict(zip(F.LABELS, raw[i].tolist(), strict=True)),
                "local": None if local is None else [
                    dict(zip(F.LABELS, scores.tolist(), strict=True)) if present else None
                    for scores, present in zip(local[i], info["audio"][i] | info["visual"][i], strict=True)],
                "candidate_rules_from_previous_class": rules,
            }
    return traces


def run(args):
    from scripts import chsims_teacher_segment_supervision as candidate

    prior_doc = verified_json(ROOT / "docs/results/chsims-teacher-cmma-source-signal.json", PRIOR_RESULT_HASH)
    trial_dir = args.runtime / "cmma-source-signal"
    prior_model = verified_json(trial_dir / "source-signal-policy.json", PRIOR_MODEL_HASH)
    prior_tape = verified_json(trial_dir / "predictions.json", PRIOR_TAPE_HASH)
    if (prior_doc["model_sha256"] != PRIOR_MODEL_HASH or prior_doc["predictions_sha256"] != PRIOR_TAPE_HASH
            or prior_tape["policy_sha256"] != PRIOR_MODEL_HASH or prior_tape["encoding"] != list(F.CLASSES)
            or prior_model["implementation"] != F.sha_file(Path(source_model.__file__))):
        raise ValueError("The source-signal predecessor is inconsistent with its replay ancestry")
    frozen = verified_json(args.policy, args.policy_sha256)
    modes = tuple(candidate.MODES)
    if (not modes or set(frozen["arms"]) != set(modes)
            or frozen["implementation"] != F.sha_file(Path(candidate.__file__))):
        raise ValueError("The candidate differs from its pre-evaluation freeze")
    released = F.read_json(args.release_replay)
    if released["cases"] != list(F.CASES) or set(released["groups"]) != {*F.DISJOINT_GROUPS, RESERVE}:
        raise ValueError("The published replay omitted a cohort or input condition")
    paths = source_eval.registered_paths(args.runtime, args.meta)
    if (F.sha_file(paths.policy) != prior_doc["prior_model_sha256"]
            or F.sha_file(ROOT / "docs/results/chsims-teacher-cmma-transition-review.json") != prior_doc["prior_results_sha256"]):
        raise ValueError("The source-signal predecessor references a different transition model")
    config, polarity, _, replay, repair, temporal = source_eval.previous.load_inputs(paths)
    cohorts = prior_doc["cohorts"]
    tape = {"encoding": list(F.CLASSES), "policy_sha256": args.policy_sha256,
            "previous_policy_sha256": PRIOR_MODEL_HASH, "cohorts": {}}
    changed, tracked = {}, {}
    if args.verify_release_entry or args.evidence_dir is not None:
        from scripts import predict_chsims_teacher as release

        bundled = release.bundled_policies() if args.verify_release_entry else None
        if args.evidence_dir is not None:
            args.evidence_dir.mkdir(parents=True, exist_ok=True)
    for name, _, rows, streams, _, archive, desktop, slices in replay[-1]:
        ids = [row["id"] for row in rows]
        repeated = released["groups"][name]
        if repeated["ids_sha256"] != F.id_digest(rows) or any(
                repeated["cases"][case] != archive[case]["teacher"] for case in F.CASES):
            raise ValueError(f"The remeasured published predictions differ under the registered masks for {name}")
        archived = {case: {"teacher": repeated["cases"][case]} for case in F.CASES}
        _, transitions = source_eval.previous.infer(streams, config, polarity, repair, temporal)
        previous = transitions[TRANSITION]
        location = (paths.cache if name == "official" else paths.reserve if name == RESERVE
                    else args.runtime / F.EXTERNAL[name][0])
        original_features = source_model.load_features(ids, [location])
        before = {arm: source_model.infer(prior_model["arms"][arm]["policy"], streams, previous, original_features)
                  for arm in (PRIOR, source_model.WITHOUT_TEXT)}
        outputs = {arm: candidate.infer(frozen["arms"][arm]["policy"], streams, before[PRIOR]) for arm in modes}
        if args.verify_release_entry:
            measured = release.complete(streams, original_features, bundled)
            if not np.array_equal(measured, outputs[candidate.ARM], equal_nan=True):
                raise ValueError(f"The bundled release entry changed frozen model probabilities for {name}")
        if args.evidence_dir is not None:
            release.export_complete_evidence(args.evidence_dir / f"{name}.json", streams, original_features)
        eligible = streams["eligible"]
        labels = {TRANSITION: F.labels(previous), **{arm: F.labels(values) for arm, values in before.items()},
                  **{arm: source_eval.complete_predictions(before[PRIOR], out, eligible) for arm, out in outputs.items()}}
        for cohort, indices in slices.items():
            tape["cohorts"][cohort] = score_cohort(rows, indices, cohorts[cohort], archived, desktop,
                                                  labels, modes, prior_tape["cohorts"][cohort])
        tracked_ids = source_eval.previous.TRACKED.get(name, ())
        traced_indices = [i for i, row in enumerate(rows) if row["id"] in tracked_ids]
        traces = trace_tracked(candidate, frozen["arms"], streams, before[PRIOR], traced_indices) if traced_indices else {}
        changes = []
        for i, row in enumerate(rows):
            prior = labels[PRIOR][i]
            updates = {arm: labels[arm][i] for arm in modes if labels[arm][i] != prior}
            if updates or row["id"] in tracked_ids:
                entry = {"id": row["id"], "truth": row["truth"]["full"], "prior": prior,
                         "candidate_labels": {arm: labels[arm][i] for arm in modes}}
                if updates:
                    changes.append({**entry, "updated": updates})
                if row["id"] in tracked_ids:
                    tracked.setdefault(name, {})[row["id"]] = {**entry, "evidence": traces[i]}
        changed[name] = changes
        print(f"{name} verified on {len(rows)} clips with {len(F.CASES)} input conditions", flush=True)
    if set(tape["cohorts"]) != {*F.TEST_GROUPS, RESERVE}:
        raise ValueError("The replay did not provide every registered cohort")
    pooled = prior_doc["nonoverlap"]
    pooled["metrics"].update(pooled_metrics(cohorts, F.DISJOINT_GROUPS, modes))
    unique_groups = (*F.DISJOINT_GROUPS, RESERVE)
    unique_ids = [clip for name in unique_groups for clip in tape["cohorts"][name]["id"]]
    if len(set(unique_ids)) != len(unique_ids) or len(unique_ids) != 1780:
        raise ValueError("The seven cohort results must represent 1,780 distinct clips")
    all_unique = {"groups": unique_groups, "n": len(unique_ids), "includes_new_source_reserve": True,
                  "metrics": pooled_metrics(cohorts, unique_groups, (*REFERENCE_ARMS, *modes))}
    gates = {arm: release_gates(cohorts, pooled, all_unique, arm, tracked) for arm in modes}
    F.save_json(args.predictions, tape)
    F.save_json(args.output, {
        "arms": [*prior_doc["arms"], *modes], "new_arms": modes, "cases": prior_doc["cases"], "cohorts": cohorts,
        "released_commit": prior_doc["released_commit"], "model_sha256": args.policy_sha256,
        "prior_model_sha256": PRIOR_MODEL_HASH, "prior_results_sha256": PRIOR_RESULT_HASH,
        "prior_predictions_sha256": PRIOR_TAPE_HASH, "release_replay_sha256": F.sha_file(args.release_replay),
        "predictions_sha256": F.sha_file(args.predictions), "changed_rows": changed, "tracked_predictions": tracked,
        "release_gate": gates, "nonoverlap": pooled, "all_unique_cohorts": all_unique,
        "provenance": prior_doc["provenance"],
    })
    print({arm: gate["passed"] for arm, gate in gates.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("runtime", "meta", "policy", "release-replay", "output", "predictions"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--verify-release-entry", action="store_true", help="Check bundled weights reproduce frozen predictions")
    parser.add_argument("--evidence-dir", type=Path, help="Optionally export prepared complete evidence to local files")
    with threadpool_limits(limits=4, user_api="blas"):
        run(parser.parse_args())
