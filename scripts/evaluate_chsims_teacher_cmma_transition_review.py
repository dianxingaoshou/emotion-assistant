"""Replay the frozen transition-review arms over all previously registered inputs."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chsims_teacher_cmma_transition_review as candidate
from scripts import evaluate_chsims_teacher_cmma_temporal_polarity as polarity


F, DYNAMIC, ANCHOR = polarity.F, polarity.DYNAMIC, polarity.ANCHOR
PRIOR, PRIOR_PROTECT, PRIOR_NO_LATE = polarity.candidate.MODES
TEXT_ONLY = "cmma_transition_text_protect_only"
WITHOUT_MATCH = "cmma_transition_without_match"
REFERENCES = {**polarity.REFERENCES, "paired_vs_predecessor_polarity": PRIOR,
              "paired_vs_predecessor_polarity_protect_only": PRIOR_PROTECT,
              "paired_vs_predecessor_polarity_without_late": PRIOR_NO_LATE}
OPTIONAL_REFERENCES = {"paired_vs_text_protection_only": TEXT_ONLY,
                       "paired_vs_matched_without_cross_modal_match": WITHOUT_MATCH}
TRACKED = polarity.TRACKED


def load_inputs(args):
    prev_args = SimpleNamespace(**{**vars(args), "policy": args.previous_polarity_policy})
    last_policy, temporal_report, temporal_policy, policies, old_reserve, old_audio, old_dynamic = polarity.load_ancestry(prev_args)
    config = F.read_json(args.policy)
    last_report = F.read_json(args.previous_polarity_results)
    hashes = {"implementation": F.sha_file(Path(candidate.__file__)),
              "previous_polarity_model_sha256": F.sha_file(args.previous_polarity_policy),
              "previous_temporal_model_sha256": F.sha_file(args.previous_temporal_policy),
              "development_sha256": F.sha_file(args.development),
              "additional_development_sha256": F.sha_file(args.additional_development),
              "acoustic_development_sha256": F.sha_file(args.acoustic_development),
              "visual_development_sha256": F.sha_file(args.supplemental_development),
              "repair_model_sha256": F.sha_file(args.corroborated_policy),
              "transition_development_sha256": F.sha_file(args.transition_development) if args.transition_development else None}
    if (any(config.get(key) != digest for key, digest in hashes.items())
            or set(config["arms"]) != set(candidate.MODES)
            or config["additional_development"] != last_policy["additional_development"]):
        raise ValueError("Transition review does not match its frozen model and development evidence")
    if (last_report["model_sha256"] != hashes["previous_polarity_model_sha256"]
            or last_report["model_config"] != last_policy
            or last_report["prior_results_sha256"] != F.sha_file(args.previous_temporal_results)
            or last_report["released_commit"] != temporal_report["released_commit"]
            or last_report["provenance"] != temporal_report["provenance"]
            or last_report["acoustic_observation"] != temporal_report["acoustic_observation"]
            or last_report["supplemental_observation"] != temporal_report["supplemental_observation"]
            or tuple(last_report["arms"]) != (*temporal_report["arms"], *polarity.candidate.MODES)
            or set(last_report["cohorts"]) != {*F.TEST_GROUPS, polarity.RESERVE}
            or set(last_report["cases"]) != set(F.CASES)):
        raise ValueError("The seven-group polarity baseline differs from the registered results")
    replay = polarity.replay_inputs(args, last_report, temporal_policy, policies, old_reserve, old_audio, old_dynamic)
    repair, temporal_head = policies[2]["arms"][ANCHOR]["policy"], temporal_policy["arms"][polarity.ORDERED]["policy"]
    return config, last_policy, last_report, replay, repair, temporal_head


def infer(streams, config, last_policy, repair, temporal_head):
    last_full = last_policy["arms"][PRIOR]["policy"]
    baseline = polarity.current_outputs(streams, last_policy, temporal_head, repair)
    candidate_output = {arm: candidate.infer(streams, config["arms"][arm]["policy"], repair, temporal_head, last_full)
                        for arm in candidate.MODES}
    eligible = streams["eligible"]
    for arm, values in candidate_output.items():
        prior = baseline[PRIOR]
        if values.shape != prior.shape or not np.array_equal(values[~eligible], prior[~eligible], equal_nan=True):
            raise ValueError(f"{arm} changed incomplete rows or the probability shape")
        enabled = values[eligible]
        if not (np.isfinite(enabled).all() and (enabled >= 0.).all() and np.allclose(enabled.sum(1), 1.)):
            raise ValueError(f"{arm} returned invalid probabilities")
    return baseline, candidate_output


def pairwise(rows, indices, cases, decoded, archive):
    truth = F.numbers(rows, "full")[indices]
    for scenario, entry in cases.items():
        metrics = entry["metrics"]
        unchanged = archive[scenario]["teacher"]
        for arm in candidate.MODES:
            labels = decoded[arm] if scenario == "complete" else unchanged
            new = DYNAMIC.fixed.encoded(labels)[indices]
            references = {**REFERENCES, **{key: value for key, value in OPTIONAL_REFERENCES.items() if value != arm}}
            for field, control in references.items():
                previous = decoded[control] if scenario == "complete" else unchanged
                old = DYNAMIC.fixed.encoded(previous)[indices]
                pairs = F.paired(truth, old, new, metrics[control], metrics[arm])
                if scenario == "complete":
                    boot = F.compare(rows, "full", previous, labels, indices)
                    if any(pairs[key] != boot[key] for key in ("corrected", "regressed")):
                        raise ValueError(f"Source-paired confusion counts disagree for {arm}/{control}")
                    interval = "candidate_minus_reference_95_source_bootstrap"
                    pairs[interval] = boot[interval]
                    if control == PRIOR:
                        trans = Counter((a, b, y) for a, b, y in zip(old, new, truth, strict=True) if a != b)
                        pairs["transitions"] = [
                            {"from": F.CLASSES[a], "to": F.CLASSES[b], "truth": F.LABELS[y], "count": n}
                            for (a, b, y), n in sorted(trans.items())
                        ]
                entry.setdefault(field, {})[arm] = pairs


def registered_scores(rows, indices, cohort, archive, decoded, controls):
    if len(indices) != cohort["n"] or F.id_digest([rows[i] for i in indices]) != cohort["test_ids_sha256"]:
        raise ValueError("Current results changed frozen test membership or ordering")
    for scenario, entries in controls.items():
        entries.update({arm: decoded[arm] if scenario == "complete" else archive[scenario]["teacher"]
                        for arm in (*polarity.temporal.candidate.MODES, *polarity.candidate.MODES)})
    DYNAMIC.score_group(rows, indices, cohort["cases"], archive, decoded, controls, candidate.MODES)
    pairwise(rows, indices, cohort["cases"], decoded, archive)
    if "available_arms" in cohort:
        cohort["available_arms"].extend(candidate.MODES)


def diagnostic_rows(name, rows, decoded, candidate_values):
    audit, changes = {}, []
    watched = set(TRACKED.get(name, ()))
    for i, row in enumerate(rows):
        identifier, truth = row["id"], row["truth"]["full"]
        prior_label = decoded[PRIOR][i]
        labels = {arm: decoded[arm][i] for arm in candidate.MODES}
        updated = {arm: value for arm, value in labels.items() if value != prior_label}
        stage = {"truth": truth, "minimum_repair": decoded[ANCHOR][i],
                 "previous_temporal": decoded[polarity.ORDERED][i], "preceding_polarity": prior_label}
        if updated:
            changes.append({"id": identifier, **stage, "prior": prior_label, "updated": updated})
        if identifier in watched:
            values = {arm: dict(zip(F.LABELS, posterior[i].tolist(), strict=True)) for arm, posterior in candidate_values.items()}
            audit[identifier] = {**stage, "candidate_labels": labels, "candidate_scores": values}
    if set(audit) != watched:
        raise ValueError("A predeclared posthoc audit clip is missing")
    return changes, audit


def trace_cases(streams, rows, last, config, repair, expected, watched):
    """Explain frozen decisions after scoring, including the uncensored window observations."""
    indices = [i for i, row in enumerate(rows) if row["id"] in watched]
    if not indices:
        return {}
    model = candidate
    anchor = model.temporal.repair.infer(streams, repair)
    data = model.polarity.prepared(streams, anchor)
    labels = F.LABELS
    prepared = {target: model.evidence(data, target) for target in (model.N, model.P)}
    result = {}
    for i in indices:
        clip = rows[i]["id"]
        result[clip] = {"truth": rows[i]["truth"]["full"],
                        "minimum_repair": dict(zip(labels, anchor[i].tolist(), strict=True)),
                        "preceding_polarity": dict(zip(labels, last[i].tolist(), strict=True)),
                        "whole_text": dict(zip(labels, streams["modal"][i, 0].tolist(), strict=True)),
                        "physical_audio": streams["acoustic_window_records"][i]["windows"] if streams["acoustic_window_records"][i] else [],
                        "physical_visual": streams["window_records"][i]["windows"] if streams["window_records"][i] else [],
                        "observations": {labels[target]: {key: np.asarray(view[key][i]).tolist() for key in
                            ("local_audio", "local_visual", "text_window", "text_local", "visual_audio", "early",
                             "late", "either", "backed", "first_neutral", "neutral_context", "anchor_margin")}
                            for target, view in prepared.items()}, "arms": {}}
    for arm, branch in config["arms"].items():
        policy, current = branch["policy"], last
        history = {i: [] for i in indices}
        for rule in policy["veto"]:
            source = rule["source"]
            view = prepared[source]
            before = F.labels(current)
            risk = (1. - model.probe.probe_probability(view["guard"], rule["risk_classifier"])
                    if "risk_classifier" in rule else None)
            current, accepted = model.veto(current, anchor, view, rule, risk)
            for i in indices:
                checks = {"previous_neutral": before[i] == "neutral", "anchor_class": np.argmax(anchor[i]) == source,
                          "strength": view[rule["feature"]][i] >= rule["minimum"],
                          "anchor_margin": view["anchor_margin"][i] >= rule["anchor_floor"],
                          "learned_risk": risk is None or risk[i] >= rule["risk_floor"]}
                _record_trace(history[i], "protect", labels[source], checks, accepted[i],
                              {"feature": rule["feature"], "strength": float(view[rule["feature"]][i]),
                               "required_strength": rule["minimum"], "anchor_margin": float(view["anchor_margin"][i]),
                               "required_anchor_margin": rule["anchor_floor"], "learned_risk": float(risk[i]) if risk is not None else None,
                               "risk_floor": rule.get("risk_floor")})
        for rule in policy["recovery"]:
            target = rule["target"]
            view = prepared[target]
            posterior = model.probe.probe_probability(view["design"], rule["classifier"])
            before = F.labels(current)
            current, accepted = model.recover(data, current, view, rule, posterior)
            for i in indices:
                window = float(view[rule["evidence"]][i])
                cap = min(1., rule["gap"] + rule["widen"] * window)
                gap = float(anchor[i, model.U] - anchor[i, target])
                checks = {"physical": data["eligible"][i], "observed_pair": data["observed_pair"][i],
                          "anchor_neutral": np.argmax(anchor[i]) == model.U, "previous_neutral": before[i] == "neutral",
                          "gap": gap <= cap, "strength": window >= rule["strength"],
                          "first_half_neutral": view["first_neutral"][i] >= rule["first_floor"],
                          "counter_neutral": view["neutral_context"][i] <= rule["counter"],
                          "posterior": posterior[i] >= rule["probability"]}
                _record_trace(history[i], "recover", labels[target], checks, accepted[i],
                              {"feature": rule["evidence"], "strength": window, "required_strength": rule["strength"],
                               "gap": gap, "gap_cap": cap, "first_half_neutral": float(view["first_neutral"][i]),
                               "first_half_neutral_floor": rule["first_floor"], "counter_neutral": float(view["neutral_context"][i]),
                               "counter_neutral_cap": rule["counter"], "posterior": float(posterior[i]),
                               "posterior_floor": rule["probability"]})
        if not np.array_equal(current, expected[arm], equal_nan=True):
            raise ValueError(f"Posthoc stages did not reconstruct {arm}")
        answers = F.labels(current)
        for i in indices:
            result[rows[i]["id"]]["arms"][arm] = {"prediction": answers[i], "stages": history[i]}
    return result


def _record_trace(history, operation, label, checks, accepted, fields):
    if bool(accepted) != all(checks.values()):
        raise ValueError("The posthoc acceptance breakdown differs from frozen inference")
    history.append({"operation": operation, "target": label, "accepted": bool(accepted),
                    "first_failed_check": next((key for key, valid in checks.items() if not valid), None),
                    "checks": {key: bool(valid) for key, valid in checks.items()}, **fields})


def full_evaluation(args):
    config, last_policy, result, replay, repair, temporal_head = load_inputs(args)
    development, visual_receipt, vision_identity, groups = replay
    cohorts, diagnostics, raw_state, detail = result["cohorts"], {}, {}, {}
    for name, report, rows, streams, prior, archive, controls, slices in groups:
        previous, current = infer(streams, config, last_policy, repair, temporal_head)
        decoded = {**prior, **{arm: F.labels(values) for arm, values in {**previous, **current}.items()}}
        for cohort, indices in slices.items():
            registered_scores(rows, indices, cohorts[cohort], archive, decoded, controls)
        diagnostics[name], audit = diagnostic_rows(name, rows, decoded, current)
        if audit:
            raw_state[name] = audit
        if args.diagnostic_output:
            watched = set(TRACKED.get(name, ())) | {row["id"] for row in diagnostics[name]}
            case_details = trace_cases(streams, rows, previous[PRIOR], config, repair, current, watched)
            if case_details:
                detail[name] = case_details
        if name == "official":
            target = DYNAMIC.intensity.read_strength(args.meta, "test", report)
            for key, value in F.summarize_strength(target, current, np.flatnonzero(streams["eligible"])).items():
                result["strength"][key].update(value)
        print("Replayed", name, len(rows), "videos across", len(F.CASES), "conditions", flush=True)

    pooled = result["nonoverlap"]
    sizes = [cohorts[group]["n"] for group in F.DISJOINT_GROUPS]
    for arm in candidate.MODES:
        measured = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in F.DISJOINT_GROUPS]
        compact = F.measures(np.asarray([item["confusion"] for item in measured]).sum(0))
        compact["sample_weighted_macro_f1"] = float(np.average([item["macro_f1"] for item in measured], weights=sizes))
        pooled["metrics"][arm] = compact
    acceptance = {arm: polarity.release_gate(cohorts, pooled, arm) for arm in candidate.MODES}
    for arm, decision in acceptance.items():
        decision["tracked_cases"] = {clip: row["candidate_labels"][arm] == row["truth"]
                                     for rows in raw_state.values() for clip, row in rows.items()}
    F.save_json(args.output, {"released_commit": result["released_commit"], "arms": [*result["arms"], *candidate.MODES],
                              "cases": result["cases"], "cohorts": cohorts, "nonoverlap": pooled, "release_gate": acceptance,
                              "model_config": config, "model_sha256": F.sha_file(args.policy),
                              "prior_results_sha256": F.sha_file(args.previous_polarity_results), "provenance": result["provenance"],
                              "cmma_development_manifests": development, "acoustic_observation": result["acoustic_observation"],
                              "supplemental_observation": visual_receipt, "visual_model_identity": vision_identity,
                              "strength": result["strength"], "changed_rows": diagnostics, "tracked_predictions": raw_state})
    if args.diagnostic_output:
        F.save_json(args.diagnostic_output, {"purpose": "frozen posthoc audit only",
                                             "model_sha256": F.sha_file(args.policy),
                                             "formal_results_sha256": F.sha_file(args.output), "rows": detail})
    print({arm: decision["passed"] for arm, decision in acceptance.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "model", "policy", "previous-polarity-results", "previous-polarity-policy",
                "previous-temporal-results", "previous-temporal-policy", "development", "segment-results", "segment-policy",
                "corroborated-results", "corroborated-policy", "dynamic-results", "dynamic-policy", "fixed-results",
                "fixed-policy", "visual-results", "confirmation-model", "evidence-model", "jobs", "window-receipt",
                "development-window-receipt", "meta", "supplemental-development", "supplemental-jobs", "supplemental-window-receipt",
                "acoustic-development", "acoustic-jobs", "acoustic-receipt", "additional-development", "reserve", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("source-screen", "transition-development", "diagnostic-output"):
        parser.add_argument("--" + key, type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        full_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
