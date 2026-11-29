"""Replay a frozen desktop-supported neutral review against six registered video cohorts."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chsims_teacher_cmma_desktop_neutral as review
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import evaluate_chsims_teacher_cmma_window_vision as previous
from scripts import prepare_chsims_teacher_desktop_visual_development as prepared


F = previous.FROZEN
PRIOR = previous.CANDIDATE
PUBLISHED = previous.REPLAY.PUBLISHED
ANCHOR = previous.PARENT
ARMS = (*previous.ARMS, *review.MODES)


def release_gate(cohorts, pooled, arm):
    group_metrics = {name: v["cases"]["complete"]["metrics"] for name, v in cohorts.items()}
    comparisons = {name: (PRIOR, PUBLISHED) for name in group_metrics}
    per_cohort = {}
    for name, scores in group_metrics.items():
        a = scores[arm]
        comparisons_ = (scores[key] for key in comparisons[name])
        p, published = comparisons_
        per_cohort[name] = {
            "accuracy_preserved": a["correct"] >= max(p["correct"], published["correct"]),
            "macro_f1_preserved": a["macro_f1"] >= max(p["macro_f1"], published["macro_f1"]) - 1e-12,
            **{f"{label}_recall_preserved": a["recall"][label]["hits"] >= max(
                p["recall"][label]["hits"], published["recall"][label]["hits"]) for label in F.LABELS},
        }
    official = group_metrics["official"][arm]
    cmma = group_metrics["cmma_326"][arm]
    aggregate, baseline = (pooled["metrics"][key] for key in (arm, PUBLISHED))
    checks = {
        "official_correct_at_least_812": official["correct"] >= 812,
        "official_negative_at_least_423": official["recall"]["negative"]["hits"] >= 423,
        "cmma326_correct_at_least_95": cmma["correct"] >= 95,
        "cmma326_macro_f1_restored": cmma["macro_f1"] >= group_metrics["cmma_326"][PUBLISHED]["macro_f1"] - 1e-12,
        "cmma326_neutral_at_least_17": cmma["recall"]["neutral"]["hits"] >= 17,
        "cmma326_positive_at_least_37": cmma["recall"]["positive"]["hits"] >= 37,
        "independent_correct_at_least_34": group_metrics["cmma_60"][arm]["correct"] >= 34,
        "nonoverlap_correct_improves_over_published": aggregate["correct"] > baseline["correct"],
        "nonoverlap_macro_f1_improves_over_published": aggregate["macro_f1"] > baseline["macro_f1"] + 1e-12,
        "missing_identical_to_published": all(
            c["same_predictions_as_published"][arm] for group in cohorts.values()
            for case, c in group["cases"].items() if case != "complete"),
    }
    return {"checks": checks, "per_cohort": per_cohort, "compared_to": comparisons,
            "passed": all(checks.values()) and all(all(c.values()) for c in per_cohort.values())}


def verify_identity(args, config, parent_result):
    if (config["prior_model_sha256"] != F.sha_file(args.model)
            or config["development_sha256"] != F.sha_file(args.development)
            or config["implementation"] != F.sha_file(Path(review.__file__))
            or config["preparation_sha256"] != F.sha_file(Path(prepared.__file__))
            or set(config["arms"]) != set(review.MODES)):
        raise ValueError("The neutral policy does not match its frozen development pipeline")
    if (parent_result["model_sha256"] != config["prior_model_sha256"]
            or parent_result["window_job_sha256"] != F.sha_file(args.jobs)
            or parent_result["window_receipt_sha256"] != F.sha_file(args.window_receipt)
            or parent_result["metadata_sha256"] != F.sha_file(args.meta)
            or parent_result["released_commit"] != intensity.RELEASE
            or set(parent_result["cohorts"]) != set(F.TEST_GROUPS)):
        raise ValueError("Re-evaluation requires the registered six cohorts and visual observations")


def encoded(labels):
    return np.asarray([F.CLASSES.index(label) for label in labels], dtype=int)


def score_group(rows, indices, cases, archive, predictions, controls):
    truth = F.numbers(rows, "full")[indices]
    for case, detail in cases.items():
        frozen = archive[case]["teacher"]
        metrics = detail["metrics"]
        for arm, labels in {PUBLISHED: frozen, **controls[case]}.items():
            measured = F.measures(F.confusion(truth, encoded(labels)[indices]))
            F.verify_measures(measured, metrics[arm], f"{case}/{arm}")
        prior_labels = predictions[PRIOR] if case == "complete" else frozen
        prior_choices = encoded(prior_labels)[indices]
        F.verify_measures(F.measures(F.confusion(truth, prior_choices)), metrics[PRIOR], f"{case}/{PRIOR}")
        for arm in review.MODES:
            labels = predictions[arm] if case == "complete" else frozen
            choices = encoded(labels)[indices]
            metrics[arm] = F.measures(F.confusion(truth, choices))
            detail["same_predictions_as_published"][arm] = np.array_equal(choices, encoded(frozen)[indices])
            references = {"paired_vs_published": PUBLISHED, "paired_vs_predecessor_visual": PRIOR,
                          "paired_vs_desktop": F.BASE, "paired_vs_character_desktop": F.CHARACTER,
                          "paired_vs_original_desktop": "desktop_fixed_v1"}
            for key, reference in references.items():
                before = prior_labels if reference == PRIOR else (
                    frozen if reference == PUBLISHED else controls[case][reference])
                old = encoded(before)[indices]
                paired = F.paired(truth, old, choices, metrics[reference], metrics[arm])
                if case == "complete":
                    independent = F.compare(rows, "full", before, labels, indices)
                    paired["candidate_minus_reference_95_source_bootstrap"] = independent[
                        "candidate_minus_reference_95_source_bootstrap"]
                    if any(paired[k] != independent[k] for k in ("corrected", "regressed")):
                        raise ValueError("Source-paired metrics differ from the confusion counts")
                    if reference == PRIOR:
                        transitions = Counter((a, b, y) for a, b, y in zip(old, choices, truth, strict=True) if a != b)
                        paired["transitions"] = [{"from": F.CLASSES[a], "to": F.CLASSES[b], "truth": F.LABELS[y],
                                                  "count": n} for (a, b, y), n in sorted(transitions.items())]
                detail.setdefault(key, {})[arm] = paired


def full_evaluation(args):
    config = F.read_json(args.policy)
    old = F.read_json(args.prior_results)
    verify_identity(args, config, old)
    visual_stack = previous.load_stack(args.cache, args.model,
                                       {previous.PARENT: args.confirmation_model, previous.REPLAY.EVIDENCE: args.evidence_model})
    _, visual_model, supported, _ = visual_stack
    visual_config, _ = visual_model
    jobs, requested, observations, visual_identity = previous.read_receipts(args, visual_config)
    development, source_seen, media_seen = previous.verify_development(args.cache, args, visual_config)
    known = {source for key in ("train", "valid") for source in F.group_ids(F.read_full_report(args.cache, key)["rows"])}
    cohorts, provenance, diagnostics = old["cohorts"], {}, {}
    for name, dataset, _, report_path, n in previous.prior.cohort_paths(args.cache):
        report, manifest = ((F.read_full_report(args.cache, "test"), None) if name == "official"
                            else F.read_external(dataset, n))
        rows = report["rows"]
        sources = F.group_ids(rows)
        source_set = set(sources)
        if source_seen & source_set:
            raise ValueError(f"{name} has sources overlapping development or another cohort")
        source_seen.update(source_set)
        if manifest is not None:
            hashes = {row["raw_sha256"] for row in manifest["rows"]}
            if len(hashes) != n or media_seen & hashes:
                raise ValueError(f"{name} has videos overlapping development or another cohort")
            media_seen.update(hashes)
        path, needed, stamp, archive, blocks, released = previous.source_output(
            args.cache, name, dataset, report_path, n, report, visual_stack)
        if jobs["cohorts"][name] != stamp or requested.get(path, []) != needed:
            raise ValueError(f"The frozen visual windows changed in {name}")
        windows = previous.check_visual_windows(dataset, manifest, observations.get(path, []))
        unlabeled = {**report, "rows": [{"id": row["id"]} for row in rows]}
        streams = review.adapt(prepared.current_cohort(dataset, unlabeled, blocks, released, visual_model,
                                                       supported["experts"], windows), visual_config)
        previous_scores = streams["prior"]
        probabilities = {arm: review.infer(streams, config["arms"][arm]["policies"]) for arm in review.MODES}
        outside = ~streams["eligible"]
        if any(not np.array_equal(v[outside], previous_scores[outside], equal_nan=True) for v in probabilities.values()):
            raise ValueError("Neutral review changed a row with incomplete evidence")
        predictions = {PRIOR: F.labels(previous_scores), **{arm: F.labels(v) for arm, v in probabilities.items()}}
        controls = F.replay(dataset, rows)
        if controls["complete"][F.BASE] != streams["base_labels"].tolist():
            raise ValueError(f"Basic desktop features and standalone labels differ in {name}")
        for case in controls:
            controls[case]["desktop_fixed_v1"] = archive[case]["desktop_fixed_v1"]
        slices = {name: np.arange(n)}
        if name == "official":
            slices["unseen_sources"] = np.flatnonzero(~np.isin(sources, tuple(known)))
            strength_targets = intensity.read_strength(args.meta, "test", report)
            strength_values = F.summarize_strength(strength_targets, {PRIOR: previous_scores, **probabilities},
                                                   np.flatnonzero(streams["eligible"]))
            for key, entry in strength_values.items():
                old["strength"][key].update(entry)
        for cohort, index in slices.items():
            record = cohorts[cohort]
            if len(index) != record["n"] or F.id_digest([rows[i] for i in index]) != record["test_ids_sha256"]:
                raise ValueError(f"Prior evaluation used a different set of clips in {cohort}")
            score_group(rows, index, record["cases"], archive, predictions, controls)
        details = []
        for i, row in enumerate(rows):
            before = predictions[PRIOR][i]
            changed = {arm: predictions[arm][i] for arm in probabilities if predictions[arm][i] != before}
            if changed:
                details.append({"id": row["id"], "truth": row["truth"]["full"], "prior": before,
                                "basic_desktop": str(streams["base_labels"][i]), "updated": changed})
        diagnostics[name] = details
        provenance[name] = stamp
        print("Replayed", name, n, "videos across", len(F.CASES), "conditions", flush=True)

    pooled = old["nonoverlap"]
    for arm in review.MODES:
        measures = [cohorts[group]["cases"]["complete"]["metrics"][arm] for group in F.DISJOINT_GROUPS]
        aggregate = F.measures(np.asarray([value["confusion"] for value in measures]).sum(0))
        aggregate["sample_weighted_macro_f1"] = float(np.average([value["macro_f1"] for value in measures],
                                                                 weights=[cohorts[group]["n"] for group in F.DISJOINT_GROUPS]))
        pooled["metrics"][arm] = aggregate
    gates = {arm: release_gate(cohorts, pooled, arm) for arm in review.MODES}
    F.save_json(args.output, {"released_commit": old["released_commit"], "arms": [*old["arms"], *review.MODES],
                              "cases": old["cases"], "cohorts": cohorts, "nonoverlap": pooled,
                              "release_gate": gates, "model_config": config, "model_sha256": F.sha_file(args.policy),
                              "prior_results_sha256": F.sha_file(args.prior_results), "provenance": provenance,
                              "cmma_development_manifests": development, "visual_model_identity": visual_identity,
                              "strength": old["strength"], "changed_rows": diagnostics})
    print({arm: g["passed"] for arm, g in gates.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "model", "policy", "development", "prior-results", "confirmation-model", "evidence-model",
                "jobs", "window-receipt", "development-window-receipt", "meta", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--source-screen", type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        full_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
