"""Fit symmetric, evidence-dependent guards for complete-input teacher review."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_desktop_neutral as prior
from scripts import chsims_teacher_cmma_segment_review as segment
from scripts import prepare_chsims_teacher_desktop_visual_development as prepared
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS


N, U, P = range(3)
DYNAMIC = "cmma_dynamic_guard"
WITHOUT_DESKTOP = "cmma_dynamic_guard_without_desktop"
FIXED = "cmma_symmetric_fixed_guard"
MODES = {
    DYNAMIC: {"desktop": True, "dynamic": True},
    WITHOUT_DESKTOP: {"desktop": False, "dynamic": True},
    FIXED: {"desktop": True, "dynamic": False},
}
STAGES = ((N, U), (U, N), (U, P), (P, U))


def local_inputs(records):
    """Keep one posterior per half and carry forward the weaker half's coverage."""
    probabilities = np.full((len(records), 2, len(LABELS)), np.nan)
    coverage = np.zeros(len(records))
    for i, record in enumerate(records):
        if record is None or len(record["windows"]) != 2:
            continue
        halves = record["windows"]
        if any(not w["scores"] or w["usable_frames"] < 1 or w["coverage"] < .20 for w in halves):
            continue
        values = np.asarray([[w["scores"][key] for key in LABELS] for w in halves], dtype=float)
        if not np.isfinite(values).all() or (values < 0.).any() or (values.sum(1) <= 0.).any():
            continue
        probabilities[i] = values / values.sum(1, keepdims=True)
        coverage[i] = min(w["coverage"] for w in halves)
    return probabilities, coverage


def adapt(streams):
    windows, coverage = local_inputs(streams["window_records"])
    return {**streams, "windows": windows, "coverage": coverage, "old": prior.choices(streams["prior"])}


def evidence(item, target, use_desktop, from_class=None):
    scores = item["prior"]
    old = item["old"]
    idx = np.arange(len(scores))
    by_class = np.clip(old, 0, P)
    modal, local = item["modal"], item["windows"]
    whole = modal[idx, :, by_class] - modal[:, :, target]
    windows = local[idx, :, by_class] - local[:, :, target]
    whole_valid = np.isfinite(whole).all(1)
    local_valid = np.isfinite(windows).all(1)
    clean_whole, clean_windows = np.nan_to_num(whole), np.nan_to_num(windows)
    second = np.sort(clean_whole, axis=1)[:, 1]
    repeated = clean_windows.min(1)
    coverage = item["coverage"]
    # A single opposed modality does not have the same force as two agreeing streams.
    opposition = np.maximum(np.maximum(second, 0.), np.maximum(repeated, 0.) * coverage)
    whole_support = np.maximum(-second, 0.)
    local_support = np.maximum(-clean_windows.max(1), 0.) * coverage
    support = np.maximum(whole_support, local_support)
    gap = scores[idx, by_class] - scores[:, target]
    features = [scores, item["reference"], clean_whole, modal[:, :, target],
                np.nan_to_num(local[:, :, target]), clean_windows, local_valid, coverage,
                np.eye(len(LABELS))[by_class, :2], gap]
    if use_desktop:
        cue = item["base_cues"][:, 0]
        cue_valid = item["base_cue_valid"][:, 0]
        quality = np.clip(np.nan_to_num(item["base_cue_quality"][:, 0]), 0., 1.)
        acoustic_margin = np.where(cue_valid, cue[:, target] - cue[idx, by_class], 0.)
        acoustic = np.maximum(acoustic_margin, 0.) * np.sqrt(quality)
        support = np.maximum(support, acoustic)
        features.extend((np.nan_to_num(item["base"]), np.nan_to_num(cue),
                         acoustic_margin, quality, cue_valid, acoustic))
    else:
        acoustic = np.zeros(len(scores))
    scope = item["eligible"] & whole_valid & (old >= 0)
    if from_class is None:
        scope &= old != U if target == U else old == U
    else:
        scope &= old == from_class
    return {"design": np.column_stack(features), "scope": scope, "gap": gap,
            "opposition": opposition, "whole_hold": second, "local_hold": repeated, "support": support,
            "coverage": coverage, "local_valid": local_valid, "acoustic_support": acoustic}


def guard(view, policy):
    cap, threshold = policy["gap"], policy["threshold"]
    if policy["dynamic"]:
        opposition, coverage = view["opposition"], view["coverage"]
        # The extra margin requires two measured halves. Repeated opposing cues shrink it.
        allowance = view["support"] * coverage * np.maximum(1. - opposition, 0.)
        cap = np.minimum(1., cap + policy["widen"] * allowance)
        threshold = np.clip(threshold + policy["slope"] * opposition
                            - policy["discount"] * view["support"], .51, .98)
        protect = opposition >= policy["force_preserve"]
    else:
        protect = ((view["whole_hold"] >= policy["force_preserve"])
                   | ((view["local_hold"] >= policy["force_preserve"]) & (view["coverage"] >= .25)))
    return cap, threshold, protect


def action(item, current, view, policy, probability=None):
    if probability is None:
        probability = segment.probe_probability(view["design"], policy["classifier"])
    cap, threshold, protected = guard(view, policy)
    eligible = (view["scope"] & (prior.choices(current) == item["old"])
                & (view["gap"] <= cap) & (probability >= threshold) & ~protected)
    return prior.override(current, eligible, policy["target"], probability), eligible


def infer(streams, arm_policy):
    item = adapt(streams)
    current = item["prior"]
    for policy in arm_policy:
        view = evidence(item, policy["target"], policy["desktop"], policy["from_class"])
        current, _ = action(item, current, view, policy)
    return current


def options(mode, target):
    # All grids are applied only to the registered development groups.
    gaps = (.15, .30, .45) if target == U else (.20, .45, .75)
    probabilities = (.55, .63, .71, .79, .87, .92, .96)
    if mode["dynamic"]:
        for gap, prob, widen, (slope, discount), hard in product(
                gaps, probabilities, (.45, 1.05, 1.65),
                ((.18, .08), (.35, .18), (.55, .30), (.75, .08)), (.43, .63, .85)):
            yield {**mode, "target": target, "gap": gap, "threshold": prob, "widen": widen,
                   "slope": slope, "discount": discount, "force_preserve": hard}
    else:
        for gap, prob, margin in product(gaps, probabilities, (.12, .24, .36, .52, .70)):
            yield {**mode, "target": target, "gap": gap, "threshold": prob, "force_preserve": margin}


def trained(groups, views, target):
    data = groups["cmma_train"]
    inputs = views["cmma_train"]
    usable = np.flatnonzero(inputs["scope"] & np.isfinite(inputs["design"]).all(1))
    sources = data["sources"][usable]
    if len(np.unique(sources)) < 8:
        return
    gold = (data["truth"][usable] == target).astype(int)
    design = inputs["design"]
    partitions = tuple(GroupKFold(n_splits=4).split(usable, groups=sources))
    for c in (.025, .10, .40, 1.6):
        classifier = segment.fit_probe(design[usable], gold, sources, c)
        if classifier is None:
            continue
        fit = np.full(len(design), np.nan)
        for train, valid in partitions:
            fold = segment.fit_probe(design[usable[train]], gold[train], sources[train], c)
            if fold is not None:
                fit[usable[valid]] = segment.probe_probability(design[usable[valid]], fold)
        if np.isfinite(fit[usable]).all():
            yield c, classifier, {
                name: fit if name == "cmma_train" else segment.probe_probability(item["design"], classifier)
                for name, item in views.items()
            }


def select(groups, current, mode, target, from_class):
    views = {name: evidence(item, target, mode["desktop"], from_class) for name, item in groups.items()}
    before = {name: prior.compact(item, current[name]) for name, item in groups.items()}
    ch = groups["chsims_valid"]
    unseen = ~ch["base_seen_source"]
    old_unseen = prior.compact(ch, current["chsims_valid"], mask=unseen)
    counts = {"screened": 0, "cmma_target_improved": 0, "all_development_protected": 0,
              "with_changed_high_gap": 0}
    best, chosen, final, after, next_unseen = None, None, current, before, old_unseen
    for c, classifier, probabilities in trained(groups, views, target):
        for candidate in options(mode, target):
            counts["screened"] += 1
            policy = {**candidate, "c": c, "classifier": classifier, "from_class": from_class}
            actions = {name: action(item, current[name], views[name], policy, probabilities[name])
                       for name, item in groups.items()}
            if not any(change.any() for _, change in actions.values()):
                continue
            results = {name: prior.compact(groups[name], *change) for name, change in actions.items()}
            cmma_gain = results["cmma_valid"]["recall_hits"][target] - before["cmma_valid"]["recall_hits"][target]
            counts["cmma_target_improved"] += int(cmma_gain > 0)
            if not all(prior.protects(results[name], old) for name, old in before.items()):
                continue
            novel = prior.compact(ch, *actions["chsims_valid"], mask=unseen)
            if not prior.protects(novel, old_unseen):
                continue
            new_novel = novel["recall_hits"][target] - old_unseen["recall_hits"][target]
            train_gain = results["cmma_train"]["recall_hits"][target] - before["cmma_train"]["recall_hits"][target]
            if max(cmma_gain, new_novel, train_gain) <= 0:
                continue
            counts["all_development_protected"] += 1
            widened = np.count_nonzero(actions["cmma_valid"][1] & (views["cmma_valid"]["gap"] > policy["gap"]))
            counts["with_changed_high_gap"] += int(widened > 0)
            rank = (cmma_gain, new_novel, results["cmma_valid"]["source_accuracy"],
                    results["cmma_valid"]["macro_f1"], train_gain,
                    -results["cmma_valid"]["changed"] - results["chsims_valid"]["changed"])
            if best is None or rank > best:
                chosen = policy
                final = {name: choice for name, (choice, _) in actions.items()}
                after, next_unseen, best = results, novel, rank
    return chosen, final, {"target": LABELS[target], "from": LABELS[from_class],
                           "tested": counts, "before": before, "after": after,
                           "desktop_source_disjoint": {"before": old_unseen, "after": next_unseen}}


def load_development(development, visual_model, supplemental=None):
    groups = prior.load_development(development, visual_model)
    visual = read_json(visual_model)
    if supplemental is not None:
        from scripts import prepare_chsims_teacher_dynamic_neutral_windows as extra
        extra.development_windows(groups, development, supplemental)
    for item in groups.values():
        reference = item["reference"]
        old = prior.choices(reference)
        requested = np.zeros(len(old), dtype=bool)
        if visual["rule"] is not None:
            requested |= (old == N) & (reference[:, N] - reference[:, U] <= visual["rule"]["whole_gap"])
        if visual["positive_rule"] is not None:
            requested |= (old == U) & (reference[:, U] - reference[:, P] <= visual["positive_rule"]["gap"])
        if supplemental is not None:
            requested |= extra.scope(item["prior"], item["eligible"])
        item["window_records"] = [record if use else None
                                  for record, use in zip(item["window_records"], requested & item["eligible"], strict=True)]
    return {name: adapt(item) for name, item in groups.items()}


def fit(development, visual_model, supplemental, output):
    groups = load_development(development, visual_model, supplemental)
    arms = {}
    for arm, mode in MODES.items():
        current = {key: item["prior"] for key, item in groups.items()}
        policies, diagnostics = [], []
        for target, from_class in STAGES:
            policy, current, stage = select(groups, current, mode, target, from_class)
            if policy is not None:
                policies.append(policy)
            diagnostics.append(stage)
        arms[arm] = {"policy": policies, "development": diagnostics}
        print(arm, [(stage["from"], stage["target"], stage["tested"],
                    {k: v["correct"] for k, v in stage["after"].items()}) for stage in diagnostics], flush=True)
    save_json(output, {"arms": arms, "development_sha256": sha_file(development),
                       "prior_model_sha256": sha_file(visual_model), "implementation": sha_file(Path(__file__)),
                       "preparation_sha256": sha_file(Path(prepared.__file__)),
                       "supplemental_development_sha256": sha_file(supplemental) if supplemental else None,
                       "development_coverage": {name: {"rows": len(group["prior"]),
                            "complete": int(group["eligible"].sum()),
                            "valid_window_pair": int(np.count_nonzero(group["coverage"])),
                            "sources": len(np.unique(group["sources"]))} for name, group in groups.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "prior-model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--supplemental", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        fit(args.development, args.prior_model, args.supplemental, args.output)


if __name__ == "__main__":
    main()
