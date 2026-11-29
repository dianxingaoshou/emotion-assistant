"""Fit and replay neutral review with independent text or two-window corroboration."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_desktop_neutral as prior
from scripts import chsims_teacher_cmma_dynamic_guard as dynamic
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS


N, U, P = dynamic.N, dynamic.U, dynamic.P
ARM = "cmma_corroborated_guard"
REPAIR = "cmma_corroborated_guard_repair_only"
WITHOUT_DESKTOP = "cmma_corroborated_guard_without_desktop"
MODES = (ARM, REPAIR, WITHOUT_DESKTOP)
TEXT = 0
ACOUSTIC = 0


def target_margins(probabilities, original, target, slack):
    without = np.delete(probabilities, target, axis=-1)
    absolute = probabilities[..., target] - without.max(axis=-1)
    original = np.broadcast_to(original, probabilities.shape[:-1])[..., None]
    previous = np.take_along_axis(probabilities, original, axis=-1)[..., 0]
    relative = probabilities[..., target] - previous
    # Even with relative agreement, avoid treating a strong third-class opinion as support.
    return np.minimum(relative, absolute + slack)


def evidence(item, target, from_class, desktop, slack=0., refit=False):
    original = np.clip(item["old"], 0, P)
    text = target_margins(item["modal"][:, TEXT, :], original, target, slack)
    half = target_margins(item["windows"], original[:, None], target, slack)
    local = half.min(axis=1)
    text = np.nan_to_num(text)
    local = np.nan_to_num(local)
    independent = (text > 0.) | (local > 0.)
    support = np.maximum(np.maximum(text, 0.), np.maximum(local, 0.) * item["coverage"])
    blocked = np.zeros(len(original), dtype=bool)
    if desktop and target == U:
        raw = prior.choices(item["base_cues"][:, ACOUSTIC])
        fused = prior.choices(item["base"])
        blocked = ((fused == N) & (raw == U) & item["base_cue_valid"][:, ACOUSTIC] & ~independent)
    streams = item
    if refit and blocked.any():
        streams = {**item, "base_cues": item["base_cues"].copy(),
                   "base_cue_quality": item["base_cue_quality"].copy(),
                   "base_cue_valid": item["base_cue_valid"].copy()}
        streams["base_cues"][blocked, ACOUSTIC] = 0.
        streams["base_cue_quality"][blocked, ACOUSTIC] = 0.
        streams["base_cue_valid"][blocked, ACOUSTIC] = False
    view = dynamic.evidence(streams, target, desktop, from_class)
    view["support"] = np.where(blocked, 0., view["support"])
    if refit:
        pieces = [view["design"], text, local, support, independent]
        if desktop:
            pieces.append(blocked)
        view["design"] = np.column_stack(pieces)
    return {**view, "text_margin": text, "both_window_margin": local, "corroboration": support,
            "independent": independent, "blocked_expansion": blocked}


def guard(view, policy):
    if policy.get("opposition_relief", 0.) == 0.:
        return dynamic.guard(view, policy)
    softened = view["opposition"] * (1. - policy["opposition_relief"] * view["corroboration"])
    return dynamic.guard({**view, "opposition": softened}, policy)


def action(item, current, view, policy, probability=None):
    if probability is None:
        probability = dynamic.segment.probe_probability(view["design"], policy["classifier"])
    cap, level, keep = guard(view, policy)
    selected = (view["scope"] & (prior.choices(current) == item["old"])
                & (view["gap"] <= cap) & (probability >= level) & ~keep)
    return prior.override(current, selected, policy["target"], probability), selected


def infer(streams, arm_policy):
    item = dynamic.adapt(streams)
    current = item["prior"]
    for policy in arm_policy:
        view = evidence(item, policy["target"], policy["from_class"], policy["desktop"],
                        policy["slack"], policy["refit"])
        current, _ = action(item, current, view, policy)
    return current


def options(target, source, desktop, slack):
    # A large-gap neutral reconsideration always needs extra evidence to expand the cap.
    gaps = (.10, .20, .30) if target == U else (.20, .45, .75)
    for gap, threshold, (widen, slope, discount), force, relief in product(
            gaps, (.55, .63, .71, .79, .87, .93, .96),
            ((.30, .45, 0.), (.65, .60, .08), (1.20, .75, .10), (1.65, .45, .18)),
            (.36, .50, .70), (0., .45, .75)):
        yield {"target": target, "from_class": source, "desktop": desktop, "dynamic": True, "refit": True,
               "gap": gap, "threshold": threshold, "widen": widen, "slope": slope, "discount": discount,
               "force_preserve": force, "opposition_relief": relief, "slack": slack}


def select(groups, current, desktop, target, source):
    latest = {name: prior.compact(data, current[name]) for name, data in groups.items()}
    ch = groups["chsims_valid"]
    novel = ~ch["base_seen_source"]
    before_novel = prior.compact(ch, current["chsims_valid"], mask=novel)
    rank, selected, scores, after, novel_after = None, None, current, latest, before_novel
    checks = {"screened": 0, "cmma_target_gain": 0, "protected": 0, "high_gap_cmma": 0}
    # Use the same evidence profiles in both refits. The no-desktop arm has no desktop features.
    for slack in (0., .08):
        view = {name: evidence(data, target, source, desktop, slack, True) for name, data in groups.items()}
        for c, classifier, posterior in dynamic.trained(groups, view, target):
            for rule in options(target, source, desktop, slack):
                checks["screened"] += 1
                rule = {**rule, "c": c, "classifier": classifier}
                outputs = {n: action(data, current[n], view[n], rule, posterior[n]) for n, data in groups.items()}
                if not any(change.any() for _, change in outputs.values()):
                    continue
                metrics = {n: prior.compact(groups[n], *value) for n, value in outputs.items()}
                cmma, training = metrics["cmma_valid"], metrics["cmma_train"]
                improvement = cmma["recall_hits"][target] - latest["cmma_valid"]["recall_hits"][target]
                checks["cmma_target_gain"] += int(improvement > 0)
                if not all(prior.protects(m, latest[k]) for k, m in metrics.items()):
                    continue
                held = prior.compact(ch, *outputs["chsims_valid"], mask=novel)
                if not prior.protects(held, before_novel):
                    continue
                gain_novel = held["recall_hits"][target] - before_novel["recall_hits"][target]
                gain_train = training["recall_hits"][target] - latest["cmma_train"]["recall_hits"][target]
                if max(improvement, gain_novel, gain_train) <= 0:
                    continue
                checks["protected"] += 1
                checks["high_gap_cmma"] += int((outputs["cmma_valid"][1]
                                               & (view["cmma_valid"]["gap"] > rule["gap"])).any())
                key = (improvement, gain_novel, cmma["source_accuracy"], cmma["macro_f1"], gain_train,
                       -cmma["changed"] - metrics["chsims_valid"]["changed"])
                if rank is None or key > rank:
                    rank, selected, after, novel_after = key, rule, metrics, held
                    scores = {name: value[0] for name, value in outputs.items()}
    return selected, scores, {"target": LABELS[target], "from": LABELS[source], "tested": checks,
                              "before": latest, "after": after,
                              "desktop_source_disjoint": {"before": before_novel, "after": novel_after}}


def fit(development, visual, prior_model, supplement, output):
    groups = dynamic.load_development(development, visual, supplement)
    past = read_json(prior_model)
    if (past["development_sha256"] != sha_file(development) or past["prior_model_sha256"] != sha_file(visual)
            or past["supplemental_development_sha256"] != sha_file(supplement)
            or past["implementation"] != sha_file(Path(dynamic.__file__))):
        raise ValueError("This comparison must use the previous dynamic model's development inputs")
    held_repair = [{**rule, "slack": 0., "refit": False} for rule in past["arms"][dynamic.DYNAMIC]["policy"]]
    arms = {REPAIR: {"policy": held_repair, "development": [], "inherits_coefficients": dynamic.DYNAMIC}}
    for arm, desktop in ((ARM, True), (WITHOUT_DESKTOP, False)):
        current = {key: item["prior"] for key, item in groups.items()}
        active, diagnostics = [], []
        for target, source in dynamic.STAGES:
            policy, current, result = select(groups, current, desktop, target, source)
            diagnostics.append(result)
            if policy is not None:
                active.append(policy)
        arms[arm] = {"policy": active, "development": diagnostics}
        print(arm, [(stage["from"], stage["target"], stage["tested"],
                    [value["correct"] for value in stage["after"].values()]) for stage in diagnostics], flush=True)
    save_json(output, {"arms": arms, "implementation": sha_file(Path(__file__)),
                       "prior_model_sha256": sha_file(visual),
                       "previous_dynamic_model_sha256": sha_file(prior_model),
                       "original_dynamic_implementation_sha256": sha_file(Path(dynamic.__file__)),
                       "development_sha256": sha_file(development),
                       "supplemental_development_sha256": sha_file(supplement),
                       "preparation_sha256": past["preparation_sha256"],
                       "development_coverage": past["development_coverage"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "visual-model", "previous-dynamic-model", "supplemental", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        fit(args.development, args.visual_model, args.previous_dynamic_model, args.supplemental, args.output)


if __name__ == "__main__":
    main()
