"""Protect polarity from weak neutral overrides and test late audiovisual recovery."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_temporal_head as temporal
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS
from scripts import chsims_teacher_cmma_segment_review as segment


ARM = "cmma_temporal_polarity_review"
PROTECT_ONLY = "cmma_temporal_polarity_protect_only"
WITHOUT_LATE = "cmma_temporal_polarity_without_late"
MODES = (ARM, PROTECT_ONLY, WITHOUT_LATE)
N, U, P = temporal.N, temporal.U, temporal.P
prior = temporal.prior
acoustic = temporal.acoustic


def prepared(streams, anchor):
    result = temporal.feature_inputs(streams, anchor)
    sound = acoustic.sound_arrays(streams["acoustic_window_records"])
    return {**result, "reference": streams["reference"], "desktop": streams["base"],
            "sound_heads": sound["scores"]}


def margins(values, target):
    # A signal favors the proposed class only when it also beats the third class.
    return np.nan_to_num(values[..., target] - np.delete(values, target, axis=-1).max(-1))


def observation(data, target, ordered=True):
    whole = margins(data["modal"], target)
    visual = margins(data["visual"], target) * np.sqrt(data["visual_quality"][:, None])
    voice = margins(data["acoustic"], target) * np.sqrt(data["acoustic_reliability"])
    raw = margins(data["sound_heads"], target) * np.sqrt(data["acoustic_reliability"][..., None])
    specialist = raw[:, :, 1]
    voice_max = np.maximum(voice, .85 * specialist)
    both = np.maximum(np.minimum(visual, voice), 0.)
    old_style = np.maximum.reduce((np.sort(whole, 1)[:, 1], visual.min(1), voice.min(1)))
    single = np.maximum.reduce((whole.max(1), visual.max(1), voice_max.max(1)))
    independent = np.column_stack((whole[:, 0], np.maximum(whole[:, 1], voice_max.max(1)),
                                   np.maximum(whole[:, 2], visual.max(1))))
    backed = np.maximum(np.sort(independent, axis=1)[:, 1], both.max(1))
    sustained = np.maximum(np.maximum(visual.min(1), voice.min(1)), 0.)
    desktop = margins(data["desktop"], target)
    reference = margins(data["reference"], target)
    if ordered:
        timeline = (visual, voice, specialist, both, both[:, 1] - both[:, 0])
    else:
        timeline = tuple(np.sort(value, axis=1) for value in (visual, voice, specialist, both))
    design = np.column_stack((data["anchor"], whole, desktop, reference, single, backed, sustained,
                              np.nan_to_num(old_style), *timeline))
    disagreement = np.minimum(single, np.maximum(margins(data["anchor"], target), 0.) + .32)
    return {"features": design, "whole": whole, "any": single, "bounded_peak": disagreement,
            "backed": backed, "sustained": sustained,
            "late": both[:, 1], "early": both[:, 0], "either": both.max(1), "steady": both.min(1),
            "reference": reference, "desktop": desktop, "old_style": old_style,
            "anchor_margin": margins(data["anchor"], target)}


def calibration_groups(ch):
    known = np.unique(ch["sources"][ch["base_seen_source"]])
    ordered = sorted(known, key=lambda source: sha256(f"polarity-calibration-v1|{source}".encode()).hexdigest())
    # The inherited desktop-unseen set is never used in the second head's fit.
    return set(ordered[: 2 * len(ordered) // 3])


def source_probes(groups, views, source, target, pairwise, mixed):
    active = {k: group["eligible"] & (prior.choices(group["anchor"]) == source) for k, group in groups.items()}
    names = ("cmma_train", "chsims_valid") if mixed else ("cmma_train",)
    subset_ch = calibration_groups(groups["chsims_valid"]) if mixed else set()
    blocks, targets, sources = [], [], []
    for name in names:
        group, array = groups[name], views[name]["features"]
        mask = active[name] & np.isfinite(array).all(1)
        if name == "chsims_valid":
            mask &= np.isin(group["sources"], sorted(subset_ch))
        if pairwise:
            mask &= np.isin(group["truth"], (source, target))
        blocks.append(array[mask])
        targets.append((group["truth"][mask] == target).astype(int))
        sources.append(group["sources"][mask])
    x, gold, samples = np.concatenate(blocks), np.concatenate(targets), np.concatenate(sources)
    if len(np.unique(samples)) < 8:
        return
    folds = tuple(GroupKFold(n_splits=4).split(x, groups=samples))
    for c in (.025, .15, .70):
        model = segment.fit_probe(x, gold, samples, c)
        if model is None:
            continue
        out = {name: segment.probe_probability(v["features"], model) for name, v in views.items()}
        finished = True
        for learn, held in folds:
            local = segment.fit_probe(x[learn], gold[learn], samples[learn], c)
            if local is None:
                finished = False
                break
            for name in names:
                held_sources = active[name] & np.isin(groups[name]["sources"], np.unique(samples[held]))
                out[name][held_sources] = segment.probe_probability(views[name]["features"][held_sources], local)
        if finished:
            yield model, out


def keep_original(obs, rule, probability):
    evidence = obs[rule["evidence"]]
    strong = (evidence >= rule["strength"]) & (obs["anchor_margin"] >= rule["anchor_floor"])
    if probability is None:
        return strong
    return strong & (probability >= rule["posterior"])


def near_sets(data, probabilities, source, route):
    # Define a broader challenge set with the same model on development only.
    view = temporal.route_view(data, probabilities, source, U, route.get("conditional", False))
    return (view["scope"] & (view["gap"] <= min(route["gap"] + .20, 1.))
            & (view["probability"] >= min(route["probability"], .68))
            & (view["margin"] >= route["margin"]) & (view["opposition"] <= route["opposition"] + .20))


def guard_options(groups, obs, source):
    for key, value, anchor_floor in product(("any", "bounded_peak", "backed", "sustained"),
                                            (.18, .25, .32, .39, .46, .55, .64), (0., .10, .20)):
        yield {"class": source, "evidence": key, "strength": value, "classifier": None,
               "anchor_floor": anchor_floor}, None
    # This head predicts neutrality. Low-neutral confidence is a regression alert.
    for mixed in (False, True):
        for model, probability in source_probes(groups, obs, source, U, True, mixed):
            for evidence, value, threshold in product(("any", "backed"), (.16, .26, .36, .46),
                                                      (.55, .64, .73, .82, .90)):
                rule = {"class": source, "evidence": evidence, "strength": value, "mixed_calibration": mixed,
                        "posterior": threshold, "classifier": model, "anchor_floor": 0.}
                yield rule, {k: 1. - v for k, v in probability.items()}


def guard_apply(data, labels, obs, rule, risk=None):
    if risk is None and rule["classifier"] is not None:
        risk = 1. - segment.probe_probability(obs["features"], rule["classifier"])
    same_origin = prior.choices(data["anchor"]) == rule["class"]
    protected = same_origin & (prior.choices(labels) == U) & keep_original(obs, rule, risk)
    return np.where(protected[:, None], data["anchor"], labels), protected


def metrics(groups, values):
    return {name: prior.compact(group, values[name]) for name, group in groups.items()}


def checks(groups, output, before, original):
    after = metrics(groups, output)
    hold = all(prior.protects(after[name], before[name]) for name in groups)
    ch = groups["chsims_valid"]
    novel = ~ch["base_seen_source"]
    return after, hold and prior.protects(prior.compact(ch, output["chsims_valid"], mask=novel),
                                         prior.compact(ch, original["chsims_valid"], mask=novel))


def choose_protection(groups, current, raw_temporal, route):
    source = route["source"]
    view = {name: observation(item, source) for name, item in groups.items()}
    broad = {name: near_sets(item, raw_temporal[name], source, route) for name, item in groups.items()}
    old = metrics(groups, current)
    best, picked, chosen, saved, final = None, None, current, None, old
    counts = {"evaluated": 0, "development_preserved": 0, "positive_held_challenge": 0}
    for policy, risk in guard_options(groups, view, source):
        counts["evaluated"] += 1
        result = {key: guard_apply(item, current[key], view[key], policy, None if risk is None else risk[key])[0]
                  for key, item in groups.items()}
        after, safe = checks(groups, result, old, current)
        if not safe:
            continue
        counts["development_preserved"] += 1
        score = {}
        for key, item in groups.items():
            certificate = keep_original(view[key], policy, None if risk is None else risk[key])
            rejected = certificate & broad[key]
            label = item["truth"]
            score[key] = {"correct_original_protected": int((rejected & (label == source)).sum()),
                          "neutral_excluded": int((rejected & (label == U)).sum()),
                          "true_original": int((broad[key] & (label == source)).sum()),
                          "true_neutral": int((broad[key] & (label == U)).sum()),
                          "candidate_count": int(broad[key].sum())}
        held = [val for key, val in score.items() if key != "cmma_train"]
        # Each corpus and each direction receives comparable weight in the challenge.
        net = sum(value["correct_original_protected"] / (4. + value["true_original"])
                  - value["neutral_excluded"] / (4. + value["true_neutral"]) for value in held)
        real_gain = sum(after[k]["correct"] - old[k]["correct"] for k in groups)
        if net <= 0 and real_gain <= 0:
            continue
        counts["positive_held_challenge"] += int(net > 0)
        # Favor rules that preserve actual changes, then protect polar hard cases
        # across sources on the wider, predeclared development challenge.
        rank = (real_gain, net, -sum(v["neutral_excluded"] for v in held),
                score["cmma_train"]["correct_original_protected"] - score["cmma_train"]["neutral_excluded"])
        if best is None or rank > best:
            best, picked, chosen, saved, final = rank, policy, result, score, after
    return picked, chosen, {"class": LABELS[source], "before": old, "after": final,
                            "tested": counts, "challenge": saved}


def recovery_gate(data, current, obs, oppose, policy, probability=None):
    anchor = data["anchor"]
    target = policy["target"]
    strength = obs[policy["evidence"]]
    start = data["eligible"] & data["observed_pair"] & (prior.choices(anchor) == U)
    start &= prior.choices(current) == U
    start &= (anchor[:, U] - anchor[:, target]) <= policy["gap"]
    start &= (strength >= policy["strength"]) & (oppose[policy["counter"]] <= policy["max_counter"])
    if policy["transition"]:
        start &= obs["late"] - obs["early"] >= policy["transition"]
    if policy["min_reference"]:
        start &= obs["reference"] >= policy["min_reference"]
    if probability is None and policy["classifier"] is not None:
        probability = segment.probe_probability(obs["features"], policy["classifier"])
    confidence = np.clip(.51 + .43 * strength, .51, .97)
    if probability is not None:
        start &= probability >= policy["posterior"]
        confidence = np.maximum(confidence, probability)
    return prior.override(current, start, target, confidence), start


def recovery_options(groups, obs, target, ordered):
    candidates = ("backed", "either", "steady", "late") if ordered else ("backed", "either", "steady")
    # A neutral judgment needs independent polar evidence before it can be changed.
    # The late branch is the only one that can require a rise between the halves.
    for evidence in candidates:
        transitions = (0., .12) if evidence == "late" else (0.,)
        for strength, gap, counter, reference, transition in product(
                (.18, .28, .40, .52), (.32, .55, .75, 1.), (.22, .40, .64), (0., .08), transitions):
            yield {"target": target, "evidence": evidence, "strength": strength, "gap": gap,
                   "counter": "backed", "max_counter": counter, "min_reference": reference,
                   "transition": transition, "classifier": None, "ordered": ordered}, None
    for family, mixed in product((True, False), (False, True)):
        for model, values in source_probes(groups, obs, U, target, family, mixed):
            for evidence, strength, gap, threshold in product(candidates, (.16, .25, .38),
                                                              (.40, .70, 1.), (.53, .63, .73, .84)):
                yield {"target": target, "evidence": evidence, "strength": strength, "gap": gap,
                       "counter": "backed", "max_counter": .65, "min_reference": 0., "transition": 0.,
                       "classifier": model, "posterior": threshold, "ordered": ordered, "mixed_calibration": mixed}, values


def choose_recovery(groups, current, target, ordered):
    views = {name: observation(item, target, ordered) for name, item in groups.items()}
    opposite = {name: observation(item, U, ordered) for name, item in groups.items()}
    before = metrics(groups, current)
    best, selected, chosen, final = None, None, current, before
    counts = {"evaluated": 0, "positive_dev": 0, "all_development_protected": 0}
    for policy, probability in recovery_options(groups, views, target, ordered):
        counts["evaluated"] += 1
        updates = {key: recovery_gate(item, current[key], views[key], opposite[key], policy,
                                      None if probability is None else probability[key])
                   for key, item in groups.items()}
        if not any(changes.any() for _, changes in updates.values()):
            continue
        result = {key: row[0] for key, row in updates.items()}
        after, safe = checks(groups, result, before, current)
        gains = {k: v["correct"] - before[k]["correct"] for k, v in after.items()}
        counts["positive_dev"] += int(any(val > 0 for val in gains.values()))
        if not safe or sum(gains.values()) <= 0:
            continue
        counts["all_development_protected"] += 1
        # Recovery must generalize to entire new conversations; prioritize held development.
        rank = (sum(v for k, v in gains.items() if k != "cmma_train"), gains["chsims_valid"],
                gains["cmma_valid_extra"], sum(v["macro_f1"] for k, v in after.items() if k != "cmma_train"),
                gains["cmma_train"], -sum(mask.sum() for _, mask in updates.values()))
        if best is None or rank > best:
            best, selected, chosen, final = rank, policy, result, after
    return selected, chosen, {"target": LABELS[target], "before": before, "after": final, "tested": counts}


def infer(streams, policy, repair_policy, previous_ordered_policy):
    torch.set_num_threads(2)
    anchor = temporal.repair.infer(streams, repair_policy)
    data = prepared(streams, anchor)
    probability = temporal.model_probability(data, previous_ordered_policy["model"])
    current = temporal.run_policies(data, probability, previous_ordered_policy["routes"])
    for rule in policy["protect"]:
        current, _ = guard_apply(data, current, observation(data, rule["class"]), rule)
    for rule in policy["recover"]:
        ordered = rule["ordered"]
        current, _ = recovery_gate(data, current, observation(data, rule["target"], ordered),
                                   observation(data, U, ordered), rule)
    return current


def loaded_batches(args, repair_policy):
    from scripts import prepare_chsims_teacher_segment_acoustics as observe
    from scripts import prepare_cmma_temporal_sources as extra

    base = temporal.dynamic.load_development(args.development, args.visual_model, args.visual_development)
    observe.attach_development(base, args.development, args.acoustic_development.with_name("development-acoustic-jobs.json"),
                               args.acoustic_development)
    anchor = acoustic.replay_repair(base, repair_policy)
    groups = {name: temporal.group_indices({**prepared(item, anchor[name]["prior"]),
                                            "sources": item["sources"], "truth": item["truth"]})
              for name, item in base.items()}
    groups["chsims_valid"]["base_seen_source"] = base["chsims_valid"]["base_seen_source"]
    additions, _ = extra.read_temporal_development(args.additional_development)
    sources = set(np.concatenate([group["sources"] for group in groups.values()]))
    for name, extra_raw in additions.items():
        if set(extra_raw["sources"]) & sources:
            raise ValueError("The added development groups must stay source-disjoint")
        sources.update(extra_raw["sources"])
        data = temporal.group_indices({**prepared(extra_raw, temporal.repair.infer(extra_raw, repair_policy)),
                                       "sources": extra_raw["sources"], "truth": extra_raw["truth"]})
        if name == "train":
            target = groups["cmma_train"]
            temporal.merge_training(target, data)
            for key in ("reference", "desktop", "sound_heads"):
                target[key] = np.concatenate((target[key], data[key]))
        elif name == "valid":
            groups["cmma_valid_extra"] = data
        else:
            raise ValueError(f"Not a development split: {name}")
    return groups


def fit(args):
    past = read_json(args.previous_temporal_model)
    repair_model = read_json(args.repair_model)
    hashes = {"implementation": sha_file(Path(temporal.__file__)), "development_sha256": sha_file(args.development),
              "additional_development_sha256": sha_file(args.additional_development),
              "supplemental_development_sha256": sha_file(args.visual_development),
              "acoustic_development_sha256": sha_file(args.acoustic_development),
              "prior_model_sha256": sha_file(args.visual_model), "previous_corroborated_model_sha256": sha_file(args.repair_model)}
    if any(past[key] != value for key, value in hashes.items()):
        raise ValueError("Polarity training must reuse the previous source-held temporal inputs")
    repair_policy = repair_model["arms"][temporal.repair.REPAIR]["policy"]
    groups = loaded_batches(args, repair_policy)
    old = past["arms"][temporal.ORDERED]["policy"]
    _, raw = temporal.training_predictions(groups, True, old["model"]["profile"])
    for name, data in groups.items():
        if name != "cmma_train":
            raw[name] = temporal.model_probability(data, old["model"])
    current = {name: temporal.run_policies(item, raw[name], old["routes"]) for name, item in groups.items()}
    previous_metrics = metrics(groups, current)
    if any(previous_metrics[k]["confusion"] != old["development"]["after"][k]["confusion"] for k in groups):
        raise ValueError("Cannot reproduce the source-folded development predictions of the previous temporal head")
    protection, guard_stats = [], []
    for route in old["routes"]:
        rule, current, detail = choose_protection(groups, current, raw, route)
        guard_stats.append(detail)
        if rule is not None:
            protection.append(rule)
        print("protection", LABELS[route["source"]], detail["tested"], rule and {
            k: v for k, v in rule.items() if k != "classifier"}, flush=True)
    arms = {PROTECT_ONLY: {"policy": {"protect": protection, "recover": []},
                           "development": {"after": metrics(groups, current)}}}
    for arm, ordered in ((ARM, True), (WITHOUT_LATE, False)):
        state, policies, stats = current, [], []
        for target in (N, P):
            rule, state, detail = choose_recovery(groups, state, target, ordered)
            stats.append(detail)
            if rule is not None:
                policies.append(rule)
            print(arm, LABELS[target], detail["tested"], rule and {
                k: v for k, v in rule.items() if k != "classifier"}, flush=True)
        arms[arm] = {"policy": {"protect": protection, "recover": policies},
                     "development": {"stages": stats, "after": metrics(groups, state)}}
    save_json(args.output, {**hashes, "implementation": sha_file(Path(__file__)),
                           "previous_temporal_model_sha256": sha_file(args.previous_temporal_model),
                           "visual_development_sha256": hashes["supplemental_development_sha256"],
                           "repair_model_sha256": hashes["previous_corroborated_model_sha256"],
                           "additional_development": past["additional_development"],
                           "development_groups": past["development_groups"], "previous_development": previous_metrics,
                           "development_calibration_sources": sorted(calibration_groups(groups["chsims_valid"])),
                           "protection_development": guard_stats, "arms": arms})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "visual-model", "visual-development", "acoustic-development",
                "repair-model", "previous-temporal-model", "additional-development", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    with threadpool_limits(limits=4, user_api="blas"):
        torch.set_num_threads(2)
        fit(parser.parse_args())


if __name__ == "__main__":
    main()
