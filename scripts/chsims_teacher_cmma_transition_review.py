"""Text-window polarity safeguards and matched transition recovery on held sources."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_temporal_polarity as polarity
from scripts import chsims_teacher_cmma_temporal_head as temporal
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS


ARM = "cmma_transition_review"
PROTECT = "cmma_transition_text_protect_only"
WITHOUT_MATCH = "cmma_transition_without_match"
MODES = (ARM, PROTECT, WITHOUT_MATCH)
N, U, P = polarity.N, polarity.U, polarity.P
prior = polarity.prior
probe = polarity.segment


def evidence(data, target):
    base = polarity.observation(data, target)
    whole = base["whole"]
    audio = polarity.margins(data["acoustic"], target) * np.sqrt(data["acoustic_reliability"])
    visual = polarity.margins(data["visual"], target) * np.sqrt(data["visual_quality"][:, None])
    early_u_audio = polarity.margins(data["acoustic"][:, 0], U) * np.sqrt(data["acoustic_reliability"][:, 0])
    early_u_visual = polarity.margins(data["visual"][:, 0], U) * np.sqrt(data["visual_quality"])
    text = np.maximum(whole[:, 0], 0.)
    any_visual, any_audio = np.maximum(visual.max(1), 0.), np.maximum(audio.max(1), 0.)
    same_time = np.minimum(np.maximum(audio, 0.), np.maximum(visual, 0.))
    window = same_time.max(1)
    # Text must provide evidence independent of whichever audiovisual window supports the label.
    text_both = np.sqrt(text * window)
    text_either = np.maximum(np.sqrt(text * any_visual), np.sqrt(text * any_audio))
    stable_visual = np.maximum(visual.min(1), 0.)
    visual_audio = np.sqrt(stable_visual * np.maximum(whole[:, 1], 0.))
    early_neutral = np.maximum(early_u_visual, early_u_audio)
    neutral_context = polarity.observation(data, U)["backed"]
    # The recovery classifier can learn transitions that the original whole-clip confidence
    # missed; anchor confidence is checked separately by the acceptance rule.
    design = np.column_stack((whole, base["reference"], base["desktop"], audio, visual, same_time,
                              early_u_audio, early_u_visual, same_time[:, 1] - same_time[:, 0],
                              neutral_context, data["acoustic_reliability"], data["visual_quality"]))
    guard = np.column_stack((base["features"], text_both, text_either, visual_audio, neutral_context))
    return {**base, "local_audio": audio, "local_visual": visual, "text_window": text_both,
            "text_local": text_either, "visual_audio": visual_audio, "design": design,
            "guard": guard, "first_neutral": early_neutral, "neutral_context": neutral_context}


def supported(obs, rule, risk=None):
    active = ((obs[rule["feature"]] >= rule["minimum"])
              & (obs["anchor_margin"] >= rule["anchor_floor"]))
    if "risk_classifier" in rule:
        if risk is None:
            risk = 1. - probe.probe_probability(obs["guard"], rule["risk_classifier"])
        active &= risk >= rule["risk_floor"]
    return active


def veto(previous, anchor, obs, rule, risk=None):
    correct_kind = (prior.choices(previous) == U) & (prior.choices(anchor) == rule["source"])
    active = supported(obs, rule, risk) & correct_kind
    return np.where(active[:, None], anchor, previous), active


def challenge_signals(groups, raw, routes, source):
    route = next(r for r in routes if r["source"] == source)
    result = {}
    for name, data in groups.items():
        eligible = polarity.near_sets(data, raw[name], source, route)
        score = np.nan_to_num(raw[name][:, U])
        # A decision much closer to the operational cutoff is a better stress example.
        low = min(route["probability"], .68)
        span = max(.05, route["probability"] - low)
        weight = .10 + np.clip((score - low) / span, 0., 1.) ** 2
        result[name] = eligible, weight
    return result


def veto_options(groups, obs, source, features):
    for feature, minimum, floor in product(features, (.09, .14, .20, .28, .38, .52), (0., .06, .15)):
        yield {"source": source, "feature": feature, "minimum": minimum, "anchor_floor": floor}, None
    view = {key: {"features": val["guard"]} for key, val in obs.items()}
    for mixed in (False, True):
        for model, posterior in polarity.source_probes(groups, view, source, U, True, mixed):
            risk = {key: 1. - values for key, values in posterior.items()}
            for feature, minimum, floor in product(features, (.09, .16, .26, .38), (.54, .64, .73, .82)):
                yield {"source": source, "feature": feature, "minimum": minimum, "anchor_floor": 0.,
                       "risk_classifier": model, "risk_floor": floor, "mixed": mixed}, risk


def select_veto(groups, current, obs, challenge, used, source, features):
    baseline = polarity.metrics(groups, current)
    best, selected, output, proof, after = None, None, current, None, baseline
    stats = {"tried": 0, "safe": 0, "positive_development_challenge": 0}
    for policy, risk in veto_options(groups, obs, source, features):
        stats["tried"] += 1
        values = {name: veto(current[name], item["anchor"], obs[name], policy, None if risk is None else risk[name])[0]
                  for name, item in groups.items()}
        next_metrics, safe = polarity.checks(groups, values, baseline, current)
        if not safe:
            continue
        stats["safe"] += 1
        tally, recovered = {}, {}
        for name, item in groups.items():
            labels = item["truth"]
            scenario, weight = challenge[name]
            considered = scenario & ~used[name]
            matched = considered & supported(obs[name], policy, None if risk is None else risk[name])
            recovered[name] = matched
            tally[name] = {"polar_available": int((considered & (labels == source)).sum()),
                           "neutral_available": int((considered & (labels == U)).sum()),
                           "polar_protected": int((matched & (labels == source)).sum()),
                           "neutral_blocked": int((matched & (labels == U)).sum()),
                           "polar_available_weight": float(weight[considered & (labels == source)].sum()),
                           "neutral_available_weight": float(weight[considered & (labels == U)].sum()),
                           "polar_protected_weight": float(weight[matched & (labels == source)].sum()),
                           "neutral_blocked_weight": float(weight[matched & (labels == U)].sum())}
        held = [entry for name, entry in tally.items() if name != "cmma_train"]
        net = sum(entry["polar_protected_weight"] / (2. + entry["polar_available_weight"])
                  - entry["neutral_blocked_weight"] / (2. + entry["neutral_available_weight"]) for entry in held)
        gain = sum(next_metrics[k]["correct"] - baseline[k]["correct"] for k in groups)
        if net <= 0. and gain <= 0:
            continue
        stats["positive_development_challenge"] += int(net > 0.)
        rank = (gain, net, -sum(entry["neutral_blocked"] for entry in held))
        if best is None or rank > best:
            best, selected, output, proof, after = rank, policy, values, (tally, recovered), next_metrics
    if proof is not None:
        tally, recovered = proof
        for key in used:
            used[key] |= recovered[key]
    return selected, output, {"stats": stats, "challenge": proof[0] if proof else None, "before": baseline, "after": after}


def weighted_probe(x, labels, source, importance, c):
    if min(np.bincount(labels, minlength=2)) < 2:
        return None
    # Same-conversation recuts stay in the same source fold and share its weight.
    from sklearn.linear_model import LogisticRegression

    _, index, counts = np.unique(source, return_inverse=True, return_counts=True)
    weights = importance / counts[index]
    center = np.average(x, weights=weights, axis=0)
    std = np.maximum(np.sqrt(np.average((x - center) ** 2, weights=weights, axis=0)), .075)
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=350)
    model.fit((x - center) / std, labels, sample_weight=weights)
    return {"center": center.tolist(), "scale": std.tolist(), "coef": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]), "rows": len(x)}


def training_set(groups, obs, target, supplement, matched, mix):
    matrices, labels, sources, weights = [], [], [], []
    for name in (("cmma_train", "chsims_valid") if mix else ("cmma_train",)):
        item, profile = groups[name], obs[name]
        gold = item["truth"]
        active = item["eligible"] & item["observed_pair"] & (prior.choices(item["anchor"]) == U)
        match = np.isin(item["ids"], supplement["ids"][LABELS[target]][name]) if matched else np.zeros(len(gold), bool)
        if name == "chsims_valid":
            subset = np.isin(item["sources"], sorted(polarity.calibration_groups(item)))
            active &= subset
            match &= subset
        mask = (active | match) & np.isin(gold, (U, target))
        matrices.append(profile["design"][mask])
        labels.append((gold[mask] == target).astype(int))
        sources.append(item["sources"][mask])
        weights.append(1. + 2. * match[mask])
    if matched:
        added = supplement["recut"].get(LABELS[target], {})
        if added:
            matrices.append(added["features"])
            labels.append(added["truth"] == target)
            sources.append(added["sources"])
            weights.append(np.full(len(added["truth"]), 1.5))
    return tuple(np.concatenate(v) for v in (matrices, labels, sources, weights))


def trained_probes(groups, obs, target, supplement, matched, mix):
    x, labels, sources, importance = training_set(groups, obs, target, supplement, matched, mix)
    if len(np.unique(sources)) < 8:
        return
    folds = tuple(GroupKFold(n_splits=4).split(x, groups=sources))
    for c in (.025, .12, .6, 2.):
        model = weighted_probe(x, labels.astype(int), sources, importance, c)
        if model is None:
            continue
        posterior = {key: probe.probe_probability(obs[key]["design"], model) for key in groups}
        for learn, held in folds:
            inner = weighted_probe(x[learn], labels[learn].astype(int), sources[learn], importance[learn], c)
            if inner is None:
                break
            for key in (("cmma_train", "chsims_valid") if mix else ("cmma_train",)):
                subset = np.isin(groups[key]["sources"], np.unique(sources[held]))
                posterior[key][subset] = probe.probe_probability(obs[key]["design"][subset], inner)
        else:
            yield model, posterior, {"c": c, "groups": len(np.unique(sources)), "fit_rows": len(x),
                                     "polar": int(labels.sum()), "neutral": int((~labels.astype(bool)).sum())}


def recover(data, current, obs, rule, probability=None):
    if probability is None:
        probability = probe.probe_probability(obs["design"], rule["classifier"])
    source = data["anchor"]
    target = rule["target"]
    window = obs[rule["evidence"]]
    limit = np.minimum(1., rule["gap"] + rule["widen"] * window)
    accept = (data["eligible"] & data["observed_pair"] & (prior.choices(source) == U)
              & (prior.choices(current) == U) & (source[:, U] - source[:, target] <= limit)
              & (window >= rule["strength"]) & (obs["first_neutral"] >= rule["first_floor"])
              & (obs["neutral_context"] <= rule["counter"]) & (probability >= rule["probability"]))
    return prior.override(current, accept, target, probability), accept


def select_recovery(groups, current, target, supplement, matched):
    views = {key: evidence(item, target) for key, item in groups.items()}
    baseline = polarity.metrics(groups, current)
    best, chosen, after, output = None, None, baseline, current
    counts = {"tried": 0, "grouped_protected": 0, "effective": 0}
    for mixed in (False, True):
        for model, probabilities, fitting in trained_probes(groups, views, target, supplement, matched, mixed):
            for gate, strength, gap, shape, threshold, counter in product(
                    ("late", "either", "backed"), (.12, .24, .40), (.25, .42, .65),
                    ((0., 0.), (.40, .05), (.7, .14)), (.53, .62, .72, .82), (.38, .65)):
                rule = {"target": target, "evidence": gate, "strength": strength, "gap": gap,
                        "widen": shape[0], "first_floor": shape[1], "probability": threshold, "counter": counter,
                        "classifier": model, "mixed": mixed, "matched": matched, "fitting": fitting}
                counts["tried"] += 1
                score = {key: recover(item, current[key], views[key], rule, probabilities[key])
                         for key, item in groups.items()}
                if not any(active.any() for _, active in score.values()):
                    continue
                counts["effective"] += 1
                values = {key: pair[0] for key, pair in score.items()}
                results, safe = polarity.checks(groups, values, baseline, current)
                if not safe:
                    continue
                gain = {k: v["correct"] - baseline[k]["correct"] for k, v in results.items()}
                if sum(gain.values()) <= 0:
                    continue
                counts["grouped_protected"] += 1
                rank = (sum(gain[k] for k in groups if k != "cmma_train"),
                        gain["chsims_valid"], gain["cmma_valid_extra"],
                        sum(results[k]["macro_f1"] for k in groups if k != "cmma_train"), gain["cmma_train"])
                if best is None or rank > best:
                    best, chosen, after, output = rank, rule, results, values
    return chosen, output, {"target": LABELS[target], "tested": counts, "before": baseline, "after": after}


def infer(streams, policy, repair_policy, previous_ordered_policy, previous_polarity_policy):
    scores = polarity.infer(streams, previous_polarity_policy, repair_policy, previous_ordered_policy)
    anchor = temporal.repair.infer(streams, repair_policy)
    data = polarity.prepared(streams, anchor)
    for rule in policy["veto"]:
        scores, _ = veto(scores, anchor, evidence(data, rule["source"]), rule)
    for rule in policy["recovery"]:
        scores, _ = recover(data, scores, evidence(data, rule["target"]), rule)
    return scores


def previous_development(args, repair_policy, order, old):
    groups = polarity.loaded_batches(args, repair_policy)
    source = read_json(args.development)["cohorts"]
    extension = read_json(args.additional_development)["splits"]
    for key, item in groups.items():
        if key == "cmma_valid_extra":
            ids = extension["valid"]["ids"]
        else:
            ids = [row["id"] for row in source[key]["rows"]]
            if key == "cmma_train":
                ids += extension["train"]["ids"]
        if len(ids) != len(item["anchor"]) or list(item["sources"]) != [i.split("/")[0] for i in ids]:
            raise ValueError("Transition development clip order does not match the pinned source records")
        item["ids"] = np.array(ids)
    _, raw = temporal.training_predictions(groups, True, order["model"]["profile"])
    for name, data in groups.items():
        if name != "cmma_train":
            raw[name] = temporal.model_probability(data, order["model"])
    current = {key: temporal.run_policies(item, raw[key], order["routes"]) for key, item in groups.items()}
    for rule in old["policy"]["protect"]:
        assert rule["classifier"] is None
        current = {key: polarity.guard_apply(item, current[key], polarity.observation(item, rule["class"]), rule)[0]
                   for key, item in groups.items()}
    for rule in old["policy"]["recover"]:
        target, chronological = rule["target"], rule["ordered"]
        observe = {key: polarity.observation(data, target, chronological) for key, data in groups.items()}
        match = None
        if rule["classifier"] is not None:
            for family in (True, False):
                for model, scores in polarity.source_probes(groups, observe, U, target, family, rule.get("mixed_calibration", False)):
                    if model == rule["classifier"]:
                        match = scores
                        break
                if match is not None:
                    break
            if match is None:
                raise ValueError("The previous source-folded recovery head cannot be reconstructed")
        current = {key: polarity.recovery_gate(item, current[key], observe[key], polarity.observation(item, U, chronological),
                                               rule, None if match is None else match[key])[0] for key, item in groups.items()}
    measured = polarity.metrics(groups, current)
    if any(v["confusion"] != old["development"]["after"][k]["confusion"] for k, v in measured.items()):
        raise ValueError("The frozen polarity baseline differs on the development data")
    return groups, raw, current


def fit(args):
    from scripts import prepare_cmma_transition_development as preparation

    former, order, repair = map(read_json, (args.previous_polarity_model, args.previous_temporal_model, args.repair_model))
    pinned = {"development_sha256": sha_file(args.development),
              "additional_development_sha256": sha_file(args.additional_development),
              "acoustic_development_sha256": sha_file(args.acoustic_development),
              "visual_development_sha256": sha_file(args.visual_development),
              "repair_model_sha256": sha_file(args.repair_model),
              "previous_temporal_model_sha256": sha_file(args.previous_temporal_model),
              "implementation": sha_file(Path(polarity.__file__))}
    if any(former.get(key) != value for key, value in pinned.items()):
        raise ValueError("The previous polarity policy differs from the requested development ledger")
    order = order["arms"][temporal.ORDERED]["policy"]
    repair_policy = repair["arms"][temporal.repair.REPAIR]["policy"]
    groups, raw, starting = previous_development(args, repair_policy, order, former["arms"][polarity.ARM])
    supplement, support_audit = preparation.load_supplement(args.transition_development, groups, evidence)
    current, vetoes, protected_stats = starting, [], []
    for source in (N, P):
        obs = {name: evidence(item, source) for name, item in groups.items()}
        sets = challenge_signals(groups, raw, order["routes"], source)
        used = {key: np.zeros(len(task[0]), bool) for key, task in sets.items()}
        for modes in (("text_window", "text_local"), ("visual_audio",)):
            selected, current, info = select_veto(groups, current, obs, sets, used, source, modes)
            protected_stats.append({"source": LABELS[source], "families": list(modes), **info})
            if selected:
                vetoes.append(selected)
            print("protect", LABELS[source], modes, info["stats"], selected and {
                k: v for k, v in selected.items() if k != "risk_classifier"}, flush=True)
    arms = {PROTECT: {"policy": {"veto": vetoes, "recovery": []}, "development": {"after": polarity.metrics(groups, current)}}}
    for arm, matched in ((ARM, True), (WITHOUT_MATCH, False)):
        rules, stats, best = [], [], current
        for target in (N, P):
            rule, updated, audit = select_recovery(groups, best, target, supplement, matched)
            if matched and rule is None:
                # Keep a separately validated base-data route if the matched model offers
                # no safe replacement for this direction.
                rule, updated, fallback = select_recovery(groups, best, target, supplement, False)
                audit["base_data_fallback"] = fallback
            best = updated
            stats.append(audit)
            if rule is not None:
                rules.append(rule)
            print(arm, LABELS[target], audit["tested"], rule and {
                k: v for k, v in rule.items() if k != "classifier"}, flush=True)
        arms[arm] = {"policy": {"veto": vetoes, "recovery": rules},
                     "development": {"stages": stats, "after": polarity.metrics(groups, best)}}
    save_json(args.output, {**pinned, "implementation": sha_file(Path(__file__)),
                           "previous_polarity_model_sha256": sha_file(args.previous_polarity_model),
                           "transition_development_sha256": sha_file(args.transition_development),
                           "transition_development": support_audit, "additional_development": former["additional_development"],
                           "previous_development": polarity.metrics(groups, starting), "protection_development": protected_stats,
                           "arms": arms})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "visual-model", "visual-development", "acoustic-development", "repair-model",
                 "previous-temporal-model", "additional-development", "previous-polarity-model", "transition-development", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        torch.set_num_threads(2)
        fit(cli.parse_args())


if __name__ == "__main__":
    main()
