"""Train a source-disjoint review of disputed neutral predictions."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_segment_review as segment
from scripts import prepare_chsims_teacher_desktop_visual_development as prepared
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS


N, U, P = range(3)
ARM = "cmma_desktop_neutral_review"
NO_DESKTOP = "cmma_neutral_without_desktop"
DESKTOP_ONLY = "cmma_neutral_desktop_only"
MODES = {ARM: "combined", NO_DESKTOP: "teacher", DESKTOP_ONLY: "desktop"}
PHASES = ("cmma_train", "cmma_valid", "chsims_valid")


def adapt(data, visual_config):
    modal, visual = data["modal"], data["visual"]
    reference = data["reference"]
    previous = choices(reference)
    requested = np.zeros(len(reference), dtype=bool)
    if visual_config["rule"] is not None:
        requested |= (previous == N) & (reference[:, N] - reference[:, U] <= visual_config["rule"]["whole_gap"])
    if visual_config["positive_rule"] is not None:
        requested |= (previous == U) & (reference[:, U] - reference[:, P] <= visual_config["positive_rule"]["gap"])
    requested &= data["eligible"]
    return {**data, "whole": np.column_stack((data["reference"], modal[:, :, N] - modal[:, :, U], modal[:, :, U])),
            "local": np.where(requested[:, None], visual["pooled"], np.nan),
            "local_features": np.where(requested[:, None], visual["features"], np.nan),
            "repeat": np.where(requested, visual["repeat_negative"], np.nan),
            "coverage": np.where(requested, visual["coverage"], 0.),
            "old_class": choices(data["prior"]), "base_class": choices(data["base"])}


def choices(scores):
    return np.where(np.isfinite(scores).all(1), np.nan_to_num(scores).argmax(1), -1)


def features(item, mode):
    pieces = [item["prior"]]
    if mode != "desktop":
        local = item["local_features"]
        pieces.extend((item["reference"], item["whole"][:, 3:], np.nan_to_num(local),
                       np.isfinite(local[:, 0]), np.nan_to_num(item["coverage"])))
    if mode != "teacher":
        pieces.extend((np.nan_to_num(item["base"]), np.isfinite(item["base"][:, 0]),
                       np.nan_to_num(item["base_quality"]), np.nan_to_num(item["base_coverage"]),
                       np.nan_to_num(item["base_cues"].reshape(-1, 6)), item["base_cue_valid"],
                       np.nan_to_num(item["base_cue_quality"])))
    return np.column_stack(pieces)


def in_scope(item, target, mode):
    old = item["old_class"]
    if target == U:
        active = (old == N) | (old == P)
    else:
        active = old == U
    active &= item["eligible"]
    if mode == "desktop":
        active &= item["base_class"] == target
    elif mode == "teacher":
        active &= np.isfinite(item["whole"]).all(1)
    else:
        active &= np.isfinite(item["whole"]).all(1) & np.isfinite(item["base"]).all(1)
    return active


def evidence_gate(item, target, policy):
    old, base = item["old_class"], item["base_class"]
    selected = in_scope(item, target, policy["mode"])
    gap = item["prior"].max(1) - item["prior"][:, target]
    selected &= gap <= policy["max_gap"]
    modal_gaps = item["whole"][:, 3:6]
    repeated = np.nan_to_num(item["repeat"], nan=-np.inf) >= policy["negative_margin"]
    whole_support = (modal_gaps >= policy["negative_margin"]).sum(1) >= 2
    if target == U:
        if policy["guard"] == "local":
            selected &= (old != N) | ~(repeated & (item["coverage"] >= .25))
        elif policy["guard"] == "whole_local":
            selected &= (old != N) | ~(whole_support & repeated & (item["coverage"] >= .25))
        elif policy["guard"] == "either":
            selected &= (old != N) | ~(whole_support | (repeated & (item["coverage"] >= .25)))
        if policy["desktop_agreement"]:
            selected &= base == U
    else:
        if policy["guard"] == "previous":
            selected &= choices(item["reference"]) == target
        elif policy["guard"] == "corroborated":
            whole_margin = item["modal"][:, :, target] - item["modal"][:, :, U]
            whole = (whole_margin >= policy["negative_margin"]).sum(1) >= 2
            window = (item["local"][:, target] - item["local"][:, U] >= policy["negative_margin"])
            selected &= whole | (window & (item["coverage"] >= .25))
        if policy["desktop_agreement"]:
            selected &= base == target
    return selected


def override(prior, selected, target, probability):
    result = prior.copy()
    if selected.any():
        other = [index for index in range(3) if index != target]
        remaining = prior[selected][:, other]
        denominator = remaining.sum(1, keepdims=True)
        distribution = np.divide(remaining, denominator, out=np.full_like(remaining, .5),
                                 where=denominator > 0.)
        result[np.ix_(selected, other)] = (1. - probability[selected, None]) * distribution
        result[selected, target] = probability[selected]
    return result


def action(item, current, policy, probability=None):
    if policy is None:
        return current, np.zeros(len(current), dtype=bool)
    target = policy["target"]
    if probability is None:
        probability = segment.probe_probability(features(item, policy["mode"]), policy["classifier"])
    unchanged = choices(current) == item["old_class"]
    selected = unchanged & evidence_gate(item, target, policy) & (probability >= policy["threshold"])
    return override(current, selected, target, probability), selected


def infer(item, policies):
    current = item["prior"]
    for policy in policies:
        current, _ = action(item, current, policy)
    return current


def guard_options(mode, target):
    desktop_options = (False, True) if mode == "combined" else (False,)
    if mode == "desktop":
        guards = (("none", 0.),)
    elif target == U:
        guards = (("none", 0.), *((key, margin) for key in ("local", "whole_local", "either")
                                 for margin in (.20, .35, .50)))
    else:
        guards = (("none", 0.), ("previous", 0.),
                  *(("corroborated", value) for value in (.10, .25, .40)))
    for (guard, margin), agreement in product(guards, desktop_options):
        yield {"guard": guard, "negative_margin": margin, "desktop_agreement": agreement}


def trained_probabilities(groups, mode, target):
    data = groups["cmma_train"]
    design = {key: features(item, mode) for key, item in groups.items()}
    active = np.flatnonzero(in_scope(data, target, mode))
    sources = data["sources"][active]
    gold = (data["truth"][active] == target).astype(int)
    if len(np.unique(sources)) < 8:
        return
    matrix = design["cmma_train"]
    splits = tuple(GroupKFold(n_splits=4).split(active, groups=sources))
    for c in (.025, .1, .4, 1.6):
        full = segment.fit_probe(matrix[active], gold, sources, c)
        if full is None:
            continue
        out = np.full(len(matrix), np.nan)
        for train, valid in splits:
            fold = segment.fit_probe(matrix[active[train]], gold[train], sources[train], c)
            if fold is not None:
                out[active[valid]] = segment.probe_probability(matrix[active[valid]], fold)
        if not np.isfinite(out[active]).all():
            continue
        scores = {key: out if key == "cmma_train" else segment.probe_probability(m, full)
                  for key, m in design.items()}
        yield c, full, scores


def compact(item, result, changed=None, mask=None):
    truth = item["truth"]
    predicted = choices(result)
    source, source_counts = item["source_index"], item["source_count"]
    if mask is not None:
        truth, predicted = truth[mask], predicted[mask]
        _, source, source_counts = np.unique(item["sources"][mask], return_inverse=True, return_counts=True)
    matrix = np.bincount(4 * truth + np.where(predicted < 0, 3, predicted), minlength=12).reshape(3, 4)
    hits = matrix[:, :3].diagonal()
    support = matrix.sum(1) + matrix[:, :3].sum(0)
    f1 = np.divide(2 * hits, support, out=np.zeros(3, dtype=float), where=support > 0)
    right = (predicted == truth)
    return {"correct": int(right.sum()), "n": len(truth), "macro_f1": float(f1.mean()),
            "recall_hits": hits.tolist(), "recall_total": matrix.sum(1).tolist(), "confusion": matrix.tolist(),
            "source_accuracy": float(np.mean(np.bincount(source, weights=right) / source_counts)),
            "changed": int((changed if mask is None else changed[mask]).sum()) if changed is not None else 0}


def protects(new, old):
    return (new["correct"] >= old["correct"] and new["macro_f1"] >= old["macro_f1"] - 1e-12
            and all(a >= b for a, b in zip(new["recall_hits"], old["recall_hits"], strict=True)))


def tune(groups, current, mode, target):
    before = {key: compact(item, current[key]) for key, item in groups.items()}
    ch = groups["chsims_valid"]
    novel = ~ch["base_seen_source"]
    before_novel = compact(ch, current["chsims_valid"], mask=novel)
    final_novel = before_novel
    counts = {"tested": 0, "cmma_target_gain": 0, "heldout_protected": 0, "all_development_protected": 0}
    chosen, chosen_scores, final, best = None, current, before, None
    for c, model, probabilities in trained_probabilities(groups, mode, target):
        for gate in guard_options(mode, target):
            for gap, threshold in product((.15, .30, .50, .75, 1.), (.51, .55, .60, .67, .75, .84, .92)):
                policy = {**gate, "mode": mode, "target": target, "max_gap": gap,
                          "threshold": threshold, "c": c, "classifier": model}
                counts["tested"] += 1
                selected = {key: action(value, current[key], policy, probabilities[key])
                            for key, value in groups.items()}
                if not any(change.any() for _, change in selected.values()):
                    continue
                after = {key: compact(groups[key], *value) for key, value in selected.items()}
                cmma, train = (after[key] for key in ("cmma_valid", "cmma_train"))
                gain = cmma["recall_hits"][target] - before["cmma_valid"]["recall_hits"][target]
                oof_gain = train["recall_hits"][target] - before["cmma_train"]["recall_hits"][target]
                if gain > 0:
                    counts["cmma_target_gain"] += 1
                novel_after = compact(groups["chsims_valid"], *selected["chsims_valid"], mask=novel)
                novel_gain = novel_after["recall_hits"][target] - before_novel["recall_hits"][target]
                if (max(gain, novel_gain, oof_gain) <= 0 or not protects(novel_after, before_novel)
                        or not all(protects(after[key], before[key]) for key in PHASES[1:])):
                    continue
                counts["heldout_protected"] += 1
                strict = protects(train, before["cmma_train"])
                counts["all_development_protected"] += int(strict)
                if not strict:
                    continue
                rank = (gain, novel_gain, cmma["source_accuracy"] - before["cmma_valid"]["source_accuracy"],
                        cmma["macro_f1"] - before["cmma_valid"]["macro_f1"], train["correct"] - before["cmma_train"]["correct"],
                        -cmma["changed"] - after["chsims_valid"]["changed"])
                if best is None or rank > best:
                    best, chosen, chosen_scores, final = rank, policy, {key: value[0] for key, value in selected.items()}, after
                    final_novel = novel_after
    return chosen, chosen_scores, {"target": LABELS[target], "tested": counts, "before": before, "after": final,
                                  "desktop_source_disjoint": {"before": before_novel, "after": final_novel}}


def load_development(path, prior_model):
    payload = read_json(path)
    if (payload["visual_policy_sha256"] != sha_file(prior_model)
            or payload["desktop_model_sha256"] != sha_file(prepared.ASSET)
            or set(payload["cohorts"]) != set(PHASES)):
        raise ValueError("Expected CMMA train, CMMA validation and CH-SIMS source-held validation only")
    groups = {}
    all_cmma = set()
    visual = read_json(prior_model)
    for phase, value in prepared.load_development(path).items():
        groups[phase] = item = adapt(value, visual)
        sources, item["source_index"], item["source_count"] = np.unique(
            item["sources"], return_inverse=True, return_counts=True)
        if phase != "chsims_valid":
            if set(sources) & all_cmma:
                raise ValueError("CMMA source overlap between training and validation")
            all_cmma.update(sources)
        if not np.isin(item["truth"], (N, U, P)).all():
            raise ValueError("Unexpected development truth labels")
        if len(item["truth"]) != prepared.EXPECTED[phase]:
            raise ValueError("Development dataset membership differs from the source audit")
    if groups["chsims_valid"]["base_seen_source"].all():
        raise ValueError("No CH-SIMS validation sources are held out from the frozen desktop prior")
    return groups


def fit(development, prior_model, output):
    groups = load_development(development, prior_model)
    arms = {}
    for arm, mode in MODES.items():
        current = {key: item["prior"] for key, item in groups.items()}
        policies, decisions = [], []
        for target in (N, U, P):
            policy, current, result = tune(groups, current, mode, target)
            if policy is not None:
                policies.append(policy)
            decisions.append(result)
        arms[arm] = {"policies": policies, "development": decisions}
        print(arm, [(item["target"], item["tested"], [v["correct"] for v in item["after"].values()])
                    for item in decisions], flush=True)
    save_json(output, {"development_sha256": sha_file(development), "prior_model_sha256": sha_file(prior_model),
                       "implementation": sha_file(Path(__file__)),
                       "preparation_sha256": sha_file(Path(prepared.__file__)), "arms": arms})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "prior-model", "output"):
        cli.add_argument("--" + key, required=True, type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        fit(args.development, args.prior_model, args.output)


if __name__ == "__main__":
    main()
