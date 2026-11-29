"""Select a source-held-out complete-input review that weighs support and opposition."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import chsims_teacher_complete_weak as weak
from scripts import chsims_teacher_robustness as robust
from scripts.benchmark_chsims_teacher import save_json
from scripts.chsims_omni_model_comparison import matrix, predict
from scripts.chsims_teacher_data import LABELS, sha_file


ARM = "evidence_intensity"
MODEL_NAME = "complete-evidence.npz"
PROPOSALS = tuple(product(("equal", "quality"), (0., .45, .8, 1.), (0., .25, .5)))


def expertise_weights(quality, mode):
    if mode == "equal":
        return np.full((len(quality), 3), 1 / 3)
    observed = quality[:, 6:].astype(bool).reshape(-1, 2, 3).all(2)
    estimates = np.clip(quality[:, :6], 0., 1.).reshape(-1, 2, 3)
    reliability = estimates[:, :, 0] * estimates[:, :, 1] * (1. - .5 * estimates[:, :, 2])
    reliability = np.where(observed, .35 + .65 * reliability, .35)
    combined = np.column_stack((np.full(len(quality), .55), reliability))
    return combined / combined.sum(1, keepdims=True)


def proposal(reference, head, experts, weights, modal_share, anchor_share):
    pooled = np.einsum("nmc,nm->nc", experts, weights)
    companion = intensity.blend(head, pooled, modal_share)
    return intensity.blend(companion, reference, anchor_share)


def describe(reference, offered, specialists, weights):
    old, new = reference.argmax(1), offered.argmax(1)
    i = np.arange(len(old))
    for_new = np.take_along_axis(specialists, new[:, None, None], axis=2)[:, :, 0]
    for_old = np.take_along_axis(specialists, old[:, None, None], axis=2)[:, :, 0]
    difference = for_new - for_old
    backing = weights * np.maximum(difference, 0.)
    objection = weights * np.maximum(-difference, 0.)
    eligible = (np.isfinite(reference).all(1) & np.isfinite(offered).all(1)
                & np.isfinite(specialists).all(axis=(1, 2)) & (old != new))
    return {"eligible": eligible, "old": old, "new": new, "gap": reference[i, old] - reference[i, new],
            "lead": offered[i, new] - np.partition(offered, -2, axis=1)[:, -2],
            "support": backing.sum(1), "opposition": objection.sum(1), "strongest_opposition": objection.max(1),
            "direct_polarity": (old != weak.NEUTRAL) & (new != weak.NEUTRAL)}


def accepted(scope, rule):
    if rule is None:
        return np.zeros(len(scope["eligible"]), dtype=bool)
    direct = scope["direct_polarity"]
    net = scope["support"] - rule["opposition_multiplier"] * scope["opposition"]
    accepted = (scope["eligible"] & (scope["gap"] <= rule["max_gap"]) & (scope["lead"] >= rule["min_lead"])
                & (scope["support"] >= .07) & (net >= rule["min_net"])
                & (scope["strongest_opposition"] <= rule["max_objection"]))
    direct_confirmed = ((scope["gap"] <= .10) & (net >= rule["min_net"] + .07)
                        & (scope["strongest_opposition"] <= .085))
    return accepted & (~direct | (rule["allow_direct"] & direct_confirmed))


def make_rule(quality, modal_share, anchor_share, gap, lead, net, objection, multiplier, direct):
    return {"quality": quality, "modal_share": modal_share, "anchor_share": anchor_share,
            "max_gap": gap, "min_lead": lead, "min_net": net, "max_objection": objection,
            "opposition_multiplier": multiplier, "allow_direct": direct}


def bundle(item, head, mode, modal_share, anchor_share):
    reference = item["incumbent"]
    specialists = item["modalities"]
    weights = expertise_weights(item["quality"], mode)
    offered = proposal(reference, head, specialists, weights, modal_share, anchor_share)
    scope = describe(reference, offered, specialists, weights)
    scope["eligible"] &= item["eligible"]
    return {"incumbent": reference, "offered": offered, "detail": scope}


def recall_preserved(item, scope, selected):
    truth = item["truth"][selected]
    before = scope["old"][selected] == truth
    after = scope["new"][selected] == truth
    delta = np.bincount(truth, weights=after.astype(int) - before, minlength=len(LABELS))
    return bool(np.all(delta >= 0))


def score(item, case, selected):
    return weak.count_outcomes(item, weak.materialize(case, selected), selected)


def choose(data, heads, old):
    stages = intensity.SPLITS
    before = {}
    prior = {}
    for split, item in data.items():
        before[split] = weak.count_outcomes(item, item["incumbent"], np.zeros(len(item["truth"]), dtype=bool))
        previous = weak.bundle(item, heads[split], old["share"] if old is not None else 1.)
        prior[split] = score(item, previous, weak.accepted(previous["detail"], old))
    best_rank, selected, after = (), None, before
    n_seen = n_passed = n_beats_weak = 0
    for mode, modal_share, anchor_share in PROPOSALS:
        cases = {split: bundle(data[split], heads[split], mode, modal_share, anchor_share) for split in stages}
        for gates in product((.10, .18, .28), (.02, .05), (.025, .055, .095), (.075, .135, .2),
                             (1.3, 1.8), (False, True)):
            rule = make_rule(mode, modal_share, anchor_share, *gates)
            n_seen += 1
            changes = {split: accepted(case["detail"], rule) for split, case in cases.items()}
            if not changes["valid"].any():
                continue
            if not all(recall_preserved(data[s], cases[s]["detail"], changes[s]) for s in stages):
                continue
            scores = {split: score(data[split], cases[split], changes[split]) for split in stages}
            if not all(weak.preserves(scores[s], before[s]) for s in stages):
                continue
            if scores["valid"]["correct"] <= before["valid"]["correct"]:
                continue
            n_passed += 1
            maintains_prior = all(weak.preserves(scores[s], prior[s]) for s in stages)
            n_beats_weak += int(maintains_prior)
            gain = tuple(.45 * (scores[s]["accuracy"] - before[s]["accuracy"])
                         + .35 * (scores[s]["macro_f1"] - before[s]["macro_f1"])
                         + .20 * (scores[s]["source_accuracy"] - before[s]["source_accuracy"])
                         for s in ("valid", "train"))
            rank = (maintains_prior, *gain, -scores["valid"]["changed"], -int(rule["allow_direct"]))
            if rank > best_rank:
                best_rank, selected, after = rank, rule, scores
    return selected, {"source_purged_incumbent": before, "weak_intensity": prior, ARM: after,
                      "selection": {"screened": n_seen, "passed_development_guards": n_passed,
                                    "also_preserved_previous_dev": n_beats_weak}}


def held_source_heads(data, features, aux):
    train = data["train"]
    combined = np.concatenate([data[split]["sources"] for split in intensity.SPLITS])
    result = {split: item["incumbent"].copy() for split, item in data.items()}
    for fold, (_, held) in enumerate(GroupKFold(n_splits=4).split(combined, groups=combined), 1):
        held_sources = np.unique(combined[held])
        training = np.flatnonzero(train["eligible"] & ~np.isin(train["sources"], held_sources))
        scales, weights = weak.fit_on(train, features, training, (0., aux))
        for split, item in data.items():
            selected = np.flatnonzero(item["eligible"] & np.isin(item["sources"], held_sources))
            design, _ = matrix(item["blocks"], scales, selected, None)
            result[split][selected] = intensity.probabilities(design, weights[aux])
        print(f"Source fold {fold}/4 complete", flush=True)
    return result


def fit(cache, meta, prior_model, output):
    original = cache / "missing-evidence/fusion-heads.json"
    base, scales, weights = weak.load_model(prior_model, original)
    hashes = {split: sha_file(cache / f"evaluation-{split}.json") for split in intensity.SPLITS}
    if hashes != base["development_hashes"] or sha_file(meta) != base["metadata_sha256"]:
        raise ValueError("The prior weak head must match the frozen source development evidence")
    data = intensity.development(cache, meta)
    heads = held_source_heads(data, base["features"], base["settings"]["auxiliary"])
    rule, stats = choose(data, heads, base["rule"])
    config = {"released_commit": intensity.RELEASE, "features": base["features"], "rule": rule,
              "settings": {**base["settings"], "review": "modality_support_and_opposition"},
              "implementation": sha_file(Path(__file__)), "weak_model_sha256": sha_file(prior_model),
              "frozen_fusion_sha256": sha_file(original), "metadata_sha256": sha_file(meta),
              "development_hashes": hashes, "development_counts": base["development_counts"], "development": stats}
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / MODEL_NAME, config=json.dumps(config), weights=weights["weak_intensity"],
                        **{name + "_scale": np.stack(values) for name, values in scales.items()})
    save_json(output / "development.json", config)
    print(rule, stats["selection"],
          {arm: {split: (result["correct"], result["recall_hits"], result["weak_correct"], result["changed"])
                 for split, result in phases.items()} for arm, phases in stats.items()
           if arm != "selection"}, flush=True)


def load_model(path, frozen_path):
    with np.load(path, allow_pickle=False) as asset:
        config = json.loads(asset["config"].item())
        if (config["released_commit"] != intensity.RELEASE or config["frozen_fusion_sha256"] != sha_file(frozen_path)
                or config["implementation"] != sha_file(Path(__file__))):
            raise ValueError("Evidence review does not match the frozen implementation")
        scales = {name: tuple(asset[name + "_scale"]) for name in config["features"]}
        return config, scales, asset["weights"]


def infer_complete(blocks, released, model, experts):
    config, scales, weights = model
    indices = np.flatnonzero(robust.observed_mask(blocks) == intensity.FULL)
    output = released.copy()
    rule = config["rule"]
    if rule is None or not len(indices):
        return {ARM: output}, indices
    values = {name: feature[indices] for name, feature in blocks.items()}
    specialists = np.stack([predict(experts[name], values, None) for name in intensity.MODALITIES], axis=1)
    design, _ = matrix(values, scales, np.arange(len(indices)), None)
    proposed = intensity.probabilities(design, weights)
    item = {"incumbent": released[indices], "modalities": specialists,
            "quality": intensity.quality(values), "eligible": np.ones(len(indices), dtype=bool)}
    reviewed = bundle(item, proposed, rule["quality"], rule["modal_share"], rule["anchor_share"])
    change = accepted(reviewed["detail"], rule)
    output[indices[change]] = reviewed["offered"][change]
    return {ARM: output}, indices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--weak-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        fit(args.cache, args.meta, args.weak_model, args.output)
