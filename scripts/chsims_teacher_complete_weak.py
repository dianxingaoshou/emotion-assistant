"""Fit a complete-input teacher whose strength loss and routing target weak evidence."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_complete_intensity as baseline
from scripts import chsims_teacher_robustness as robust
from scripts.benchmark_chsims_teacher import save_json
from scripts.chsims_omni_model_comparison import matrix, predict
from scripts.chsims_teacher_data import LABELS, sha_file
from scripts.chsims_teacher_supervision import normalize_fit


ARMS = ("weak_classification", "weak_intensity")
NEUTRAL = LABELS.index("neutral")
WEAK_HUMAN_SCORE = .2
REGULARIZATION = .002
AUXILIARY = (0., .75, 2.5)
MODEL_NAME = "complete-weak.npz"


def weak_loss(flat, design, truth, intensity, importance, auxiliary):
    coef = flat.reshape(design.shape[1] + 1, len(LABELS))
    logits = design @ coef[:-1] + coef[-1]
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    probs = np.exp(log_probs)
    rows = np.arange(len(truth))
    losses = -log_probs[rows, truth]
    residual = probs.copy()
    residual[rows, truth] -= 1.
    if auxiliary:
        weak = np.abs(intensity) <= WEAK_HUMAN_SCORE
        estimate = baseline.strength(probs[weak])
        error = estimate - intensity[weak]
        slope = np.clip(error, -.25, .25)
        losses[weak] += auxiliary * (slope * error - .5 * slope ** 2)
        residual[weak] += (auxiliary * slope)[:, None] * probs[weak] * (
            np.array([-1., 0., 1.]) - estimate[:, None])
    residual *= importance[:, None]
    gradient = np.vstack((design.T @ residual + REGULARIZATION * coef[:-1], residual.sum(0)))
    loss = importance @ losses + .5 * REGULARIZATION * np.square(coef[:-1]).sum()
    return float(loss), gradient.ravel()


def coefficients(design, truth, intensity, sources, auxiliary, initial=None):
    if not auxiliary:
        return baseline.fit_coefficients(design, truth, intensity, sources, REGULARIZATION, 0.)
    weights = robust.sample_weights(truth, sources, np.arange(len(truth)))
    center = np.average(design, axis=0, weights=weights)
    start = initial.copy()
    start[-1] += center @ start[:-1]
    result = minimize(weak_loss, start.ravel(), jac=True, method="L-BFGS-B",
                      args=(design - center, truth, intensity, weights / weights.sum(), auxiliary),
                      options={"maxiter": 600, "ftol": 1e-9, "gtol": 1e-5})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Weak-strength head did not converge at {auxiliary}: {result.message}")
    coef = result.x.reshape(start.shape)
    coef[-1] -= center @ coef[:-1]
    return coef


def describe(reference, proposal, modalities):
    old, new = reference.argmax(1), proposal.argmax(1)
    rows = np.arange(len(old))
    new_support = np.take_along_axis(modalities, new[:, None, None], axis=2)[:, :, 0]
    old_support = np.take_along_axis(modalities, old[:, None, None], axis=2)[:, :, 0]
    experts = modalities.argmax(2)
    difference = new_support - old_support
    old_gap = reference[rows, old] - reference[rows, new]
    valid = (np.isfinite(reference).all(1) & np.isfinite(proposal).all(1)
             & np.isfinite(modalities).all(axis=(1, 2)))
    # Preserve corroborated polarity and allow changes only across a neutral boundary.
    protected = (old != NEUTRAL) & (
        (((experts == old[:, None]) & (difference <= -.04)).sum(1) >= 2)
        | (((experts == old[:, None]) & (difference <= -.24)).any(1) & (old_gap >= .10)))
    return {"eligible": valid & (old != new) & ((old == NEUTRAL) | (new == NEUTRAL)) & ~protected,
            "old": old, "new": new, "gap": old_gap, "strength": abs(baseline.strength(reference)),
            "lead": proposal[rows, new] - proposal[rows, old],
            "votes": ((experts == new[:, None]) & (difference > 0.)).sum(1)}


def accepted(scope, rule):
    if rule is None:
        return np.zeros(len(scope["eligible"]), dtype=bool)
    return (scope["eligible"] & (scope["gap"] <= rule["max_gap"]) &
            (scope["strength"] <= rule["max_strength"]) & (scope["lead"] >= rule["min_lead"]) &
            (scope["votes"] >= rule["min_votes"]))


def candidates():
    for share, limit, gap, lead, votes in product(
            (.50, .75, 1.), (.18, .30, .45), (.08, .16, .26), (0., .04, .09), (1, 2)):
        yield {"share": share, "max_strength": limit, "max_gap": gap, "min_lead": lead, "min_votes": votes}


def materialize(case, change):
    return np.where(change[:, None], case["offered"], case["incumbent"])


def bundle(item, head, share):
    incumbent = item["incumbent"]
    offered = baseline.blend(incumbent, head, share)
    detail = describe(incumbent, offered, item["modalities"])
    detail["eligible"] &= item["eligible"]
    return {"incumbent": incumbent, "offered": offered, "detail": detail}


def count_outcomes(item, probabilities, change):
    result = baseline.summarize(item, probabilities)
    weak = item["eligible"] & (abs(item["strength"]) <= WEAK_HUMAN_SCORE)
    prediction = probabilities.argmax(1)
    result["weak_n"] = int(weak.sum())
    result["weak_correct"] = int((prediction[weak] == item["truth"][weak]).sum())
    result["changed"] = int(change.sum())
    result["recall_hits"] = np.diag(result["confusion"]).tolist()
    return result


def choose(data, predictions):
    before = {split: count_outcomes(item, item["incumbent"], np.zeros(len(item["truth"]), dtype=bool))
              for split, item in data.items()}
    best = (0., 0., 0)
    selected, selected_aux, selected_outcomes = None, AUXILIARY[-1], before
    seen = 0
    passed = 0
    for aux in AUXILIARY[1:]:
        scoped = {share: {split: bundle(item, predictions[aux][split], share) for split, item in data.items()}
                  for share in (.50, .75, 1.)}
        for rule in candidates():
            seen += 1
            scope = scoped[rule["share"]]
            changes = {split: accepted(values["detail"], rule) for split, values in scope.items()}
            if not changes["valid"].any():
                continue
            results = {split: count_outcomes(item, materialize(scope[split], changes[split]), changes[split])
                       for split, item in data.items()}
            if any(not preserves(results[split], before[split]) for split in baseline.SPLITS):
                continue
            if results["valid"]["correct"] <= before["valid"]["correct"]:
                continue
            passed += 1
            rank = tuple(
                .45 * (results[split]["accuracy"] - before[split]["accuracy"])
                + .35 * (results[split]["macro_f1"] - before[split]["macro_f1"])
                + .20 * (results[split]["source_accuracy"] - before[split]["source_accuracy"])
                for split in ("valid", "train"))
            full_rank = (*rank, -results["valid"]["changed"])
            if full_rank > best:
                best, selected, selected_aux, selected_outcomes = full_rank, rule, aux, results
    matched_stats = {}
    for split, item in data.items():
        matched = bundle(item, predictions[0.][split], 1. if selected is None else selected["share"])
        change = accepted(matched["detail"], selected)
        matched_stats[split] = count_outcomes(item, materialize(matched, change), change)
    return selected, selected_aux, {
        "source_purged_incumbent": before, "weak_classification": matched_stats, "weak_intensity": selected_outcomes,
        "selection": {"screened": seen, "passed_development_guards": passed}}


def preserves(candidate, incumbent):
    return (candidate["correct"] >= incumbent["correct"]
            and candidate["macro_f1"] >= incumbent["macro_f1"] - 1e-12
            and candidate["source_accuracy"] >= incumbent["source_accuracy"] - 1e-12
            and candidate["weak_correct"] >= incumbent["weak_correct"]
            and np.all(np.asarray(candidate["recall_hits"]) >= incumbent["recall_hits"]))


def fit_on(train, features, selected, auxiliaries):
    scales = normalize_fit(train["blocks"], features, selected)
    x, _ = matrix(train["blocks"], scales, selected, None)
    target = (train["truth"][selected], train["strength"][selected], train["sources"][selected])
    control = coefficients(x, *target, 0.)
    weights = {aux: coefficients(x, *target, aux, control) for aux in auxiliaries if aux}
    return scales, {0.: control, **weights}


def crossfit(data, features):
    train = data["train"]
    combined = np.concatenate([data[split]["sources"] for split in baseline.SPLITS])
    output = {aux: {split: item["incumbent"].copy() for split, item in data.items()} for aux in AUXILIARY}
    for fold, (_, held) in enumerate(GroupKFold(n_splits=4).split(combined, groups=combined), 1):
        held_sources = np.unique(combined[held])
        indices = np.flatnonzero(train["eligible"] & ~np.isin(train["sources"], held_sources))
        scales, models = fit_on(train, features, indices, AUXILIARY)
        for split, item in data.items():
            selected = np.flatnonzero(item["eligible"] & np.isin(item["sources"], held_sources))
            design, _ = matrix(item["blocks"], scales, selected, None)
            for aux, weights in models.items():
                output[aux][split][selected] = softmax(design @ weights[:-1] + weights[-1], axis=1)
        print(f"Source fold {fold}/4 complete", flush=True)
    return output


def fit(cache, meta, output):
    original = cache / "missing-evidence/fusion-heads.json"
    frozen = json.loads(original.read_text("utf8"))
    splits = {phase: sha_file(cache / f"evaluation-{phase}.json") for phase in baseline.SPLITS}
    if frozen["splits"] != splits or frozen["metadata"] != sha_file(meta):
        raise ValueError("Expected the published teacher's development feature extraction and labels")
    features = frozen["heads"][str(baseline.FULL)]["heads"]["teacher"]["features"]
    data = baseline.development(cache, meta)
    rule, aux, results = choose(data, crossfit(data, features))
    train = data["train"]
    scales, weights = fit_on(train, features, np.flatnonzero(train["eligible"]), (0., aux))
    config = {"released_commit": baseline.RELEASE, "features": features, "rule": rule,
              "settings": {"penalty": REGULARIZATION, "auxiliary": aux, "human_weak_at_most": WEAK_HUMAN_SCORE},
              "implementation": sha_file(Path(__file__)), "frozen_fusion_sha256": sha_file(original),
              "development_hashes": splits, "metadata_sha256": sha_file(meta), "development": results,
              "development_counts": {split: {"rows": len(item["truth"]), "complete": int(item["eligible"].sum()),
                                             "sources": len(np.unique(item["sources"]))}
                                     for split, item in data.items()}}
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / MODEL_NAME, config=json.dumps(config), weak_classification=weights[0.],
                        weak_intensity=weights[aux], **{name + "_scale": np.stack(values)
                                                       for name, values in scales.items()})
    save_json(output / "development.json", config)
    print(rule, results["selection"],
          {arm: [(split, values["correct"], values["recall_hits"], values["weak_correct"])
                 for split, values in statistics.items()] for arm, statistics in results.items()
           if arm != "selection"}, flush=True)


def load_model(path, frozen_path):
    with np.load(path, allow_pickle=False) as asset:
        config = json.loads(asset["config"].item())
        if (config["released_commit"] != baseline.RELEASE or config["frozen_fusion_sha256"] != sha_file(frozen_path)
                or config["implementation"] != sha_file(Path(__file__))):
            raise ValueError("The weak-input policy must match the frozen teacher and implementation")
        scales = {name: tuple(asset[name + "_scale"]) for name in config["features"]}
        return config, scales, {arm: asset[arm] for arm in ARMS}


def infer_complete(blocks, released, model, experts):
    config, scales, weights = model
    indices = np.flatnonzero(robust.observed_mask(blocks) == baseline.FULL)
    result = {arm: released.copy() for arm in ARMS}
    rule = config["rule"]
    if rule is None or not len(indices):
        return result, indices
    selected = {name: values[indices] for name, values in blocks.items()}
    modalities = np.stack([predict(experts[name], selected, None) for name in baseline.MODALITIES], axis=1)
    design, _ = matrix(selected, scales, np.arange(len(indices)), None)
    for arm, coefficients_ in weights.items():
        proposal = baseline.blend(released[indices], baseline.probabilities(design, coefficients_), rule["share"])
        change = accepted(describe(released[indices], proposal, modalities), rule)
        result[arm][indices[change]] = proposal[change]
    return result, indices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        fit(arguments.cache, arguments.meta, arguments.output)
