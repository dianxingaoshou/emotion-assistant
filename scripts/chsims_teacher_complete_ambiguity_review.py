"""Experimental complete-input review over frozen, source-held classifier scores."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from scripts.chsims_teacher_cross_source import metrics
from scripts.chsims_teacher_source_calibration import source_weights


LABELS = ("negative", "neutral", "positive")
STAGES = ("train", "valid")
PRECISION_TOLERANCE = .015


def observe(block):
    scores = np.asarray(block["scores"], dtype=float)
    modalities = np.asarray(block["modalities"], dtype=float)
    quality = np.asarray(block.get("quality", np.empty((len(scores), 0))), dtype=float)
    if scores.shape != (len(scores), 3) or modalities.shape != (len(scores), 3, 3):
        raise ValueError("Expected clip and text, audio, and visual posteriors in N/U/P order")
    if quality.ndim != 2 or len(quality) != len(scores):
        raise ValueError("Expected one quality vector per clip")
    all_scores = np.concatenate((scores[:, None], modalities), axis=1)
    eligible = (np.isfinite(all_scores).all(axis=(1, 2)) & (all_scores >= 0).all(axis=(1, 2))
                & np.isclose(all_scores.sum(axis=2), 1., atol=1e-4).all(axis=1))
    safe = np.where(np.isfinite(all_scores), all_scores, 1. / 3)
    logs = np.log(np.clip(safe, 1e-8, 1.))
    contrasts = logs[:, :, [0, 2]] - logs[:, :, 1:2]
    experts = safe[:, 1:]
    votes = (experts.argmax(axis=2)[:, :, None] == np.arange(3)).sum(axis=1)
    design = np.column_stack((contrasts.reshape(len(scores), 8), experts.mean(axis=1) - safe[:, 0],
                              np.ptp(experts, axis=1), votes, np.where(np.isfinite(quality), quality, 0.),
                              np.isfinite(quality)))
    return {"scores": scores, "eligible": eligible, "design": design, "votes": votes}


def _development(block):
    item = observe(block)
    target = np.asarray(block["truth"])
    if target.dtype.kind in "OUS":
        target = np.asarray([LABELS.index(label) for label in target])
    sources = np.asarray(block["source"], dtype=str)
    if (target.shape != (len(item["scores"]),) or not len(target) or sources.shape != target.shape
            or not np.isin(target, np.arange(3)).all() or not (sources != "").all()):
        raise ValueError("Expected a human N/U/P label and original source for each development clip")
    return {**item, "truth": target.astype(int), "source": sources}


def _folds(blocks, records):
    sources = np.concatenate([records[p]["source"] for p in STAGES])
    count = min(4, len(np.unique(sources)))
    if count < 2:
        raise ValueError("Ambiguity review needs at least two development sources")
    if all("fold" not in block for block in blocks):
        return [np.unique(sources[part]) for _, part in GroupKFold(count).split(sources, groups=sources)]
    if any("fold" not in block for block in blocks):
        raise ValueError("Fold identifiers are required for both development splits")
    per_phase = [np.asarray(block["fold"], dtype=str) for block in blocks]
    if any(x.shape != records[p]["source"].shape or not (x != "").all() for p, x in zip(STAGES, per_phase)):
        raise ValueError("Expected one source fold identifier per development clip")
    groups = np.concatenate(per_phase)
    mappings = {}
    for source, group in zip(sources, groups, strict=True):
        if mappings.setdefault(source, group) != group:
            raise ValueError("A source cannot appear in multiple development folds")
    held = [np.unique(sources[groups == group]) for group in np.unique(groups)]
    if len(held) < 2:
        raise ValueError("Expected at least two distinct source folds")
    return held


def _fit_head(record, training, strength):
    selected = training & record["eligible"]
    design, truth = record["design"][selected], record["truth"][selected]
    if len(np.unique(truth)) < 3:
        return None
    center = design.mean(axis=0)
    scale = np.maximum(design.std(axis=0), .075)
    weights = source_weights(record["source"][selected]) * len(truth)
    model = LogisticRegression(C=strength, max_iter=300)
    model.fit((design - center) / scale, truth, sample_weight=weights)
    return {"center": center.tolist(), "scale": scale.tolist(), "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist()}


def _predict(design, head):
    x = (design - head["center"]) / head["scale"]
    return softmax(x @ np.asarray(head["coef"]).T + head["intercept"], axis=1)


def _held_scores(records, folds, strength):
    estimates = {phase: np.full_like(item["scores"], np.nan) for phase, item in records.items()}
    for held in folds:
        head = _fit_head(records["train"], ~np.isin(records["train"]["source"], held), strength)
        if head is None:
            return None
        for phase, item in records.items():
            selected = np.isin(item["source"], held)
            estimates[phase][selected] = _predict(item["design"][selected], head)
    if any(not np.isfinite(values).all() for values in estimates.values()):
        raise ValueError("Some sources did not receive a held-source review estimate")
    return estimates


def _propose(item, estimates, share):
    old = np.where(np.isfinite(item["scores"]), item["scores"], 1. / 3)
    logits = (1. - share) * np.log(np.clip(old, 1e-8, 1.)) + share * np.log(np.clip(estimates, 1e-8, 1.))
    scores = softmax(logits, axis=1)
    prior, target = old.argmax(axis=1), scores.argmax(axis=1)
    i = np.arange(len(old))
    return {"scores": scores, "changed": item["eligible"] & (prior != target),
            "gap": old[i, prior] - old[i, target], "lead": scores[i, target] - scores[i, prior],
            "votes": item["votes"][i, target]}


def _apply(item, offer, rule):
    accepted = (offer["changed"] & (offer["gap"] <= rule["max_pair_gap"])
                & (offer["lead"] >= rule["min_proposal_lead"]) & (offer["votes"] >= rule["min_votes"]))
    return np.where(accepted[:, None], offer["scores"], item["scores"])


def _measure(item, scores, weights):
    measured = metrics(item["truth"], scores)
    confusion = np.asarray(measured["confusion"])
    correct = np.diag(confusion)
    assigned = confusion[:, :3].sum(axis=0)
    precision = np.divide(correct, assigned, out=np.zeros(3), where=assigned > 0)
    matched = np.isfinite(scores[:, 0]) & (scores.argmax(axis=1) == item["truth"])
    return {**measured, "recall_hits": correct.tolist(), "precision": precision.tolist(),
            "source_balanced_accuracy": float(weights @ matched)}


def _violations(before, after):
    guards = {"accuracy": after["correct"] >= before["correct"],
              "macro_f1": after["macro_f1"] >= before["macro_f1"] - 1e-12,
              "source_balanced_accuracy": (
                  after["source_balanced_accuracy"] >= before["source_balanced_accuracy"] - 1e-12),
              "class_recall": np.all(np.asarray(after["recall_hits"]) >= before["recall_hits"]),
              "class_precision": np.all(
                  np.asarray(after["precision"]) >= np.asarray(before["precision"]) - PRECISION_TOLERANCE)}
    return [metric for metric, passed in guards.items() if not passed]


def fit(train_blocks, valid_blocks, *, published=None):
    """Fit using training labels and select from held-source development predictions.

    The caller supplies upstream out-of-fold predictions. Optional fold arrays
    align the reviewer with the upstream held groups. The published argument
    may map each phase to its aligned prior-release scores for reporting.

    Treat standard upstream OOF as development screening. A strictly isolated
    stacked evaluation rebuilds the upstream heads and reviewer training
    predictions inside each outer source fold.
    """
    records = {"train": _development(train_blocks), "valid": _development(valid_blocks)}
    if records["train"]["design"].shape[1] != records["valid"]["design"].shape[1]:
        raise ValueError("The two development phases have different quality features")
    folds = _folds((train_blocks, valid_blocks), records)
    weights = {p: source_weights(item["source"]) for p, item in records.items()}
    before = {p: _measure(item, item["scores"], weights[p]) for p, item in records.items()}
    policy = {"rule": None, "before": before, "after": before, "protocol": {
        "folds": len(folds), "precision_tolerance": PRECISION_TOLERANCE,
        "head_features": records["train"]["design"].shape[1],
        "development_rows": {p: len(item["truth"]) for p, item in records.items()},
        "development_sources": {p: len(np.unique(item["source"])) for p, item in records.items()}}}
    if published is not None:
        policy["published"] = {}
        for p, item in records.items():
            scores = np.asarray(published[p], dtype=float)
            if scores.shape != item["scores"].shape:
                raise ValueError("Published scores must align with both development splits")
            policy["published"][p] = _measure(item, scores, weights[p])
    rank, attempted, safe_count = None, 0, 0
    failures = {p: Counter() for p in STAGES}
    for strength in (.03, .15, .60):
        estimates = _held_scores(records, folds, strength)
        if estimates is None:
            continue
        for share in (.30, .60, 1.):
            offered = {p: _propose(records[p], estimates[p], share) for p in STAGES}
            for gap, lead, votes in product((.12, .25, .45), (.025, .065, .125), (1, 2)):
                attempted += 1
                rule = {"strength": strength, "share": share, "max_pair_gap": gap,
                        "min_proposal_lead": lead, "min_votes": votes}
                after = {p: _measure(records[p], _apply(records[p], offered[p], rule), weights[p]) for p in STAGES}
                violated = {p: _violations(before[p], after[p]) for p in STAGES}
                for p in STAGES:
                    failures[p].update(violated[p])
                if any(violated.values()):
                    continue
                safe_count += 1
                val = after["valid"]
                if val["correct"] <= before["valid"]["correct"] or val["macro_f1"] <= before["valid"]["macro_f1"] + 1e-12:
                    continue
                utility = (val["source_balanced_accuracy"], val["macro_f1"], val["correct"], after["train"]["correct"], -share)
                if rank is None or utility > rank:
                    policy.update(rule=rule, after=after)
                    rank = utility
    if policy["rule"] is not None:
        train = records["train"]
        policy["head"] = _fit_head(train, np.ones(len(train["truth"]), dtype=bool), policy["rule"]["strength"])
    policy["protocol"].update(grid_attempted=attempted, grid_preserving=safe_count,
                              failed_guards={p: dict(counts) for p, counts in failures.items()})
    return policy


def infer(block, policy):
    """Return the incumbent scores on missing evidence or in the absence of a selected rule."""
    if policy["rule"] is None:
        return np.asarray(block["scores"], dtype=float)
    item = observe(block)
    if item["design"].shape[1] != policy["protocol"]["head_features"]:
        raise ValueError("Inference quality features do not match the trained reviewer")
    estimates = _predict(item["design"], policy["head"])
    return _apply(item, _propose(item, estimates, policy["rule"]["share"]), policy["rule"])
