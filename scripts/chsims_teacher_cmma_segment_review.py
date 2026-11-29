"""Separate directional confirmation from local neutral evidence in complete clips."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_trigger_review as trigger
from scripts import chsims_teacher_cmma_review as parent
from scripts.chsims_teacher_cross_source import labels
from scripts.chsims_teacher_data import LABELS


ARM = "cmma_segment_confirmed"
MODEL = "segment-confirmation.json"
SCREEN = "segment-development-screen.json"
JOBS = "local-window-jobs.json"
N, U, P = range(3)
MAX_WHOLE_GAP = .40
DIRECTIONS = ("positive_to_neutral", "neutral_to_negative")


def detect(item, confirmation, evidence_rule):
    kept = trigger.confirmation_keeps(item, confirmation)
    active = parent.selected_scores(item, kept)
    scope = item["scope"]
    risk = trigger.risks(item, evidence_rule)
    p_u = kept & (scope["old"] == P) & (scope["new"] == U)
    u_n = kept & (scope["old"] == U) & (scope["new"] == N)
    whole_gap = active[:, N] - active[:, U]
    unanimous = ((active.argmax(1) == N) & np.isfinite(item["modal"]).all(axis=(1, 2))
                 & (item["modal"].argmax(2) == N).all(1) & (whole_gap <= MAX_WHOLE_GAP))
    return {"baseline": active, "released": item["reference"], "risk": risk,
            "positive_to_neutral": p_u, "neutral_to_negative": u_n, "unanimous": unanimous,
            "gap": whole_gap, "jobs": p_u | u_n | unanimous}


def inspect(blocks, released, predecessor, experts):
    confirmation, prior = predecessor
    item, indices = parent.inference_input(blocks, released, experts, prior)
    return detect(item, confirmation, prior[0]["rule"]), indices


def record(ids, baseline, view, active, report_hash, phase):
    eligible = {ids[i]: j for j, i in enumerate(active)}
    rows = []
    for i, identifier in enumerate(ids):
        if identifier not in eligible:
            rows.append({"id": identifier, "baseline": serial_scores(baseline[i]), "complete": False})
            continue
        pos = eligible[identifier]
        row = {"id": identifier, "baseline": serial_scores(view["baseline"][pos]),
               "released": serial_scores(view["released"][pos]), "complete": True}
        if view["jobs"][pos]:
            row.update({key: bool(view[key][pos]) for key in (*DIRECTIONS, "unanimous")})
            row["gap"] = float(view["gap"][pos])
            row["risk"] = {key: float(view["risk"][key][pos]) for key in trigger.RISK_FIELDS}
        rows.append(row)
    print(phase, "total", len(ids), "active", len(active),
          {key: int(view[key].sum()) for key in (*DIRECTIONS, "unanimous", "jobs")}, flush=True)
    return {"partition": phase, "report_sha256": report_hash, "rows": rows,
            "jobs": [ids[active[pos]] for pos in np.flatnonzero(view["jobs"])]}


def serial_scores(scores):
    return [float(x) if np.isfinite(x) else None for x in scores]


def scan_dataset(dataset, frozen, specialists, model, split):
    report_path = dataset / "report.json"
    report = parent.read_json(report_path)
    if frozen["models"] != report["models"]:
        raise ValueError("Development and released inputs require the same feature identity")
    ids = [row["id"] for row in report["rows"]]
    report["rows"] = [{key: value for key, value in row.items() if key != "truth"} for row in report["rows"]]
    blocks = parent.robust.original_blocks(dataset, report)
    scores, _ = parent.robust.robust_predict(blocks, parent.intensity.FULL, frozen)
    released = parent.supported.infer(blocks, scores["teacher"], specialists)
    view, active = inspect(blocks, released, model, specialists["experts"])
    return record(ids, released, view, active, parent.sha_file(report_path), split)


def scan_chsims(cache, confirmation_path, evidence_path, model):
    confirmation, prior = model
    report_path = cache / "evaluation-valid.json"
    report = parent.read_json(report_path)
    # Development feature archive preserves the exact official order and eligible mask.
    with np.load(confirmation_path.parent / parent.CH_DEV, allow_pickle=False) as archive:
        if archive["evidence_sha256"].item() != parent.sha_file(evidence_path):
            raise ValueError("Held-source CH-SIMS features do not match this teacher")
        eligible = archive["valid/eligible"]
        ids = [row["id"] for row, enabled in zip(report["rows"], eligible, strict=True) if enabled]
        sources = archive["valid/sources"][eligible]
        inputs = [archive[f"valid/{name}"][eligible] for name in ("incumbent", "head", "modalities", "quality", "eligible")]
    if [identifier.split("/")[0] for identifier in ids] != sources.tolist():
        raise ValueError("The held-source records differ from the development report")
    view = detect(parent.case(*inputs, prior[0]["rule"]), confirmation, prior[0]["rule"])
    return record(ids, view["baseline"], view, np.arange(len(ids)), parent.sha_file(report_path), "chsims_valid")


def screen(cache, roots, confirmation_path, evidence_path, output):
    fusion = cache / "missing-evidence/fusion-heads.json"
    model = parent.load_model(confirmation_path, evidence_path, fusion)
    frozen = parent.read_json(fusion)
    specialists = parent.supported.load(cache)
    seen_ids, seen_hashes = set(), set()
    blacklisted = [row for group in parent.EXCLUDED_GROUPS
                   for row in parent.read_json(cache.parent / group / "cohort.json")["rows"]]
    blocked_sources = {row["id"].split("/")[0] for row in blacklisted}
    seen_hashes.update(row["raw_sha256"] for row in blacklisted)
    phases = {"train": set(), "valid": set()}
    audits, datasets = {}, {}
    for root in roots:
        groups, _, _, digest = trigger.source_inputs(root)
        audits[root.name] = digest
        for split, clips in groups.items():
            sources = {identifier.split("/")[0] for identifier in clips}
            if (seen_ids.intersection(clips) or seen_hashes.intersection(clips.values())
                    or blocked_sources & sources or phases["valid" if split == "train" else "train"] & sources):
                raise ValueError("Found a frozen evaluation or cross-partition source in development")
            phases[split].update(sources)
            seen_ids.update(clips)
            seen_hashes.update(clips.values())
            dataset = root / split
            result = scan_dataset(dataset, frozen, specialists, model, f"cmma_{split}")
            if {row["id"] for row in result["rows"]} != set(clips):
                raise ValueError("Raw manifest must match the screened feature rows")
            datasets[f"{root.name}/{split}"] = result
    datasets[cache.name] = scan_chsims(cache, confirmation_path, evidence_path, model)
    parent.save_json(output / SCREEN, {"confirmation_sha256": parent.sha_file(confirmation_path),
                                       "evidence_sha256": parent.sha_file(evidence_path), "audits": audits,
                                       "label_free": True, "datasets": datasets})
    parent.save_json(output / JOBS, {"datasets": [{"path": path, "ids": data["jobs"]}
                                                  for path, data in datasets.items() if data["jobs"]]})


def window_metrics(records):
    pooled, votes, worst, measured, pairs = [], [], [], [], []
    for record_ in records:
        vectors, weights = [], []
        for row in record_.get("windows", ()) if record_ else ():
            scores = row.get("scores")
            modalities = set(row.get("used_modalities", ()))
            if not scores or len(modalities) < 2 or row["duration"] < .5:
                continue
            vector = np.array([scores[key] for key in LABELS], dtype=float)
            quality = max(float(row.get(key, 0.) or 0.) for key in ("text_quality", "audio_quality", "visual_quality"))
            if np.isfinite(vector).all() and np.all(vector >= 0.) and vector.sum() > 0. and quality >= .08:
                vectors.append(vector / vector.sum())
                weights.append(row["duration"] * min(quality, 1.))
        measured.append(len(vectors))
        if len(vectors) < 2:
            pooled.append([np.nan] * 3)
            votes.append(0)
            worst.append(np.inf)
            pairs.append([[np.nan] * 3, [np.nan] * 3])
            continue
        if len(vectors) != 2:
            raise ValueError("The local evidence protocol expects two non-overlapping windows")
        array = np.stack(vectors)
        pairs.append(array)
        pooled.append(np.average(array, weights=weights, axis=0))
        votes.append(int((array.argmax(1) == U).sum()))
        worst.append(float((array[:, N] - array[:, U]).max()))
    return {"scores": np.asarray(pooled).reshape(-1, len(LABELS)), "votes": np.asarray(votes),
            "opposition": np.asarray(worst), "measured": np.asarray(measured),
            "pairs": np.asarray(pairs).reshape(-1, 2, len(LABELS))}


def direction_action(current, view, direction, policy):
    if policy is None:
        return current, np.zeros(len(current), dtype=bool)
    changed = view[direction] & trigger.veto(view["risk"], policy)
    return np.where(changed[:, None], view["released"], current), changed


def local_action(current, view, local, policy):
    if policy is None:
        return current, np.zeros(len(current), dtype=bool)
    if "classifier" in policy:
        probabilities = local.get("probes", {}).get(str(policy["penalty"]))
        if probabilities is None:
            probabilities = probe_probability(probe_design(view, local), policy["classifier"])
        changed = (view["unanimous"] & (current.argmax(1) == N) & (local["measured"] >= 2)
                   & (view["gap"] <= policy["whole_gap"]) & (probabilities >= policy["threshold"]))
        if policy.get("min_softening") is not None:
            windows_gap = local["scores"][:, N] - local["scores"][:, U]
            changed &= view["gap"] - windows_gap >= policy["min_softening"]
        proposed = current.copy()
        if changed.any():
            selected = current[changed]
            equalized = selected[:, [N, P]] / selected[:, [N, P]].sum(1, keepdims=True)
            proposed[np.ix_(changed, [N, P])] = equalized * (1. - probabilities[changed, None])
            proposed[changed, U] = probabilities[changed]
        return proposed, changed
    raw = local["scores"]
    weight = policy.get("neutral_weight", 1.)
    scale = np.array([1., weight, 1.])
    proposed = raw * scale
    proposed /= proposed.sum(1, keepdims=True)
    pair = local["pairs"] * scale
    pair /= pair.sum(2, keepdims=True)
    votes = (pair.argmax(2) == U).sum(1)
    opposition = (pair[:, :, N] - pair[:, :, U]).max(1)
    # A reweighted local head still needs an observed neutral component in both halves.
    evidence = (local["pairs"][:, :, U] >= .14).all(1) if weight > 1. else np.ones(len(raw), dtype=bool)
    changed = (view["unanimous"] & (current.argmax(1) == N) & (view["gap"] <= policy["whole_gap"])
               & (local["measured"] >= 2) & evidence & (votes >= policy["min_votes"])
               & (opposition <= policy["max_opposition"])
               & (proposed.argmax(1) == U) & (proposed[:, U] - proposed[:, N] >= policy["neutral_margin"]))
    return np.where(changed[:, None], proposed, current), changed


def read_development(cache, scan, windows):
    by_path = {item["path"]: {row["id"]: row for row in item["rows"]} for item in windows["datasets"]}
    groups = {"cmma_train": [], "cmma_valid": [], "chsims_valid": []}
    for path, data in scan["datasets"].items():
        dataset = cache.parent / path
        report_file = dataset / ("evaluation-valid.json" if data["partition"] == "chsims_valid" else "report.json")
        if parent.sha_file(report_file) != data["report_sha256"]:
            raise ValueError("The development annotations must join the exact label-free screen")
        gold = {row["id"]: row["truth"]["full"] for row in parent.read_json(report_file)["rows"]}
        local = by_path.get(path, {})
        for identifier in data["jobs"]:
            if identifier not in local or local[identifier]["media_sha256"] != parent.sha_file(
                    dataset / "media" / f"{identifier}.npz"):
                raise ValueError(f"Incomplete or stale development window {path}/{identifier}")
        groups[data["partition"]].extend({**row, "truth": LABELS.index(gold[row["id"]]),
                                          "window": local.get(row["id"])} for row in data["rows"])
    return {name: {"truth": np.array([row["truth"] for row in rows]),
                   "sources": np.array([row["id"].split("/")[0] for row in rows]),
                   "prior": np.array([row["baseline"] for row in rows], dtype=float),
                   "view": {**{key: np.array([row.get(key, False) for row in rows]) for key in (*DIRECTIONS, "unanimous")},
                            "gap": np.array([row.get("gap", np.inf) for row in rows]),
                            "released": np.array([row.get("released", row["baseline"]) for row in rows], dtype=float),
                            "risk": {key: np.array([row.get("risk", {}).get(key, 0.) for row in rows])
                                     for key in trigger.RISK_FIELDS}},
                   "local": window_metrics([row["window"] for row in rows])}
            for name, rows in groups.items()}


def measure(item, scores, changed=None):
    truth, sources = item["truth"], item["sources"]
    result = parent.metrics(truth, scores)
    result["recall_hits"] = np.diag(result["confusion"]).tolist()
    result["source_accuracy"] = parent.intensity.source_score(truth, scores, sources)
    result["changed"] = int(changed.sum()) if changed is not None else 0
    return result


def choose(groups, current, candidates, action, validation_first=False):
    baseline = {name: measure(item, current[name]) for name, item in groups.items()}
    best, picked, after = (), None, baseline
    diagnostics = {"screened": 0, "cmma_validation_gains": 0, "safe_gains": 0, "held_validation_gains": 0}
    for policy in candidates:
        diagnostics["screened"] += 1
        selected = {name: action(current[name], item, policy) for name, item in groups.items()}
        results = {name: measure(item, *selected[name]) for name, item in groups.items()}
        improvement = results["cmma_valid"]["correct"] - baseline["cmma_valid"]["correct"]
        if improvement <= 0:
            continue
        diagnostics["cmma_validation_gains"] += 1
        holds = {name: parent.protects(result, baseline[name]) for name, result in results.items()}
        strict = all(holds.values())
        diagnostics["safe_gains"] += int(strict)
        held = holds["cmma_valid"] and holds["chsims_valid"]
        diagnostics["held_validation_gains"] += int(held)
        if not strict and not (validation_first and held):
            continue
        rank = (strict, improvement, results["cmma_valid"]["macro_f1"] - baseline["cmma_valid"]["macro_f1"],
                results["cmma_train"]["correct"] - baseline["cmma_train"]["correct"],
                -results["cmma_valid"]["changed"], policy.get("min_softening") or 0.)
        if rank > best:
            best, picked, after = rank, policy, results
    if picked is not None:
        current = {name: action(current[name], item, picked)[0] for name, item in groups.items()}
    diagnostics["selected_strict_training_protection"] = bool(best and best[0])
    return picked, current, {"before": baseline, "after": after, "selection": diagnostics}


def window_options():
    for gap, votes, opposition, margin, weight in product(
            (.16, .28, MAX_WHOLE_GAP), (1, 2), (.03, .10), (0., .03, .07), (1., 1.5, 2., 2.5)):
        yield {"whole_gap": gap, "min_votes": votes, "max_opposition": opposition,
               "neutral_margin": margin, "neutral_weight": weight}


def probe_design(view, local):
    pairs = local["pairs"]
    signed = pairs[:, :, P] - pairs[:, :, N]
    average = local["scores"]
    return np.column_stack((view["gap"], average[:, U], average[:, N] - average[:, U],
                            np.max(pairs[:, :, N] - pairs[:, :, U], axis=1),
                            np.abs(signed[:, 0] - signed[:, 1]), np.max(pairs[:, :, U], axis=1)))


def fit_probe(x, target, sources, penalty):
    if min(np.bincount(target, minlength=2)) < 2:
        return None
    _, groups, counts = np.unique(sources, return_inverse=True, return_counts=True)
    importance = 1. / counts[groups]
    center = np.average(x, weights=importance, axis=0)
    scale = np.maximum(np.sqrt(np.average((x - center) ** 2, weights=importance, axis=0)), .075)
    model = LogisticRegression(C=penalty, class_weight="balanced", max_iter=300)
    model.fit((x - center) / scale, target, sample_weight=importance)
    return {"center": center.tolist(), "scale": scale.tolist(), "coef": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]), "rows": len(x)}


def probe_probability(x, classifier):
    valid = np.isfinite(x).all(1)
    scores = np.full(len(x), np.nan)
    normalized = (x[valid] - classifier["center"]) / classifier["scale"]
    scores[valid] = expit(normalized @ np.asarray(classifier["coef"]) + classifier["intercept"])
    return scores


def probe_options(groups):
    training = groups["cmma_train"]
    designs = {name: probe_design(item["view"], item["local"]) for name, item in groups.items()}
    active = np.flatnonzero(training["view"]["unanimous"] & (training["local"]["measured"] >= 2))
    sources = training["sources"][active]
    if len(np.unique(sources)) < 8:
        return
    for item in groups.values():
        item["local"]["probes"] = {}
    truth = (training["truth"][active] == U).astype(int)
    splits = tuple(GroupKFold(n_splits=3).split(active, groups=sources))
    for penalty in (.15, .6):
        model = fit_probe(designs["cmma_train"][active], truth, sources, penalty)
        if model is None:
            continue
        cross_fitted = np.full(len(training["truth"]), np.nan)
        for train, held in splits:
            local = fit_probe(designs["cmma_train"][active[train]], truth[train], sources[train], penalty)
            if local is not None:
                cross_fitted[active[held]] = probe_probability(designs["cmma_train"][active[held]], local)
        if not np.isfinite(cross_fitted[active]).all():
            continue
        for name, item in groups.items():
            item["local"]["probes"][str(penalty)] = (cross_fitted if name == "cmma_train"
                                                   else probe_probability(designs[name], model))
        for threshold, gap, softening in product(
                (.55, .65, .75, .85), (.16, .28, MAX_WHOLE_GAP), (None, 0., .04, .08)):
            yield {"classifier": model, "penalty": penalty, "threshold": threshold,
                   "whole_gap": gap, "min_softening": softening}


def fit(cache, confirmation_path, evidence_path, output, window_path):
    scan_path = output / SCREEN
    scan, windows = (parent.read_json(path) for path in (scan_path, window_path))
    if (not scan["label_free"] or scan["confirmation_sha256"] != parent.sha_file(confirmation_path)
            or scan["evidence_sha256"] != parent.sha_file(evidence_path)):
        raise ValueError("Direction and temporal rules require a locked development screen")
    if (windows["jobs_sha256"] != parent.sha_file(output / JOBS)
            or windows["frozen_policy_sha256"] is not None):
        raise ValueError("Window evidence must come from the locked development jobs")
    groups = read_development(cache, scan, windows)
    current = {name: item["prior"] for name, item in groups.items()}
    chosen, stats = {}, {}
    options = [rule for rule in trigger.options() if rule["transition"] == "all"]
    for direction in DIRECTIONS:
        def action(scores, item, policy):
            return direction_action(scores, item["view"], direction, policy)
        chosen[direction], current, stats[direction] = choose(groups, current, options, action)
    chosen["temporal_neutral"], current, stats["temporal_neutral"] = choose(
        groups, current, (*window_options(), *probe_options(groups)), lambda scores, item, policy:
        local_action(scores, item["view"], item["local"], policy), validation_first=True)
    coverage = {name: {**{key: int(item["view"][key].sum()) for key in (*DIRECTIONS, "unanimous")},
                       "two_usable_windows": int((item["local"]["measured"] >= 2).sum()),
                       "rows": len(item["truth"])} for name, item in groups.items()}
    directional = {}
    for name, item in groups.items():
        previous, original = item["prior"].argmax(1), item["view"]["released"].argmax(1)
        effect = (previous == item["truth"]).astype(int) - (original == item["truth"]).astype(int)
        directional[name] = {}
        for rule in DIRECTIONS:
            audited = effect[item["view"][rule]]
            directional[name][rule] = {"helpful": int((audited == 1).sum()),
                                       "harmful": int((audited == -1).sum()),
                                       "both_wrong": int((audited == 0).sum())}
    result = {"rules": chosen, "development": stats, "coverage": coverage, "audits": scan["audits"],
              "direction_effects": directional,
              "released_commit": trigger.RELEASE, "scan_sha256": parent.sha_file(scan_path),
              "windows_sha256": parent.sha_file(window_path), "jobs_sha256": windows["jobs_sha256"],
              "metadata_sha256": parent.read_json(
                  confirmation_path)["metadata_sha256"], "implementation": parent.sha_file(Path(__file__)),
              "confirmation_sha256": parent.sha_file(confirmation_path), "evidence_sha256": parent.sha_file(evidence_path),
              "window_protocol": windows["protocol"]}
    parent.save_json(output / MODEL, result)
    print(chosen, coverage, flush=True)
    for phase, info in stats.items():
        print(phase, info["selection"], {k: (v["correct"], v["changed"]) for k, v in info["after"].items()}, flush=True)


def load_model(path, confirmation_path, evidence_path, frozen_path):
    config = parent.read_json(path)
    if (config["implementation"] != parent.sha_file(Path(__file__))
            or config["confirmation_sha256"] != parent.sha_file(confirmation_path)
            or config["evidence_sha256"] != parent.sha_file(evidence_path)):
        raise ValueError("Segment confirmation does not match its frozen implementation or predecessor")
    return config, parent.load_model(confirmation_path, evidence_path, frozen_path)


def needed(view, config):
    policy = config["rules"]["temporal_neutral"]
    return (view["unanimous"] & (view["gap"] <= policy["whole_gap"])) if policy else np.zeros(len(view["gap"]), bool)


def infer_complete(blocks, released, model, experts, ids, windows):
    config, predecessor = model
    view, active = inspect(blocks, released, predecessor, experts)
    current = view["baseline"].copy()
    for direction in DIRECTIONS:
        current, _ = direction_action(current, view, direction, config["rules"][direction])
    scope = needed(view, config)
    if scope.any():
        if any(ids[i] not in windows for i in active[scope]):
            raise ValueError("The frozen run requires local windows for every temporal review candidate")
        local = window_metrics([windows.get(ids[i]) if use else None for i, use in zip(active, scope, strict=True)])
        current, _ = local_action(current, view, local, config["rules"]["temporal_neutral"])
    scores = released.copy()
    scores[active] = current
    return {ARM: scores}, active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--dev", type=Path, nargs="+", required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-windows", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        if args.fit_windows:
            fit(args.cache, args.confirmation, args.evidence, args.output, args.fit_windows)
        else:
            screen(args.cache, args.dev, args.confirmation, args.evidence, args.output)


if __name__ == "__main__":
    main()
