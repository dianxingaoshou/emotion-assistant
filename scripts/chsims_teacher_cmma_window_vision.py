"""Fit a source-held neutral review with genuine visual window features."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_segment_review as segment
from scripts.chsims_teacher_data import LABELS


ARM = "cmma_visual_segment_confirmed"
MODEL = "visual-confirmation.json"
SCREEN = "visual-development-screen.json"
JOBS = "development-visual-jobs.json"
MAX_WHOLE_GAP = .55
MAX_POSITIVE_GAP = .40
N, U, P = range(3)
parent = segment.parent


def whole_view(item, confirmation):
    baseline = parent.selected_scores(item, segment.trigger.confirmation_keeps(item, confirmation))
    modal = item["modal"]
    gap = baseline[:, N] - baseline[:, U]
    feature = np.column_stack((baseline, modal[:, :, N] - modal[:, :, U], modal[:, :, U]))
    scope = ((baseline.argmax(1) == N) & (gap <= MAX_WHOLE_GAP)
             & np.isfinite(feature).all(1) & item["eligible"])
    positive_gap = baseline[:, U] - baseline[:, P]
    positive_scope = ((baseline.argmax(1) == U) & (positive_gap <= MAX_POSITIVE_GAP)
                      & np.isfinite(feature).all(1) & item["eligible"])
    return {"baseline": baseline, "gap": gap, "whole": feature, "scope": scope,
            "positive_gap": positive_gap, "positive_scope": positive_scope}


def inspect(blocks, released, predecessor, experts):
    confirmation, prior = predecessor
    item, indices = parent.inference_input(blocks, released, experts, prior)
    return whole_view(item, confirmation), indices


def screened_rows(ids, base, view, active):
    base = base.copy()
    base[active] = view["baseline"]
    positions = {ids[i]: j for j, i in enumerate(active) if view["scope"][j] or view["positive_scope"][j]}
    rows = []
    for identifier, probability in zip(ids, base, strict=True):
        row = {"id": identifier, "baseline": segment.serial_scores(probability)}
        if identifier in positions:
            pos = positions[identifier]
            row["whole"] = view["whole"][pos].tolist()
            row["gap"] = float(view["gap"][pos])
            row["scope"] = bool(view["scope"][pos])
            row["positive_gap"] = float(view["positive_gap"][pos])
            row["positive_scope"] = bool(view["positive_scope"][pos])
        rows.append(row)
    return rows, list(positions)


def screen(cache, source_screen, confirmation_path, evidence_path, output):
    prior_screen = parent.read_json(source_screen)
    if (not prior_screen["label_free"] or prior_screen["confirmation_sha256"] != parent.sha_file(confirmation_path)
            or prior_screen["evidence_sha256"] != parent.sha_file(evidence_path)):
        raise ValueError("The prior development source audit must match the frozen models")
    fusion = cache / "missing-evidence/fusion-heads.json"
    confirmation, prior = parent.load_model(confirmation_path, evidence_path, fusion)
    frozen, experts = parent.read_json(fusion), parent.supported.load(cache)
    datasets = {}
    for path, existing in prior_screen["datasets"].items():
        dataset = cache.parent / path
        official = existing["partition"] == "chsims_valid"
        report_path = dataset / ("evaluation-valid.json" if official else "report.json")
        if parent.sha_file(report_path) != existing["report_sha256"]:
            raise ValueError("Screening requires the audited source-disjoint partitions")
        if not official and parent.sha_file(dataset.parent / "feature-audit.json") != prior_screen["audits"][dataset.parent.name]:
            raise ValueError("CMMA development features differ from their provenance audit")
        report = parent.read_json(report_path)
        if report["models"] != frozen["models"]:
            raise ValueError("Development and evaluation must share the frozen feature models")
        if official:
            archive_path = confirmation_path.parent / parent.CH_DEV
            if parent.sha_file(archive_path) != confirmation["chsims_development_sha256"]:
                raise ValueError("CH-SIMS source-held feature archive changed")
            with np.load(archive_path, allow_pickle=False) as archive:
                available = archive["valid/eligible"]
                ids = [row["id"] for row, enabled in zip(report["rows"], available, strict=True) if enabled]
                inputs = [archive[f"valid/{name}"][available]
                          for name in ("incumbent", "head", "modalities", "quality", "eligible")]
            item = parent.case(*inputs, prior[0]["rule"])
            view, active, base = whole_view(item, confirmation), np.arange(len(ids)), item["reference"]
        else:
            ids = [row["id"] for row in report["rows"]]
            report["rows"] = [{key: val for key, val in row.items() if key != "truth"} for row in report["rows"]]
            blocks = parent.robust.original_blocks(dataset, report)
            scores, _ = parent.robust.robust_predict(blocks, parent.intensity.FULL, frozen)
            base = parent.supported.infer(blocks, scores["teacher"], experts)
            view, active = inspect(blocks, base, (confirmation, prior), experts["experts"])
        if ids != [row["id"] for row in existing["rows"]]:
            raise ValueError("The new visual window screen must preserve original development IDs")
        rows, jobs = screened_rows(ids, base, view, active)
        datasets[path] = {"partition": existing["partition"], "report_sha256": existing["report_sha256"],
                          "rows": rows, "jobs": jobs}
        print(path, "complete-history", len(ids), "window_jobs", len(jobs), flush=True)
    parent.save_json(output / SCREEN, {"datasets": datasets, "source_screen_sha256": parent.sha_file(source_screen),
                                       "confirmation_sha256": parent.sha_file(confirmation_path),
                                       "evidence_sha256": parent.sha_file(evidence_path), "label_free": True})
    parent.save_json(output / JOBS, {"datasets": [{"path": path, "ids": data["jobs"]}
                                                  for path, data in datasets.items() if data["jobs"]]})


def visual_properties(records, whole):
    features, supported, coverage, softening, means, positive_votes, repeat_negative = [], [], [], [], [], [], []
    for record, base in zip(records, whole, strict=True):
        pairs, quality = [], []
        for window in record.get("windows", ()) if record is not None else ():
            scores = window.get("scores")
            cover = float(window.get("coverage") or 0.)
            if not scores or window.get("usable_frames", 0) < 1 or cover < .20:
                continue
            vector = np.array([scores[key] for key in LABELS], dtype=float)
            if np.isfinite(vector).all() and np.all(vector >= 0.) and vector.sum() > 0.:
                pairs.append(vector / vector.sum())
                quality.append(cover)
        if len(pairs) != 2 or not np.isfinite(base).all():
            features.append([np.nan] * 6)
            supported.append(False)
            coverage.append(0.)
            softening.append(np.nan)
            means.append([np.nan] * 3)
            positive_votes.append(0)
            repeat_negative.append(np.nan)
            continue
        local = np.stack(pairs)
        mean = np.average(local, axis=0, weights=quality)
        margin = local[:, N] - local[:, U]
        weaken = base[5] - (mean[N] - mean[U])
        features.append([mean[U], mean[N] - mean[U], local[:, U].min(),
                         margin.max(), np.ptp(local[:, P] - local[:, N]), weaken])
        supported.append(True)
        coverage.append(min(quality))
        softening.append(weaken)
        means.append(mean)
        positive_votes.append(int((local.argmax(1) == P).sum()))
        repeat_negative.append(min(base[5], margin.min()))
    return {"features": np.asarray(features).reshape(-1, 6), "available": np.asarray(supported, bool),
            "coverage": np.asarray(coverage), "softening": np.asarray(softening),
            "pooled": np.asarray(means).reshape(-1, 3), "positive_votes": np.asarray(positive_votes),
            "repeat_negative": np.asarray(repeat_negative)}


def read_development(cache, scan, receipt):
    windows = {row["path"]: {item["id"]: item for item in row["rows"]} for row in receipt["datasets"]}
    cohorts = {"cmma_train": [], "cmma_valid": [], "chsims_valid": []}
    for path, data in scan["datasets"].items():
        official = data["partition"] == "chsims_valid"
        dataset = cache.parent / path
        path_ = dataset / ("evaluation-valid.json" if official else "report.json")
        if parent.sha_file(path_) != data["report_sha256"]:
            raise ValueError("Annotations must join the exact original label-free screen")
        gold = {row["id"]: LABELS.index(row["truth"]["full"]) for row in parent.read_json(path_)["rows"]}
        local = windows.get(path, {})
        for identifier in data["jobs"]:
            media = dataset / "media" / f"{identifier}.npz"
            if identifier not in local or local[identifier]["media_sha256"] != parent.sha_file(media):
                raise ValueError(f"Incorrect visual window sample or prepared input in {path}/{identifier}")
        cohorts[data["partition"]].extend({**row, "truth": gold[row["id"]], "vision": local.get(row["id"])}
                                          for row in data["rows"])
    result = {}
    for key, rows in cohorts.items():
        whole = np.array([row.get("whole", [np.nan] * 9) for row in rows])
        result[key] = {"truth": np.array([row["truth"] for row in rows]),
                       "sources": np.array([row["id"].split("/")[0] for row in rows]),
                       "prior": np.array([row["baseline"] for row in rows], dtype=float),
                       "view": {"gap": np.array([row.get("gap", np.inf) for row in rows]),
                                "scope": np.array([row.get("scope", False) for row in rows]), "whole": whole,
                                "positive_gap": np.array([row.get("positive_gap", np.inf) for row in rows]),
                                "positive_scope": np.array([row.get("positive_scope", False) for row in rows])},
                       "visual": visual_properties([row["vision"] for row in rows], whole)}
    return result


def action(prior, view, visual, policy, probability):
    candidate = (view["scope"] & visual["available"] & (view["gap"] <= policy["whole_gap"])
                 & (visual["coverage"] >= policy["min_coverage"]) & (probability >= policy["threshold"]))
    if policy.get("softening") is not None:
        candidate &= visual["softening"] >= policy["softening"]
    if policy.get("protect_negative") is not None:
        candidate &= visual["repeat_negative"] < policy["protect_negative"]
    result = prior.copy()
    if candidate.any():
        selected = prior[candidate][:, [N, P]]
        result[np.ix_(candidate, [N, P])] = (1. - probability[candidate, None]) * selected / selected.sum(1, keepdims=True)
        result[candidate, U] = probability[candidate]
    return result, candidate


def positive_action(prior, view, visual, rule, probability=None):
    if not rule:
        return prior, np.zeros(len(prior), dtype=bool)
    local = visual["pooled"]
    if "classifier" in rule:
        keep = (view["positive_scope"] & visual["available"] & (view["positive_gap"] <= rule["gap"])
                & (visual["coverage"] >= .25) & (local[:, P] >= .20) & (probability >= rule["threshold"]))
        result = prior.copy()
        if keep.any():
            rest = prior[keep][:, [N, U]]
            result[np.ix_(keep, [N, U])] = (1. - probability[keep, None]) * rest / rest.sum(1, keepdims=True)
            result[keep, P] = probability[keep]
        return result, keep
    mixed = prior * (1. - rule["share"]) + local * rule["share"]
    valid = (view["positive_scope"] & visual["available"] & (view["positive_gap"] <= rule["gap"])
             & (visual["coverage"] >= .25) & (local[:, P] - local[:, U] >= rule["margin"])
             & (visual["positive_votes"] >= rule["votes"]) & (mixed.argmax(1) == P))
    return np.where(valid[:, None], mixed, prior), valid


def positive_options():
    for gap, margin, votes, share in product((.20, MAX_POSITIVE_GAP), (.05, .10, .20), (1, 2), (.5, .75, 1.)):
        yield {"gap": gap, "margin": margin, "votes": votes, "share": share}


def design(item, use_visual, target=U):
    whole, visual = item["view"]["whole"], item["visual"]
    if target == P:
        return np.column_stack((whole, visual["features"], visual["pooled"], visual["positive_votes"]))
    return np.column_stack((whole, visual["features"])) if use_visual else whole


def candidates(groups, use_visual, target=U):
    train = groups["cmma_train"]
    matrices = {key: design(item, use_visual, target) for key, item in groups.items()}
    scope = "positive_scope" if target == P else "scope"
    active = np.flatnonzero(train["view"][scope] & train["visual"]["available"])
    sources = train["sources"][active]
    if len(np.unique(sources)) < 12:
        return
    y = (train["truth"][active] == target).astype(int)
    folds = tuple(GroupKFold(n_splits=4).split(active, groups=sources))
    matrix = matrices["cmma_train"]
    for penalty in (.08, .3, 1.):
        fitted = segment.fit_probe(matrix[active], y, sources, penalty)
        if fitted is None:
            continue
        out = np.full(len(matrix), np.nan)
        for learn, held in folds:
            folded = segment.fit_probe(matrix[active[learn]], y[learn], sources[learn], penalty)
            if folded is not None:
                out[active[held]] = segment.probe_probability(matrix[active[held]], folded)
        if not np.isfinite(out[active]).all():
            continue
        scores = {key: out if key == "cmma_train" else segment.probe_probability(value, fitted)
                  for key, value in matrices.items()}
        if target == P:
            for gap, probability in product((.20, MAX_POSITIVE_GAP), (.55, .65, .75, .85, .92)):
                yield {"classifier": fitted, "penalty": penalty, "threshold": probability, "gap": gap}, scores
            continue
        for gap, coverage, threshold, softening, protector in product(
                (.20, .35, MAX_WHOLE_GAP), (.25, .45), (.55, .65, .75, .85, .92),
                (None, 0., .08) if use_visual else (None,), (None, .45, .60) if use_visual else (None,)):
            yield {"visual": use_visual, "classifier": fitted, "penalty": penalty, "threshold": threshold,
                   "whole_gap": gap, "min_coverage": coverage, "softening": softening,
                   "protect_negative": protector}, scores


def select(groups, use_visual, target=U, current=None):
    if current is None:
        current = {key: item["prior"] for key, item in groups.items()}
    before = {key: segment.measure(item, current[key]) for key, item in groups.items()}
    best, selected, best_after = (), None, before
    final_scores = current
    tracked = {"tested": 0, "validation_gain": 0, "held_validations_preserved": 0, "all_dev_preserved": 0}
    update = positive_action if target == P else action
    for rule, scores in candidates(groups, use_visual, target):
        tracked["tested"] += 1
        updated = {k: update(current[k], v["view"], v["visual"], rule, scores[k]) for k, v in groups.items()}
        result = {k: segment.measure(v, *updated[k]) for k, v in groups.items()}
        gain = result["cmma_valid"]["correct"] - before["cmma_valid"]["correct"]
        if gain <= 0:
            continue
        tracked["validation_gain"] += 1
        held = all(parent.protects(result[k], before[k]) for k in ("cmma_valid", "chsims_valid"))
        if not held:
            continue
        tracked["held_validations_preserved"] += 1
        strict = parent.protects(result["cmma_train"], before["cmma_train"])
        tracked["all_dev_preserved"] += int(strict)
        rank = (strict, gain, result["cmma_valid"]["macro_f1"] - before["cmma_valid"]["macro_f1"],
                result["cmma_train"]["correct"] - before["cmma_train"]["correct"],
                -result["cmma_valid"]["changed"])
        if rank > best:
            best, selected, best_after = rank, rule, result
            final_scores = {key: value[0] for key, value in updated.items()}
    return {"rule": selected, "before": before, "after": best_after, "selection": tracked}, final_scores


def fit(cache, confirmation_path, evidence_path, output, windows_path):
    scan, receipt = (parent.read_json(path) for path in (output / SCREEN, windows_path))
    if (not scan["label_free"] or receipt["frozen_policy_sha256"] is not None
            or receipt["jobs_sha256"] != parent.sha_file(output / JOBS)
            or scan["confirmation_sha256"] != parent.sha_file(confirmation_path)
            or scan["evidence_sha256"] != parent.sha_file(evidence_path)):
        raise ValueError("Visual calibration can only fit the locked development-only screen and windows")
    groups = read_development(cache, scan, receipt)
    (whole, _), (window, current) = (select(groups, mode) for mode in (False, True))
    positive, _, positive_result = segment.choose(
        groups, current, positive_options(), lambda scores, item, rule:
        positive_action(scores, item["view"], item["visual"], rule), validation_first=True)
    learned_positive, _ = select(groups, True, P, current)
    positive_diagnostics = {"direct": {**positive_result, "rule": positive}, "learned": learned_positive}
    if positive is None:
        positive = learned_positive["rule"]
    source = parent.read_json(confirmation_path)
    counts = {key: {"rows": len(item["truth"]), "candidate": int(item["view"]["scope"].sum()),
                    "positive_candidate": int(item["view"]["positive_scope"].sum()),
                    "usable_window_pairs": int(item["visual"]["available"].sum()),
                    "source_groups": len(np.unique(item["sources"]))} for key, item in groups.items()}
    config = {"rule": window["rule"], "positive_rule": positive,
              "development": {"matched_whole": whole, "window_vision": window,
                              "positive_protection": positive_diagnostics},
              "coverage": counts, "confirmation_sha256": parent.sha_file(confirmation_path),
              "evidence_sha256": parent.sha_file(evidence_path), "released_commit": source["released_commit"],
              "metadata_sha256": source["metadata_sha256"], "implementation": parent.sha_file(Path(__file__)),
              "screen_sha256": parent.sha_file(output / SCREEN), "source_screen_sha256": scan["source_screen_sha256"],
              "jobs_sha256": receipt["jobs_sha256"],
              "windows_sha256": parent.sha_file(windows_path), "window_protocol": receipt["protocol"],
              "window_model_identity": receipt["model_identity"]}
    parent.save_json(output / MODEL, config)
    print("coverage", counts, flush=True)
    for label, item in config["development"].items():
        if label == "positive_protection":
            print(label, {k: v["selection"] for k, v in item.items()}, positive, flush=True)
            continue
        print(label, item["selection"], item["rule"], {phase: (val["correct"], val["recall_hits"], val["changed"])
              for phase, val in item["after"].items()}, flush=True)


def load_model(path, confirmation_path, evidence_path, frozen_path):
    config = parent.read_json(path)
    if (config["implementation"] != parent.sha_file(Path(__file__))
            or config["confirmation_sha256"] != parent.sha_file(confirmation_path)
            or config["evidence_sha256"] != parent.sha_file(evidence_path)):
        raise ValueError("Window review must use the frozen implementation and whole-input predecessor")
    return config, parent.load_model(confirmation_path, evidence_path, frozen_path)


def needed(view, config):
    rule = config["rule"]
    selected = view["scope"] & (view["gap"] <= rule["whole_gap"]) if rule else np.zeros(len(view["gap"]), bool)
    positive = config.get("positive_rule")
    if positive:
        selected |= view["positive_scope"] & (view["positive_gap"] <= positive["gap"])
    return selected


def infer_complete(blocks, released, model, experts, ids, windows):
    config, predecessor = model
    view, indices = inspect(blocks, released, predecessor, experts)
    selected = needed(view, config)
    current = view["baseline"]
    if selected.any():
        if any(ids[i] not in windows for i in indices[selected]):
            raise ValueError("The frozen visual review requires all selected windows to be processed")
        records = [windows.get(ids[i]) if use else None for i, use in zip(indices, selected, strict=True)]
        local = visual_properties(records, view["whole"])
        if config["rule"]:
            probability = segment.probe_probability(np.column_stack((view["whole"], local["features"])),
                                                    config["rule"]["classifier"])
            current, _ = action(current, view, local, config["rule"], probability)
        positive = config.get("positive_rule")
        probability = None
        if positive and "classifier" in positive:
            matrices = design({"view": view, "visual": local}, True, P)
            probability = segment.probe_probability(matrices, positive["classifier"])
        current, _ = positive_action(current, view, local, positive, probability)
    output = released.copy()
    output[indices] = current
    return {ARM: output}, indices


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "confirmation", "evidence", "output"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    operations = cli.add_mutually_exclusive_group(required=True)
    operations.add_argument("--screen", type=Path)
    operations.add_argument("--fit", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        if args.screen:
            screen(args.cache, args.screen, args.confirmation, args.evidence, args.output)
        else:
            fit(args.cache, args.confirmation, args.evidence, args.output, args.fit)
