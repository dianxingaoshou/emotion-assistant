"""Select an additional veto only from observed, held-source CMMA revisions."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_review as preceding
from scripts.chsims_teacher_complete_intensity import RELEASE
from scripts.chsims_teacher_cross_source import labels
from scripts.chsims_teacher_data import LABELS
from scripts.benchmark_chsims_teacher import scores_from_confusion


ARM = "cmma_trigger_confirmed"
RECEIPT = "trigger-screen.json"
MODEL = "trigger-confirmation.json"
RISK_FIELDS = ("dominance", "missing", "leave_strongest_gap", "known_quality_gap",
               "from_neutral", "proposal_negative", "proposal_lead")


def confirmation_keeps(item, policy):
    if policy["rule"] is None:
        return item["change"]
    score = preceding.confirmation_features(item, policy["calibration"])
    return item["change"] & preceding.confirm(score, policy["rule"])


def revised_gap(item, fold_rule, retained):
    weights = item["weights"] * retained
    weights /= weights.sum(1, keepdims=True)
    old_pool = np.einsum("nmc,nm->nc", item["modal"], item["weights"])
    new_pool = np.einsum("nmc,nm->nc", item["modal"], weights)
    share = (1. - fold_rule["anchor_share"]) * fold_rule["modal_share"]
    counterfactual = item["offered"] + share * (new_pool - old_pool)
    scope = item["scope"]
    rows = np.arange(len(weights))
    return counterfactual[rows, scope["new"]] - counterfactual[rows, scope["old"]]


def risks(item, fold_rule):
    scope, specialists = item["scope"], item["modal"]
    rows = np.arange(len(specialists))
    support = item["weights"] * np.maximum(specialists[rows, :, scope["new"]] -
                                           specialists[rows, :, scope["old"]], 0.)
    strongest = support.argmax(1)
    largest = support[rows, strongest]
    total = support.sum(1)
    concentration = np.divide(largest, total, out=np.zeros_like(total), where=total > 0)
    known = item["quality"][:, 6:].astype(bool).reshape(-1, 2, 3).all(2)
    keep_quality = np.column_stack((np.ones(len(known), dtype=bool), known))
    keep_without_top = np.ones_like(keep_quality)
    keep_without_top[rows, strongest] = False
    return {"dominance": concentration, "missing": (~known).sum(1),
            "leave_strongest_gap": revised_gap(item, fold_rule, keep_without_top),
            "known_quality_gap": revised_gap(item, fold_rule, keep_quality), "strongest": strongest,
            "from_neutral": scope["old"] == preceding.NEUTRAL,
            "proposal_negative": scope["new"] == LABELS.index("negative"),
            "proposal_lead": scope["lead"],
            "audio_quality_missing": ~known[:, 0], "visual_quality_missing": ~known[:, 1]}


def veto(features, policy):
    if policy is None:
        return np.zeros(len(features["missing"]), dtype=bool)
    single = ((features["dominance"] >= policy["dominance"])
              & (features["leave_strongest_gap"] < policy["leave_gap"]))
    quality = ((features["missing"] >= policy["missing"])
               & (features["known_quality_gap"] < policy["quality_gap"]))
    unknown = features["missing"] == 2
    if policy["mode"] == "fragile":
        risk = (features["dominance"] >= policy["dominance"]) | (features["missing"] >= policy["missing"])
        result = risk & (features["proposal_lead"] < policy["leave_gap"])
    else:
        result = {"dominance": single, "quality": quality, "either": single | quality,
                  "both": single & quality, "unknown": unknown,
                  "unknown_or_either": unknown | single | quality}[policy["mode"]]
    transition = policy.get("transition", "all")
    if transition in ("away_neutral", "neutral_to_negative", "neutral_to_positive"):
        result &= features["from_neutral"].astype(bool)
    elif transition == "toward_neutral":
        result &= ~features["from_neutral"].astype(bool)
    if transition == "neutral_to_negative":
        result &= features["proposal_negative"].astype(bool)
    elif transition == "neutral_to_positive":
        result &= ~features["proposal_negative"].astype(bool)
    return result


def options():
    transitions = ("all", "away_neutral", "toward_neutral", "neutral_to_negative", "neutral_to_positive")
    for mode, dominance, missing, margin, transition in product(
            ("dominance", "quality", "either", "both", "unknown_or_either"), (.60, .72, .84),
            (1, 2), (0., .03, .06), transitions):
        if (mode == "dominance" and missing != 1) or (mode == "quality" and dominance != .60):
            continue
        yield {"mode": mode, "dominance": dominance, "missing": missing,
               "leave_gap": margin, "quality_gap": margin, "transition": transition}
    for transition in transitions:
        yield {"mode": "unknown", "dominance": .60, "missing": 2, "leave_gap": 0., "quality_gap": 0.,
               "transition": transition}
    for dominance, missing, margin, transition in product((.60, .72, .84), (1, 2), (.04, .065, .09), transitions):
        yield {"mode": "fragile", "dominance": dominance, "missing": missing,
               "leave_gap": margin, "quality_gap": 0., "transition": transition}


def json_data(path):
    return preceding.read_json(path)


def scan_partition(dataset, frozen, experts, prior, confirmation):
    report_path = dataset / "report.json"
    report = json_data(report_path)
    if report["models"] != frozen["models"]:
        raise ValueError(f"Unexpected extractor identity in {dataset.name}")
    ids = [row["id"] for row in report["rows"]]
    if len(ids) != len(set(ids)):
        raise ValueError("A screened source cannot appear twice")
    # The trigger decision pipeline receives IDs and representations, never annotation fields.
    report["rows"] = [{key: value for key, value in row.items() if key != "truth"} for row in report["rows"]]
    blocks = preceding.robust.original_blocks(dataset, report)
    scores, _ = preceding.robust.robust_predict(blocks, preceding.intensity.FULL, frozen)
    reference = preceding.supported.infer(blocks, scores["teacher"], experts)
    item, active = preceding.inference_input(blocks, reference, experts["experts"], prior)
    kept = confirmation_keeps(item, confirmation)
    features = risks(item, prior[0]["rule"])
    current = reference.copy()
    current[active] = preceding.selected_scores(item, kept)
    offered = labels(item["offered"])
    confirmation_score = (preceding.confirmation_features(item, confirmation["calibration"])[0]
                          if confirmation["rule"] is not None else np.full(len(active), np.nan))
    triggers = [{"id": ids[active[pos]], "proposal": offered[pos], "kept": bool(kept[pos]),
                 "strongest": preceding.intensity.MODALITIES[features["strongest"][pos]],
                 "audio_quality_missing": bool(features["audio_quality_missing"][pos]),
                 "visual_quality_missing": bool(features["visual_quality_missing"][pos]),
                 "confirmation_score": float(confirmation_score[pos]) if np.isfinite(confirmation_score[pos]) else None,
                 **{name: float(features[name][pos]) for name in RISK_FIELDS}}
                for pos in np.flatnonzero(item["change"])]
    output = {"report_sha256": preceding.sha_file(report_path), "complete": len(active),
              "ids": ids, "released": labels(reference), "previous": labels(current), "triggers": triggers}
    print(dataset.parent.name, dataset.name, "scanned", len(ids), "three-way", len(active),
          "real proposals", len(triggers), "effective", int(kept.sum()), flush=True)
    return output


def source_inputs(root):
    audit = root / "feature-audit.json"
    receipt = json_data(audit)
    overlap = receipt.get("raw_or_source_overlap", receipt.get("source_or_media_overlap"))
    if receipt["phase"] != "complete" or overlap != 0:
        raise ValueError("Finish raw integrity and feature audit before locking the trigger screen")
    groups = {}
    for split, phase in (("train", "train"), ("valid", "dev")):
        dataset = root / split
        manifest, report = (dataset / name for name in ("cohort.json", "report.json"))
        content = json_data(manifest)
        checks = receipt["splits"][split]
        if (content["author_split"] != phase or checks["cohort_sha256"] != preceding.sha_file(manifest)
                or checks["report_sha256"] != preceding.sha_file(report)):
            raise ValueError(f"Unaudited or incorrect author partition in {dataset}")
        groups[split] = {row["id"]: row["raw_sha256"] for row in content["rows"]}
        if len(groups[split]) != len(content["rows"]):
            raise ValueError(f"Repeated media IDs in {dataset}")
    all_ids = [identifier for group in groups.values() for identifier in group]
    hashes = [fingerprint for group in groups.values() for fingerprint in group.values()]
    sources = {identifier.split("/", 1)[0] for identifier in all_ids}
    if len(sources) != len(all_ids) or len(set(hashes)) != len(hashes):
        raise ValueError("Development sources or raw clips overlap")
    return groups, sources, set(hashes), preceding.sha_file(audit)


def scan(cache, roots, confirmation_path, evidence_path, output, partial=False):
    fusion = cache / "missing-evidence/fusion-heads.json"
    confirm, prior = preceding.load_model(confirmation_path, evidence_path, fusion)
    frozen, experts = json_data(fusion), preceding.supported.load(cache)
    if partial:
        groups = {name: {split: scan_partition(root / split, frozen, experts, prior, confirm)
                         for split in ("train", "valid") if (root / split / "report.json").is_file()}
                  for name, root in roots.items()}
        return groups
    groups, seen_sources, seen_hashes, audits = {}, set(), set(), {}
    excluded = [row for folder in preceding.EXCLUDED_GROUPS
                for row in json_data(cache.parent / folder / "cohort.json")["rows"]]
    seen_sources.update(row["id"].split("/", 1)[0] for row in excluded)
    seen_hashes.update(row["raw_sha256"] for row in excluded)
    for name, root in roots.items():
        source_rows, sources, hashes, digest = source_inputs(root)
        if seen_sources & sources or seen_hashes & hashes:
            raise ValueError("A screening clip overlaps a frozen evaluation or another development partition")
        seen_sources.update(sources)
        seen_hashes.update(hashes)
        audits[name] = digest
        groups[name] = {}
        for split in ("train", "valid"):
            selected = scan_partition(root / split, frozen, experts, prior, confirm)
            if set(selected["ids"]) != set(source_rows[split]):
                raise ValueError("The screened inputs must match the finalized materialized sources")
            groups[name][split] = selected
    preceding.save_json(output, {"confirmation_sha256": preceding.sha_file(confirmation_path),
                                 "evidence_sha256": preceding.sha_file(evidence_path),
                                 "audit_sha256": audits, "label_free_screen": True, "groups": groups})
    return groups


def load_labeled_screen(receipt, roots):
    result = {}
    for split in ("train", "valid"):
        truth, prior, anchor, candidates = [], [], [], []
        for name, root in roots.items():
            screened = receipt["groups"][name][split]
            path = root / split / "report.json"
            if preceding.sha_file(path) != screened["report_sha256"]:
                raise ValueError("Labels must join the exact frozen screen")
            annotated = {row["id"]: row["truth"]["full"] for row in json_data(path)["rows"]}
            indexes = {identifier: i + len(truth) for i, identifier in enumerate(screened["ids"])}
            truth.extend(annotated[identifier] for identifier in screened["ids"])
            prior.extend(screened["previous"])
            anchor.extend(screened["released"])
            candidates.extend({**row, "index": indexes[row["id"]], "set": name} for row in screened["triggers"])
        for row in candidates:
            i = row["index"]
            row["truth"] = truth[i]
            row["released"] = anchor[i]
            row["previous"] = prior[i]
            row["effect"] = int(row["proposal"] == truth[i]) - int(anchor[i] == truth[i])
        kept = [row for row in candidates if row["kept"]]
        klass = (*LABELS, "abstain")
        result[split] = {"truth": np.array([LABELS.index(y) for y in truth]),
                         "previous": np.array([klass.index(y) for y in prior]),
                         "released": np.array([klass.index(y) for y in anchor]),
                         "indices": np.array([row["index"] for row in kept], dtype=int),
                         "risks": {key: np.array([row[key] for row in kept]) for key in RISK_FIELDS},
                         "candidates": candidates}
    return result


def measured(truth, classes):
    confusion = np.bincount(truth * 4 + classes, minlength=12).reshape(3, 4)
    accuracy, macro_f1 = scores_from_confusion(confusion)
    hits = np.diag(confusion)
    return {"n": len(truth), "correct": int(hits.sum()), "accuracy": float(accuracy),
            "macro_f1": float(macro_f1), "recall_hits": hits.tolist(), "confusion": confusion.tolist()}


def measure_cmma(item, policy):
    stop = item["indices"][veto(item["risks"], policy)]
    decisions = item["previous"].copy()
    decisions[stop] = item["released"][stop]
    return {**measured(item["truth"], decisions), "vetoed": len(stop)}


def safe_cmma(new, old):
    return (new["correct"] >= old["correct"] and new["macro_f1"] >= old["macro_f1"] - 1e-12
            and np.all(np.asarray(new["recall_hits"]) >= old["recall_hits"]))


def choose(domains, chsims, confirm, prior):
    ch_cases = {split: (item, confirmation_keeps(item["example"], confirm), risks(item["example"], prior[0]["rule"]))
                for split, item in chsims.items()}
    ch_before = {split: preceding.measure(item, changed) for split, (item, changed, _) in ch_cases.items()}
    before = {split: measure_cmma(item, None) for split, item in domains.items()}
    best_rank, picked, n_safe, n_validation_safe = (), None, 0, 0
    picked_cmma, picked_ch = before, ch_before
    gains = 0
    blocked = dict.fromkeys(("cmma_train", "cmma_valid", "chsims_train", "chsims_valid"), 0)
    for policy in options():
        chosen = {split: measure_cmma(item, policy) for split, item in domains.items()}
        ch_results = {split: preceding.measure(item, changed & ~veto(screen, policy))
                      for split, (item, changed, screen) in ch_cases.items()}
        defects = [f"cmma_{split}" for split in domains if not safe_cmma(chosen[split], before[split])]
        defects.extend(f"chsims_{split}" for split in ch_cases
                       if not preceding.protects(ch_results[split], ch_before[split]))
        improvement = chosen["valid"]["correct"] - before["valid"]["correct"]
        if improvement > 0:
            gains += 1
            for defect in defects:
                blocked[defect] += 1
        n_safe += int(not defects)
        # The CH-SIMS validation is held out by source. Its training-side
        # cross-fitted scores still inform ranking but do not replace that check.
        validation_safe = not (set(defects) - {"chsims_train"})
        if improvement <= 0 or not validation_safe:
            continue
        n_validation_safe += 1
        rank = (not defects, improvement,
                chosen["train"]["correct"] - before["train"]["correct"],
                chosen["valid"]["macro_f1"] - before["valid"]["macro_f1"],
                ch_results["train"]["correct"] - ch_before["train"]["correct"],
                ch_results["train"]["source_accuracy"] - ch_before["train"]["source_accuracy"])
        if rank > best_rank:
            best_rank, picked, picked_cmma, picked_ch = rank, policy, chosen, ch_results
    return {"rule": picked, "selection": {"screened": len(tuple(options())), "protected": n_safe,
                                          "positive_cmma_validation_gain": gains, "blocked_positive": blocked,
                                          "positive_and_held_validation_safe": n_validation_safe,
                                          "selected_strict_training_protection": bool(best_rank and best_rank[0])},
            "development_before": {"cmma": before, "chsims": ch_before},
            "development_after": {"cmma": picked_cmma, "chsims": picked_ch}}


def fit(cache, roots, confirmation_path, evidence_path, screen_path, output):
    fusion = cache / "missing-evidence/fusion-heads.json"
    confirmation, prior = preceding.load_model(confirmation_path, evidence_path, fusion)
    receipt = json_data(screen_path)
    if (not receipt["label_free_screen"] or receipt["confirmation_sha256"] != preceding.sha_file(confirmation_path)
            or receipt["evidence_sha256"] != preceding.sha_file(evidence_path)):
        raise ValueError("Select and freeze actual triggers before joining annotations")
    for key, root in roots.items():
        if preceding.sha_file(root / "feature-audit.json") != receipt["audit_sha256"][key]:
            raise ValueError("Development provenance differs from the locked screen")
    ch = preceding.load_ch_development(confirmation_path.parent / preceding.CH_DEV, prior, evidence_path)
    domains = load_labeled_screen(receipt, roots)
    outcome = choose(domains, ch, confirmation, prior)
    counts = {}
    for split, item in domains.items():
        stopped = set(item["indices"][veto(item["risks"], outcome["rule"])])
        for row in item["candidates"]:
            row["vetoed_by_candidate"] = row["index"] in stopped
        kept = [row for row in item["candidates"] if row["kept"]]
        counts[split] = {"proposed": len(item["candidates"]), "kept": len(kept),
                         "improved": sum(row["effect"] == 1 for row in kept),
                         "harmed": sum(row["effect"] == -1 for row in kept),
                         "unchanged_correctness": sum(row["effect"] == 0 for row in kept),
                         "any_quality_missing": sum(row["missing"] > 0 for row in kept),
                         "dominance_at_least_072": sum(row["dominance"] >= .72 for row in kept),
                         "vetoed": len(stopped)}
    output.mkdir(parents=True, exist_ok=True)
    preceding.save_json(output / "labeled-triggers.json", {split: item["candidates"] for split, item in domains.items()})
    config = {**outcome, "released_commit": RELEASE, "implementation": preceding.sha_file(Path(__file__)),
              "confirmation_sha256": preceding.sha_file(confirmation_path),
              "evidence_sha256": preceding.sha_file(evidence_path), "scan_sha256": preceding.sha_file(screen_path),
              "new_feature_audit_sha256": receipt["audit_sha256"]["additional"],
              "existing_feature_audit_sha256": receipt["audit_sha256"]["existing"],
              "extra_feature_audit_sha256": receipt["audit_sha256"].get("extra"), "trigger_counts": counts}
    preceding.save_json(output / MODEL, config)
    print(config["rule"], config["selection"], flush=True)
    for split, data in domains.items():
        print(split, len(data["truth"]), counts[split], flush=True)


def load_model(path, confirmation_path, evidence_path, frozen_path):
    config = json_data(path)
    confirmation = preceding.load_model(confirmation_path, evidence_path, frozen_path)
    if (config["confirmation_sha256"] != preceding.sha_file(confirmation_path)
            or config["implementation"] != preceding.sha_file(Path(__file__))):
        raise ValueError("Trigger confirmation requires its frozen predecessor and decision implementation")
    return config, confirmation


def infer_complete(blocks, released, model, experts):
    config, (confirm, prior) = model
    item, selected = preceding.inference_input(blocks, released, experts, prior)
    kept = confirmation_keeps(item, confirm) & ~veto(risks(item, prior[0]["rule"]), config["rule"])
    output = released.copy()
    output[selected] = preceding.selected_scores(item, kept)
    return {ARM: output}, selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "existing", "additional", "confirmation", "evidence", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--extra", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--screen-only", action="store_true")
    modes.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        path = args.output / RECEIPT
        roots = {"existing": args.existing, "additional": args.additional}
        if args.extra is not None:
            roots["extra"] = args.extra
        scan(args.cache, roots, args.confirmation, args.evidence, path, args.partial)
        if not args.partial and not args.screen_only:
            fit(args.cache, roots, args.confirmation, args.evidence, path, args.output)
