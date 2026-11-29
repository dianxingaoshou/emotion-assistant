"""Calibrate confirmation of complete-input changes on held CMMA sources."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_complete_evidence as evidence
from scripts import chsims_teacher_complete_intensity as intensity
from scripts import chsims_teacher_robustness as robust
from scripts import chsims_teacher_supported_review as supported
from scripts.benchmark_chsims_teacher import save_json
from scripts.chsims_omni_model_comparison import matrix, predict
from scripts.chsims_teacher_cross_source import group_ids, metrics
from scripts.chsims_teacher_data import LABELS, sha_file
from scripts.chsims_teacher_supervision import numbers


ARM = "cmma_confirmed"
MODEL = "cmma-confirmation.json"
CH_DEV = "chsims-development.npz"
NEUTRAL = LABELS.index("neutral")
EXCLUDED_GROUPS = ("cmma-timeline", "cmma-source-review", "cmma-all-unseen", "cmma-untouched")


def case(reference, head, modal, quality, eligible, prior_rule):
    weights = evidence.expertise_weights(quality, prior_rule["quality"])
    offered = evidence.proposal(reference, head, modal, weights, prior_rule["modal_share"], prior_rule["anchor_share"])
    scope = evidence.describe(reference, offered, modal, weights)
    scope["eligible"] &= eligible
    change = evidence.accepted(scope, prior_rule)
    return {"reference": reference, "offered": offered, "modal": modal, "quality": quality,
            "weights": weights, "scope": scope, "eligible": eligible, "change": change,
            "allow_direct": prior_rule["allow_direct"]}


def pair_features(example, old, new):
    i = np.arange(len(old))
    experts = example["modal"]
    delta = experts[i, :, new] - experts[i, :, old]
    backing = example["weights"] * np.maximum(delta, 0.)
    objection = example["weights"] * np.maximum(-delta, 0.)
    support = backing.sum(1)
    largest = backing.max(1)
    concentration = np.divide(largest, support, out=np.zeros_like(support), where=support > 0)
    missing = ~example["quality"][:, 6:].astype(bool).reshape(-1, 2, 3).all(2)
    other_support = support - largest
    reference, offered = example["reference"], example["offered"]
    design = np.column_stack((
        reference[i, old] - reference[i, new], offered[i, new] - offered[i, old],
        reference[i, old], offered[i, new], delta, support, objection.sum(1), objection.max(1),
        other_support, concentration, missing, missing * backing[:, 1:],
        np.eye(len(LABELS))[old, :2], np.eye(len(LABELS))[new, :2],
    ))
    return design, concentration, other_support, missing.sum(1)


def near_boundary_probe(item):
    example = item["example"]
    offered = example["offered"]
    old = example["scope"]["old"]
    i = np.arange(len(old))
    candidates = offered.copy()
    candidates[i, old] = -np.inf
    alternate = candidates.argmax(1)
    if not example["allow_direct"]:
        alternate = np.where(old == NEUTRAL, alternate, NEUTRAL)
    design, concentration, corroboration, missing = pair_features(example, old, alternate)
    backing = design[:, 7]
    plausible = (example["eligible"] & np.isfinite(design).all(1) & (design[:, 0] <= .36)
                 & (design[:, 1] >= -.20) & (backing >= .025))
    # Score the hypothetical label switch in development only, without changing its input features.
    report = {**item, "example": {**example, "offered": np.eye(len(LABELS))[alternate]}}
    return report, (design, concentration, corroboration, missing), plausible


def train_confirmation(example, truth, regularization):
    old = example["scope"]["old"]
    x, y, sample = [], [], []
    for new in np.arange(len(LABELS)):
        alternate = np.full(len(old), new)
        design, _, _, _ = pair_features(example, old, alternate)
        usable = (example["eligible"] & (old != new) & ((truth == old) | (truth == new))
                  & np.isfinite(design).all(1))
        if not example["allow_direct"] and new != NEUTRAL:
            usable &= old == NEUTRAL
        x.append(design[usable])
        y.append(truth[usable] == new)
        sample.append(np.flatnonzero(usable))
    x, y, sample = np.concatenate(x), np.concatenate(y), np.concatenate(sample)
    if len(np.unique(y)) != 2 or len(y) < 24:
        raise ValueError("CMMA train must provide complete examples of both pairwise confirmation outcomes")
    weights = 1. / np.bincount(sample)[sample]
    center = np.average(x, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights)), .075)
    model = LogisticRegression(C=regularization, max_iter=500).fit((x - center) / scale, y,
                                                                    sample_weight=weights)
    return {"center": center.tolist(), "scale": scale.tolist(), "weights": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]), "training_pairs": len(y),
            "training_sources": len(np.unique(sample)), "alternate_correct_pairs": int(y.sum())}


def confirmation_features(example, calibration):
    scope = example["scope"]
    return predict_confirmation(pair_features(example, scope["old"], scope["new"]), calibration)


def predict_confirmation(features, calibration):
    design, concentration, corroboration, missing = features
    standardized = (design - np.asarray(calibration["center"])) / np.asarray(calibration["scale"])
    confidence = expit(standardized @ np.asarray(calibration["weights"]) + calibration["intercept"])
    return confidence, concentration, corroboration, missing


def confirm(inputs, policy):
    confidence, concentration, corroboration, missing = inputs
    single = concentration >= policy["dominance"]
    low_quality = (missing > 0) & (corroboration < policy["min_corroboration"])
    at_risk = (single | low_quality) if policy["risk"] == "either" else (single & low_quality)
    threshold = policy["probability"] + policy["missing_penalty"] * missing
    return ~at_risk | (confidence >= threshold)


def selected_scores(example, changed):
    return np.where(changed[:, None], example["offered"], example["reference"])


def read_json(path):
    return json.loads(path.read_text("utf8"))


def inference_input(blocks, released, experts, prior):
    config, scales, weights = prior
    active = robust.observed_mask(blocks) == intensity.FULL
    indices = np.flatnonzero(active)
    values = {name: array[indices] for name, array in blocks.items()}
    modal = np.stack([predict(experts[name], values, None) for name in intensity.MODALITIES], axis=1)
    design, _ = matrix(values, scales, np.arange(len(indices)), None)
    head = intensity.probabilities(design, weights)
    item = case(released[indices], head, modal, intensity.quality(values), np.ones(len(indices), dtype=bool),
                config["rule"])
    return item, indices


def read_domain(cache, root, split, prior, frozen, expert_model):
    path = root / split
    manifest, report = (read_json(path / name) for name in ("cohort.json", "report.json"))
    rows = report["rows"]
    ids = [row["id"] for row in rows]
    author_split = {"train": "train", "valid": "dev"}[split]
    if manifest["author_split"] != author_split or manifest["source"] != f"CMMA official {author_split}":
        raise ValueError(f"CMMA {split} must come from the corresponding author development split")
    if (ids != [row["id"] for row in manifest["rows"]]
            or report["meta_sha256"] != manifest["labels_sha256"] or report["models"] != frozen["models"]):
        raise ValueError(f"Incompatible CMMA {split} labels, ordering or model provenance")
    sources = group_ids(rows)
    hashes = {row["raw_sha256"] for row in manifest["rows"]}
    if len(set(sources)) != len(rows) or len(hashes) != len(rows):
        raise ValueError("CMMA development must contain one unique clip per source")
    forbidden = [row for name in EXCLUDED_GROUPS for row in read_json(cache.parent / name / "cohort.json")["rows"]]
    if set(sources) & set(group_ids(forbidden)) or hashes & {row["raw_sha256"] for row in forbidden}:
        raise ValueError("CMMA calibration overlaps an evaluated source")
    blocks = robust.original_blocks(path, report)
    scores, _ = robust.robust_predict(blocks, intensity.FULL, frozen)
    released = supported.infer(blocks, scores["teacher"], expert_model)
    case_, indices = inference_input(blocks, released, expert_model["experts"], prior)
    labels = numbers(rows, "full")
    return {"example": case_, "truth": labels[indices], "sources": sources[indices],
            "all_sources": set(sources), "raw_hashes": hashes,
            "manifest_sha256": sha_file(path / "cohort.json"), "report_sha256": sha_file(path / "report.json"),
            "counts": {"videos": len(rows), "complete": len(indices),
                       "video_labels": np.bincount(labels, minlength=len(LABELS)).tolist(),
                       "labels": np.bincount(labels[indices], minlength=len(LABELS)).tolist()}}


def generate_ch_development(cache, meta, evidence_path, output):
    prior = evidence.load_model(evidence_path, cache / "missing-evidence/fusion-heads.json")
    config = prior[0]
    splits = {split: sha_file(cache / f"evaluation-{split}.json") for split in intensity.SPLITS}
    if splits != config["development_hashes"] or sha_file(meta) != config["metadata_sha256"]:
        raise ValueError("CH-SIMS development must match the prior evidence checkpoint")
    data = intensity.development(cache, meta)
    heads = evidence.held_source_heads(data, config["features"], config["settings"]["auxiliary"])
    fields = ("incumbent", "modalities", "quality", "eligible", "truth", "sources")
    archive = {f"{split}/{key}": record[key] for split, record in data.items() for key in fields}
    archive.update({f"{split}/head": scores for split, scores in heads.items()})
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / CH_DEV, evidence_sha256=sha_file(evidence_path), **archive)


def load_ch_development(path, prior, evidence_path):
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        if archive["evidence_sha256"].item() != sha_file(evidence_path):
            raise ValueError("Cross-fitted CH-SIMS evidence differs from the active candidate")
        for split in intensity.SPLITS:
            key = lambda name: archive[f"{split}/{name}"]
            active = key("eligible")
            parts = (key(name)[active] for name in ("incumbent", "head", "modalities", "quality", "eligible"))
            result[split] = {"example": case(*parts, prior[0]["rule"]),
                             "truth": key("truth")[active], "sources": key("sources")[active]}
    return result


def measure(item, selected):
    scores = selected_scores(item["example"], selected)
    truth = item["truth"]
    result = metrics(truth, scores)
    result["recall_hits"] = np.diag(result["confusion"]).tolist()
    result["source_accuracy"] = intensity.source_score(truth, scores, item["sources"])
    result["changed"] = int(selected.sum())
    return result


def protects(new, old):
    return (new["correct"] >= old["correct"] and new["macro_f1"] >= old["macro_f1"] - 1e-12
            and new["source_accuracy"] >= old["source_accuracy"] - 1e-12
            and np.all(np.asarray(new["recall_hits"]) >= old["recall_hits"]))


def options():
    for risk, dominance, corroboration, threshold, penalty in product(
            ("either", "joint"), (.65, .80, .95), (.025, .05), (.45, .50, .55, .60, .65), (0., .075)):
        yield {"risk": risk, "dominance": dominance, "min_corroboration": corroboration,
               "probability": threshold, "missing_penalty": penalty}


def choose(train, valid, ch):
    development = {"cmma_train": train, "cmma_valid": valid, **{f"chsims_{name}": value for name, value in ch.items()}}
    before = {name: measure(item, item["example"]["change"]) for name, item in development.items()}
    proxy_item, proxy_features, near = near_boundary_probe(valid)
    near_before = measure(proxy_item, near)
    best_rank, chosen = (0., 0., 0., 0.), None
    screened = passed = 0
    for penalty in (.15, .6, 2.):
        calibration = train_confirmation(train["example"], train["truth"], penalty)
        details = {name: confirmation_features(item["example"], calibration) for name, item in development.items()}
        proxy_details = predict_confirmation(proxy_features, calibration)
        for rule in options():
            screened += 1
            confirmations = {name: confirm(values, rule) for name, values in details.items()}
            results = {name: measure(item, item["example"]["change"] & confirmations[name])
                       for name, item in development.items()}
            if not all(protects(results[name], initial) for name, initial in before.items()):
                continue
            proxy = measure(proxy_item, near & confirm(proxy_details, rule))
            if not protects(proxy, near_before):
                continue
            passed += 1
            rank = (results["cmma_valid"]["correct"] - before["cmma_valid"]["correct"],
                    proxy["correct"] - near_before["correct"], proxy["macro_f1"] - near_before["macro_f1"],
                    results["chsims_valid"]["macro_f1"] - before["chsims_valid"]["macro_f1"])
            if rank > best_rank:
                chosen = {"rule": rule, "regularization": penalty, "calibration": calibration,
                          "development_after": results, "cmma_near_after": proxy}
                best_rank = rank
    if chosen is None:
        chosen = {"rule": None, "development_after": before, "cmma_near_after": near_before}
    return {**chosen, "development_before": before, "cmma_near_before": near_before,
            "selection": {"tested": screened, "protected": passed}}


def fit(cache, cmma, evidence_path, output):
    original = cache / "missing-evidence/fusion-heads.json"
    prior = evidence.load_model(evidence_path, original)
    frozen = read_json(original)
    audit_path = cmma / "feature-audit.json"
    audit = read_json(audit_path)
    if audit["phase"] != "complete" or audit["raw_or_source_overlap"] != 0:
        raise ValueError("Complete the raw-media and feature provenance audit before fitting")
    expert_model = supported.load(cache)
    train = read_domain(cache, cmma, "train", prior, frozen, expert_model)
    valid = read_domain(cache, cmma, "valid", prior, frozen, expert_model)
    if train["all_sources"] & valid["all_sources"] or train["raw_hashes"] & valid["raw_hashes"]:
        raise ValueError("CMMA training and validation sources must be disjoint")
    for split, item in (("train", train), ("valid", valid)):
        receipt = audit["splits"][split]
        if (receipt["cohort_sha256"] != item["manifest_sha256"] or receipt["report_sha256"] != item["report_sha256"]
                or receipt["complete_n"] != item["counts"]["complete"]):
            raise ValueError(f"CMMA {split} features differ from the audited inputs")
    ch = load_ch_development(output / CH_DEV, prior, evidence_path)
    policy = choose(train, valid, ch)
    config = {**policy, "evidence_sha256": sha_file(evidence_path), "implementation": sha_file(Path(__file__)),
              "released_commit": intensity.RELEASE, "frozen_fusion_sha256": prior[0]["frozen_fusion_sha256"],
              "metadata_sha256": prior[0]["metadata_sha256"], "development_hashes": prior[0]["development_hashes"],
              "feature_audit_sha256": sha_file(audit_path), "chsims_development_sha256": sha_file(output / CH_DEV),
              "cmma": {split: {field: item[field] for field in ("manifest_sha256", "report_sha256", "counts")}
                       for split, item in (("train", train), ("valid", valid))}}
    save_json(output / MODEL, config)
    print({key: config[key] for key in ("rule", "selection", "cmma")}, flush=True)
    print({key: {phase: (v["correct"], v["recall_hits"], v["changed"]) for phase, v in config[key].items()}
           for key in ("development_before", "development_after")}, flush=True)


def load_model(path, evidence_path, frozen_path):
    config = read_json(path)
    prior = evidence.load_model(evidence_path, frozen_path)
    if (config["evidence_sha256"] != sha_file(evidence_path) or config["implementation"] != sha_file(Path(__file__))
            or config["frozen_fusion_sha256"] != sha_file(frozen_path)):
        raise ValueError("CMMA confirmation requires the original evidence review and implementation")
    return config, prior


def infer_complete(blocks, released, model, experts):
    config, prior = model
    if config["rule"] is None:
        scores, indices = evidence.infer_complete(blocks, released, prior, experts)
        return {ARM: scores[evidence.ARM]}, indices
    item, indices = inference_input(blocks, released, experts, prior)
    allowed = confirm(confirmation_features(item, config["calibration"]), config["rule"])
    output = released.copy()
    output[indices] = selected_scores(item, item["change"] & allowed)
    return {ARM: output}, indices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--evidence-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-chsims", type=Path, metavar="OFFICIAL_META")
    modes.add_argument("--cmma", type=Path, metavar="DEVELOPMENT_ROOT")
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        if args.prepare_chsims:
            generate_ch_development(args.cache, args.prepare_chsims, args.evidence_model, args.output)
        else:
            fit(args.cache, args.cmma, args.evidence_model, args.output)
