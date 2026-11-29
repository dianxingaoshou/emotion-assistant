"""Train a source-held-out complete-input fusion with optional strength supervision."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_robustness as robust
from scripts import chsims_teacher_supported_review as supported
from scripts.benchmark_chsims_teacher import save_json
from scripts.chsims_omni_model_comparison import matrix, predict
from scripts.chsims_teacher_complete_review import FULL, MODALITIES, source_score
from scripts.chsims_teacher_cross_source import group_ids, metrics
from scripts.chsims_teacher_data import LABELS, sha_file
from scripts.chsims_teacher_supervision import normalize_fit, numbers, read_full_report


SPLITS = ("train", "valid")
GRID = tuple((penalty, auxiliary) for penalty in (.0005, .002) for auxiliary in (0., .5, 1.5))
BLENDS = (.25, .5, .75, 1.)
RELEASE = "2dac1f136c89060b24a3c85828b0fc966ebc6c1c"
ARTIFACT = "complete-intensity.npz"


def read_strength(meta, split, report):
    if sha_file(meta) != report["meta_sha256"]:
        raise ValueError("The original annotation file must match the frozen feature report")
    values = {}
    with meta.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["mode"] != split:
                continue
            key = f'{row["video_id"]}/{row["clip_id"]}'
            value = float(row["label"])
            if key in values or not -1. <= value <= 1.:
                raise ValueError("Invalid original strength annotation")
            values[key] = value
    keys = [row["id"] for row in report["rows"]]
    if set(keys) != values.keys():
        raise ValueError(f"Strength labels do not match the frozen {split} IDs")
    aligned = np.array([values[key] for key in keys])
    if not np.array_equal(1 + np.sign(aligned).astype(int), numbers(report["rows"], "full")):
        raise ValueError("The original three-way label definition changed")
    return aligned


def strength(probabilities):
    return probabilities[:, 2] - probabilities[:, 0]


def objective(flat, design, truth, intensity, importance, penalty, auxiliary):
    coef = flat.reshape(design.shape[1] + 1, len(LABELS))
    logits = design @ coef[:-1] + coef[-1]
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    probs = np.exp(log_probs)
    rows = np.arange(len(truth))
    loss = -log_probs[rows, truth]
    gradient = probs.copy()
    gradient[rows, truth] -= 1.
    if auxiliary:
        # Huber loss on the ordered probability expectation keeps strength in [-1, 1].
        estimate = strength(probs)
        error = estimate - intensity
        slope = np.clip(error, -.25, .25)
        loss += auxiliary * (slope * error - .5 * slope ** 2)
        gradient += (auxiliary * slope)[:, None] * probs * (np.array([-1., 0., 1.]) - estimate[:, None])
    gradient *= importance[:, None]
    regularized = .5 * penalty * np.square(coef[:-1]).sum()
    deriv = np.vstack((design.T @ gradient + penalty * coef[:-1], gradient.sum(0)))
    return float(importance @ loss + regularized), deriv.ravel()


def fit_coefficients(design, truth, intensity, sources, penalty, auxiliary, initial=None):
    weights = robust.sample_weights(truth, sources, np.arange(len(truth)))
    center = np.average(design, axis=0, weights=weights)
    centered = design - center
    if initial is None:
        initial = np.zeros((design.shape[1] + 1, len(LABELS)))
    else:
        initial = initial.copy()
        initial[-1] += center @ initial[:-1]
    result = minimize(objective, initial.ravel(), jac=True, method="L-BFGS-B",
                      args=(centered, truth, intensity, weights / weights.sum(), penalty, auxiliary),
                      options={"maxiter": 600, "ftol": 1e-9, "gtol": 1e-5})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Fusion training failed to converge at {(penalty, auxiliary)}: {result.message}")
    coef = result.x.reshape(initial.shape)
    coef[-1] -= center @ coef[:-1]
    return coef


def probabilities(design, coef):
    return softmax(design @ coef[:-1] + coef[-1], axis=1)


def blend(reference, proposed, share):
    return (1. - share) * reference + share * proposed


def quality(blocks):
    values = np.concatenate([blocks["audio_expert_quality"], blocks["visual_expert_quality"]], axis=1)
    return np.column_stack((np.nan_to_num(values, nan=0.), np.isfinite(values)))


def reviewer_inputs(item, scores, active):
    return {"scores": scores[active], "modalities": item["modalities"][active], "quality": item["quality"][active],
            "truth": item["truth"][active], "source": item["sources"][active], "fold": item["fold"][active]}


def evaluate_strength(target, prediction):
    error = prediction - target
    corr = np.corrcoef(target, prediction)[0, 1] if min(target.std(), prediction.std()) > 0 else None
    return {"n": len(target), "mae": float(np.abs(error).mean()),
            "pearson": None if corr is None else float(corr)}


def summarize(item, scores):
    eligible = item["eligible"]
    truth = item["truth"][eligible]
    values = scores[eligible]
    result = metrics(truth, values)
    result["source_accuracy"] = source_score(truth, values, item["sources"][eligible])
    result["strength"] = evaluate_strength(item["strength"][eligible], strength(values))
    return result


def development(cache, meta):
    path = cache / "teacher-timeline/complete-review-development-records.npz"
    result = {}
    with np.load(path, allow_pickle=False) as records:
        for split in SPLITS:
            report = read_full_report(cache, split)
            truth = numbers(report["rows"], "full")
            sources = group_ids(report["rows"])
            blocks = robust.original_blocks(cache, report)
            active = robust.observed_mask(blocks) == FULL
            if (not np.array_equal(records[f"{split}/truth"], truth)
                    or not np.array_equal(records[f"{split}/sources"], sources)
                    or not np.array_equal(records[f"{split}/eligible"], active)):
                raise ValueError("Archived cross-fitted specialist scores do not align with development features")
            contrasts = records[f"{split}/design"][:, 2:]
            margins = np.stack((contrasts[:, ::2], np.zeros_like(contrasts[:, ::2]), contrasts[:, 1::2]), axis=2)
            result[split] = {
                "blocks": blocks, "truth": truth, "sources": sources, "eligible": active,
                "strength": read_strength(meta, split, report), "quality": quality(blocks),
                "incumbent": records[f"{split}/incumbent"], "modalities": softmax(margins, axis=2),
                "fold": np.full(len(truth), -1, dtype=int),
            }
            print(split, len(truth), int(active.sum()), flush=True)
    return result


def crossfit(data, features):
    train = data["train"]
    combined = np.concatenate([data[split]["sources"] for split in SPLITS])
    output = {setting: {split: data[split]["incumbent"].copy() for split in SPLITS} for setting in GRID}
    splitter = GroupKFold(n_splits=4)
    for fold, (_, held) in enumerate(splitter.split(combined, groups=combined)):
        blocked = np.unique(combined[held])
        indices = np.flatnonzero(train["eligible"] & ~np.isin(train["sources"], blocked))
        scales = normalize_fit(train["blocks"], features, indices)
        design, _ = matrix(train["blocks"], scales, indices, None)
        validation = {}
        for split, item in data.items():
            mask = np.isin(item["sources"], blocked)
            item["fold"][mask] = fold
            selected = np.flatnonzero(mask & item["eligible"])
            validation[split] = selected, matrix(item["blocks"], scales, selected, None)[0]
        print("source fold", fold + 1, "training", len(indices), "held",
              {split: len(selected) for split, (selected, _) in validation.items()}, flush=True)
        warm = {}
        for penalty, auxiliary in GRID:
            coef = fit_coefficients(design, train["truth"][indices], train["strength"][indices],
                                    train["sources"][indices], penalty, auxiliary, warm.get(penalty))
            if not auxiliary:
                warm[penalty] = coef
            for split, (selected, held_design) in validation.items():
                output[penalty, auxiliary][split][selected] = probabilities(held_design, coef)
    return output


def choose(data, prediction, with_strength):
    choices = []
    for (penalty, auxiliary), result in prediction.items():
        if bool(auxiliary) != with_strength:
            continue
        for share in BLENDS:
            scores = {split: blend(data[split]["incumbent"], result[split], share) for split in SPLITS}
            outcomes = {split: summarize(data[split], scores[split]) for split in SPLITS}
            ranks = tuple(.45 * outcomes[split]["accuracy"] + .40 * outcomes[split]["macro_f1"]
                          + .15 * outcomes[split]["source_accuracy"] for split in ("valid", "train"))
            choices.append(((*ranks, -share), {"penalty": penalty, "auxiliary": auxiliary, "share": share},
                            outcomes, scores))
    _, settings, result, scores = max(choices, key=lambda choice: choice[0])
    return settings, result, scores


def fit(cache, meta, output, skip_review):
    from scripts import chsims_teacher_complete_ambiguity_review as ambiguity

    frozen_path = cache / "missing-evidence/fusion-heads.json"
    frozen = json.loads(frozen_path.read_text("utf8"))
    expected = {split: sha_file(cache / f"evaluation-{split}.json") for split in SPLITS}
    if frozen["splits"] != expected or frozen["metadata"] != sha_file(meta):
        raise ValueError("Supply the pinned official development inputs used by the released teacher")
    features = frozen["heads"][str(FULL)]["heads"]["teacher"]["features"]
    data = development(cache, meta)
    prediction = crossfit(data, features)
    published = {split: summarize(item, item["incumbent"]) for split, item in data.items()}
    class_settings, class_stats, class_scores = choose(data, prediction, with_strength=False)
    settings, stats, scores = choose(data, prediction, with_strength=True)
    settings = {"classification": class_settings, "intensity": settings}
    active = {split: data[split]["eligible"] for split in SPLITS}
    review_records = {split: reviewer_inputs(data[split], scores[split], active[split]) for split in SPLITS}
    policy = (None if skip_review else ambiguity.fit(review_records["train"], review_records["valid"]))
    output.mkdir(parents=True, exist_ok=True)
    train = data["train"]
    indices = np.flatnonzero(active["train"])
    scales = normalize_fit(train["blocks"], features, indices)
    design, _ = matrix(train["blocks"], scales, indices, None)
    weights = {
        arm: fit_coefficients(design, train["truth"][indices], train["strength"][indices],
                              train["sources"][indices], config["penalty"], config["auxiliary"])
        for arm, config in settings.items()
    }
    params = {
        "released_commit": RELEASE, "implementation": sha_file(Path(__file__)), "features": features,
        "settings": settings, "review": policy, "development_hashes": expected,
        "frozen_fusion_sha256": sha_file(frozen_path), "metadata_sha256": sha_file(meta),
        "development": {"source_purged_incumbent": published, "classification": class_stats, "intensity": stats},
        "development_counts": {split: {"rows": len(item["truth"]), "complete": int(active[split].sum()),
                                        "sources": len(np.unique(item["sources"]))} for split, item in data.items()},
    }
    np.savez_compressed(output / ARTIFACT, config=json.dumps(params, ensure_ascii=False),
                        **{f"{name}_scale": np.stack(scalings) for name, scalings in scales.items()}, **weights)
    save_json(output / "development.json", params)
    print({name: (item["valid"]["correct"], item["valid"]["macro_f1"], item["valid"]["strength"])
           for name, item in params["development"].items()}, flush=True)


def load_model(path, frozen):
    with np.load(path, allow_pickle=False) as asset:
        config = json.loads(asset["config"].item())
        if config["released_commit"] != RELEASE or config["frozen_fusion_sha256"] != sha_file(frozen):
            raise ValueError("The new candidate must use the exact pinned teacher feature configuration")
        scales = {name: tuple(asset[f"{name}_scale"]) for name in config["features"]}
        weights = {arm: asset[arm] for arm in config["settings"]}
    return config, scales, weights


def infer_complete(blocks, released, model, experts):
    from scripts import chsims_teacher_complete_ambiguity_review as ambiguity

    config, scales, weights = model
    active = np.flatnonzero(robust.observed_mask(blocks) == FULL)
    design, _ = matrix(blocks, scales, active, None)
    result = {}
    for arm, settings in config["settings"].items():
        result[arm] = released.copy()
        result[arm][active] = blend(released[active], probabilities(design, weights[arm]), settings["share"])
    result["intensity_review"] = result["intensity"].copy()
    if config["review"] is not None and len(active):
        modalities = np.stack([predict(experts[name], blocks, None)[active] for name in MODALITIES], axis=1)
        result["intensity_review"][active] = ambiguity.infer(
            {"scores": result["intensity"][active], "modalities": modalities, "quality": quality(blocks)[active]},
            config["review"])
    return result, active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-review", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        fit(args.cache, args.meta, args.output, args.skip_review)


if __name__ == "__main__":
    main()
