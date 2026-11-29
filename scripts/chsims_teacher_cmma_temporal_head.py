"""Source-cross-fitted audiovisual temporal head for weak polarity and neutrality."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_segment_acoustic as acoustic
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS


ORDERED = "cmma_temporal_weak_affect"
POOLED = "cmma_temporal_weak_affect_pooled"
MODES = (ORDERED, POOLED)
N, U, P = acoustic.N, acoustic.U, acoustic.P
PHASES = ((N, U), (U, N), (U, P), (P, U))
prior = acoustic.previous
dynamic = acoustic.dynamic
repair = acoustic.corroborated


class TemporalHead(nn.Module):
    """Use shared frame parameters and explicitly model the order of two observations."""

    def __init__(self, whole, local, hidden, ordered):
        super().__init__()
        self.ordered = ordered
        self.window = nn.Sequential(nn.Linear(local, hidden), nn.SiLU())
        self.sequence = nn.GRU(hidden, hidden, batch_first=True)
        self.whole = nn.Sequential(nn.Linear(whole, hidden), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, len(LABELS)))

    def forward(self, whole, windows):
        embedded = self.window(windows)
        _, last = self.sequence(embedded)
        summary = last[-1]
        if not self.ordered:
            _, reverse = self.sequence(embedded.flip(1))
            summary = .5 * (summary + reverse[-1])
        return self.readout(torch.cat((self.whole(whole), summary), dim=1))


def feature_inputs(stream, anchor):
    sound = acoustic.sound_arrays(stream["acoustic_window_records"])
    windows, visual_quality = dynamic.local_inputs(stream["window_records"])
    visual = np.isfinite(windows).all(2)
    audio = np.isfinite(sound["scores"]).all(3)
    sound_present = audio.any(2)
    local = np.concatenate((windows, visual[..., None], np.repeat(visual_quality[:, None, None], 2, axis=1),
                            sound["scores"].reshape(len(anchor), 2, 6), audio,
                            sound["reliability"][..., None], sound["coverage"][..., None],
                            np.log1p(sound["voiced"])[..., None]), axis=2)
    whole = np.column_stack((anchor, stream["prior"], stream["reference"], stream["base"],
                             stream["modal"].reshape(len(anchor), -1),
                             stream["base_cues"][:, 0], stream["base_cue_quality"][:, 0],
                             stream["base_cue_valid"][:, 0], stream["quality"]))
    count = audio.sum(2)
    average = np.divide(np.nan_to_num(sound["scores"]).sum(2), count[..., None],
                        out=np.zeros_like(sound["scores"][:, :, 0]), where=count[..., None] > 0)
    return {"whole": np.nan_to_num(whole).astype(np.float32), "windows": np.nan_to_num(local).astype(np.float32),
            "anchor": anchor, "eligible": stream["eligible"] & np.isfinite(anchor).all(1),
            "observed_pair": visual.all(1) | sound_present.all(1), "modal": stream["modal"], "visual": windows,
            "visual_quality": visual_quality, "acoustic": average, "acoustic_reliability": sound["reliability"],
            "acoustic_pair": sound_present.all(1)}


def group_indices(item):
    _, item["source_index"], item["source_count"] = np.unique(item["sources"], return_inverse=True, return_counts=True)
    return item


def scoring_data(item):
    projected = {k: item[k] for k in ("truth", "sources", "source_index", "source_count") if k in item}
    return {**projected, **feature_inputs(item, item["anchor"])}


def stats(train, index, field):
    values = train[field][index].reshape(-1, train[field].shape[-1])
    return values.mean(0), np.maximum(values.std(0), .10)


def feature_tensors(data, standard, indices=None):
    pair = []
    for field in ("whole", "windows"):
        center, scale = standard[field]
        raw = data[field] if indices is None else data[field][indices]
        pair.append(torch.tensor((raw - center) / scale, dtype=torch.float32))
    return pair


def hard_examples(anchor, truth):
    sorted_scores = np.sort(anchor, axis=1)
    gap = sorted_scores[:, -1] - sorted_scores[:, -2]
    return (prior.choices(anchor) != truth) | (gap < .22)


def train_weights(train, indices, label, hard_share, class_power):
    _, sources, counts = np.unique(train["sources"][indices], return_inverse=True, return_counts=True)
    proportions = np.bincount(label, minlength=len(LABELS)).clip(min=1)
    weight = 1. / (counts[sources] * proportions[label] ** class_power)
    # Gold labels are used here only for the training fold's hard-example weights.
    hard = hard_examples(train["anchor"][indices], label)
    weight *= 1. + hard_share * hard
    return torch.tensor(weight / weight.mean(), dtype=torch.float32)


def train_model(train, indices, profile, ordered, seed):
    torch.manual_seed(seed)
    standard = {field: stats(train, indices, field) for field in ("whole", "windows")}
    model = TemporalHead(train["whole"].shape[-1], train["windows"].shape[-1], profile["hidden"], ordered)
    input_ = feature_tensors(train, standard, indices)
    label = train["truth"][indices]
    weights = train_weights(train, indices, label, profile["hard_share"], profile["class_power"])
    truth = torch.tensor(label, dtype=torch.long)
    scale = torch.tensor([-1., 0., 1.])
    valence = scale[truth]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=profile["decay"])
    for epoch in range(profile["epochs"]):
        for batch in torch.randperm(len(indices)).split(128):
            optimizer.zero_grad()
            logit = model(input_[0][batch], input_[1][batch])
            cls = F.cross_entropy(logit, truth[batch], reduction="none")
            ordinal = F.smooth_l1_loss(logit.softmax(1) @ scale, valence[batch], reduction="none")
            loss = (weights[batch] * (cls + .18 * ordinal)).mean()
            loss.backward()
            optimizer.step()
    model.eval()
    return model, standard


def posteriors(model, standard, data, indices=None):
    with torch.inference_mode():
        probabilities = model(*feature_tensors(data, standard, indices)).softmax(1).numpy()
    return probabilities.astype(float)


def serialize_model(model, standard, profile):
    return {"whole_features": model.whole[0].in_features, "window_features": model.window[0].in_features,
            "hidden": profile["hidden"], "ordered": model.ordered, "profile": profile,
            "scaling": {k: [x.tolist() for x in val] for k, val in standard.items()},
            "state": {k: val.detach().tolist() for k, val in model.state_dict().items()}}


def model_probability(data, model_config):
    model = TemporalHead(model_config["whole_features"], model_config["window_features"],
                         model_config["hidden"], model_config["ordered"])
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in model_config["state"].items()})
    model.eval()
    scale = {k: tuple(np.asarray(entry, dtype=np.float32) for entry in v) for k, v in model_config["scaling"].items()}
    return posteriors(model, scale, data)


def opposition(data, source, target):
    # Two agreeing whole modalities or one sustained local modality can protect the old class.
    whole = np.nan_to_num(data["modal"][:, :, source] - data["modal"][:, :, target])
    visual = np.nan_to_num(data["visual"][:, :, source] - data["visual"][:, :, target])
    audio = data["acoustic"][:, :, source] - data["acoustic"][:, :, target]
    return np.maximum.reduce((np.sort(whole, axis=1)[:, 1],
                              visual.min(1) * data["visual_quality"],
                              (audio * data["acoustic_reliability"]).min(1) * data["acoustic_pair"]))


def route_view(data, probabilities, source, target, conditional=False):
    anchor = data["anchor"]
    margin = probabilities[:, target] - probabilities[:, source]
    confidence = probabilities[:, target]
    leading = prior.choices(probabilities) == target
    if conditional:
        total = probabilities[:, source] + probabilities[:, target]
        confidence = np.divide(confidence, total, out=np.zeros_like(confidence), where=total > 0.)
        leading = (probabilities[:, target] >= .38) & (margin > 0.) & leading
    return {"scope": (prior.choices(anchor) == source) & data["eligible"] & data["observed_pair"]
            & leading,
            "gap": anchor[:, source] - anchor[:, target], "probability": confidence,
            "margin": margin, "opposition": opposition(data, source, target)}


def change(data, current, view, policy):
    better = (view["scope"] & (prior.choices(current) == policy["source"])
              & (view["gap"] <= policy["gap"]) & (view["probability"] >= policy["probability"])
              & (view["margin"] >= policy["margin"]) & (view["opposition"] <= policy["opposition"]))
    return prior.override(current, better, policy["target"], view["probability"]), better


def run_policies(data, probabilities, routes):
    current = data["anchor"]
    for rule in routes:
        view = route_view(data, probabilities, rule["source"], rule["target"], rule.get("conditional", False))
        current, _ = change(data, current, view, rule)
    return current


def infer(streams, model_policy, repair_policy):
    base = repair.infer(streams, repair_policy)
    if not model_policy or not model_policy["routes"]:
        return base
    with threadpool_limits(limits=4, user_api="blas"):
        torch.set_num_threads(2)
        data = feature_inputs(streams, base)
        return run_policies(data, model_probability(data, model_policy["model"]), model_policy["routes"])


def model_profiles():
    return ({"hidden": 16, "epochs": 24, "decay": .035, "hard_share": .65, "class_power": .55},
            {"hidden": 16, "epochs": 45, "decay": .065, "hard_share": 1.25, "class_power": .55},
            {"hidden": 16, "epochs": 32, "decay": .05, "hard_share": .85, "class_power": 1.})


def training_predictions(groups, ordered, profile):
    train = groups["cmma_train"]
    active = np.flatnonzero(train["eligible"])
    phases = GroupKFold(n_splits=4).split(active, groups=train["sources"][active])
    folded = np.full((len(train["anchor"]), len(LABELS)), np.nan)
    for f, (learn, valid) in enumerate(phases):
        model, standard = train_model(train, active[learn], profile, ordered, 440 + f)
        folded[active[valid]] = posteriors(model, standard, train, active[valid])
    model, standard = train_model(train, active, profile, ordered, 449)
    return serialize_model(model, standard, profile), {
        name: folded if name == "cmma_train" else posteriors(model, standard, item) for name, item in groups.items()}


def settings(source, target):
    profiles = (False, True) if source == U else (False,)
    for conditional, gap, probability, margin, protect in product(
            profiles, (.20, .37, .60, 1.), (.51, .58, .65, .73, .82, .90), (.08, .18, .30), (.32, .50, .68, 1.)):
        yield {"source": source, "target": target, "gap": gap, "probability": probability,
               "margin": margin, "opposition": protect, "conditional": conditional}


def choose(groups, current, probabilities, source, target):
    views = {variant: {k: route_view(v, probabilities[k], source, target, variant) for k, v in groups.items()}
             for variant in (False, True) if not variant or source == U}
    before = {k: prior.compact(v, current[k]) for k, v in groups.items()}
    ch = groups["chsims_valid"]
    novel = ~ch["base_seen_source"]
    b_novel = prior.compact(ch, current["chsims_valid"], mask=novel)
    best, winner, next_scores, next_stats = None, None, current, before
    counts = {"tried": 0, "target_improved_on_cmma_validation": 0, "all_development_protected": 0}
    cmma_groups = [name for name in groups if name.startswith("cmma_valid")]
    for policy in settings(source, target):
        counts["tried"] += 1
        result = {k: change(v, current[k], views[policy["conditional"]][k], policy) for k, v in groups.items()}
        if not any(mask.any() for _, mask in result.values()):
            continue
        scores = {k: prior.compact(groups[k], *value) for k, value in result.items()}
        cmma = sum(scores[k]["recall_hits"][target] - before[k]["recall_hits"][target] for k in cmma_groups)
        counts["target_improved_on_cmma_validation"] += int(cmma > 0)
        if not all(prior.protects(val, before[k]) for k, val in scores.items()):
            continue
        n = prior.compact(ch, *result["chsims_valid"], mask=novel)
        if not prior.protects(n, b_novel):
            continue
        train = scores["cmma_train"]["recall_hits"][target] - before["cmma_train"]["recall_hits"][target]
        fresh = n["recall_hits"][target] - b_novel["recall_hits"][target]
        if max(cmma, train, fresh) <= 0:
            continue
        counts["all_development_protected"] += 1
        key = (cmma, fresh, sum(scores[k]["source_accuracy"] for k in cmma_groups),
               sum(scores[k]["macro_f1"] for k in cmma_groups), train,
               -sum(scores[k]["changed"] for k in groups if k != "cmma_train"))
        if best is None or key > best:
            best, winner, next_stats = key, policy, scores
            next_scores = {k: value[0] for k, value in result.items()}
    return winner, next_scores, {"from": LABELS[source], "to": LABELS[target], "screen": counts,
                                  "before": before, "after": next_stats}


def fit_mode(groups, ordered):
    anchor = {name: prior.compact(data, data["anchor"]) for name, data in groups.items()}
    selected, best, alternatives = None, None, []
    for profile in model_profiles():
        model, probabilities = training_predictions(groups, ordered, profile)
        current = {name: data["anchor"] for name, data in groups.items()}
        rules, stages = [], []
        for target, source in PHASES:
            policy, current, outcome = choose(groups, current, probabilities, source, target)
            stages.append(outcome)
            if policy is not None:
                rules.append(policy)
        scores = {k: prior.compact(v, current[k]) for k, v in groups.items()}
        all_valid = [k for k in groups if k != "cmma_train"]
        rank = (sum(scores[k]["correct"] - anchor[k]["correct"] for k in all_valid),
                sum(scores[k]["macro_f1"] - anchor[k]["macro_f1"] for k in all_valid),
                scores["cmma_train"]["correct"])
        alternatives.append({"profile": profile, "stages": stages, "after": scores,
                             "standalone": {k: prior.compact(groups[k], p) for k, p in probabilities.items()}})
        if best is None or rank > best:
            best, selected = rank, {"model": model, "routes": rules, "development": {"anchor": anchor, "after": scores,
                                                                                   "stages": stages}}
    return {"policy": selected, "screen": alternatives}


def merge_training(train, addition):
    for field in ("whole", "windows", "anchor", "eligible", "observed_pair", "modal", "visual",
                  "visual_quality", "acoustic", "acoustic_reliability", "acoustic_pair", "truth", "sources"):
        train[field] = np.concatenate((train[field], addition[field]), axis=0)
    group_indices(train)


def fit(args):
    from scripts import prepare_chsims_teacher_segment_acoustics as observe

    ac_policy, repair_model = (read_json(path) for path in (args.previous_acoustic_model, args.repair_model))
    pins = {"development_sha256": sha_file(args.development), "prior_model_sha256": sha_file(args.visual_model),
            "previous_corroborated_model_sha256": sha_file(args.repair_model),
            "acoustic_development_sha256": sha_file(args.acoustic_development),
            "supplemental_development_sha256": sha_file(args.visual_development)}
    if any(ac_policy[key] != val for key, val in pins.items()):
        raise ValueError("Temporal training requires the same source-verified baseline inputs")
    data = dynamic.load_development(args.development, args.visual_model, args.visual_development)
    observe.attach_development(data, args.development,
                               args.acoustic_development.with_name("development-acoustic-jobs.json"),
                               args.acoustic_development)
    repair_policy = repair_model["arms"][repair.REPAIR]["policy"]
    # Compute the old repair anchor cross-fold before putting its values into the new network.
    anchors = acoustic.replay_repair(data, repair_policy)
    groups = {}
    for name, rows in data.items():
        groups[name] = group_indices({**feature_inputs(rows, anchors[name]["prior"]),
                                      "truth": rows["truth"], "sources": rows["sources"]})
    groups["chsims_valid"]["base_seen_source"] = data["chsims_valid"]["base_seen_source"]
    extra_info = None
    if args.extra_development is not None:
        from scripts import prepare_cmma_temporal_sources as extra

        additions, extra_info = extra.read_temporal_development(args.extra_development)
        extra_info = {**extra_info, "source_hard_example_counts": {}}
        used = set(np.concatenate([x["sources"] for x in groups.values()]))
        for name in ("train", "valid"):
            raw = additions[name]
            if not len(raw["truth"]) or set(raw["sources"]) & used:
                raise ValueError("The new author-train reserve must be source-disjoint from previous development")
            used.update(raw["sources"])
            item = group_indices({**feature_inputs(raw, repair.infer(raw, repair_policy)),
                                  "sources": raw["sources"], "truth": raw["truth"]})
            hard = hard_examples(item["anchor"], item["truth"]) & item["eligible"]
            extra_info["source_hard_example_counts"][name] = {
                label: {"labeled": int((item["truth"] == j).sum()),
                        "physically_complete": int(((item["truth"] == j) & item["eligible"]).sum()),
                        "hard": int(((item["truth"] == j) & hard).sum())}
                for j, label in enumerate(LABELS)
            }
            if name == "train":
                merge_training(groups["cmma_train"], item)
            else:
                groups["cmma_valid_extra"] = item
    output = {}
    for name in MODES:
        output[name] = fit_mode(groups, ordered=name == ORDERED)
        v = output[name]["policy"]
        print(name, "routes", [r["source"] * 10 + r["target"] for r in v["routes"]],
              {k: (m["correct"], m["recall_hits"]) for k, m in v["development"]["after"].items()}, flush=True)
    save_json(args.output, {**pins, "implementation": sha_file(Path(__file__)), "arms": output,
                           "previous_acoustic_model_sha256": sha_file(args.previous_acoustic_model),
                           "previous_dynamic_model_sha256": ac_policy["previous_dynamic_model_sha256"],
                           "acoustic_model_identity": ac_policy["acoustic_model_identity"],
                           "development_groups": {k: {"n": len(v["truth"]), "sources": len(np.unique(v["sources"])),
                                                       "paired_window_rows": int(v["observed_pair"].sum())}
                                                  for k, v in groups.items()},
                           "additional_development": extra_info,
                           "additional_development_sha256": sha_file(args.extra_development) if args.extra_development else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "visual-model", "visual-development", "acoustic-development", "repair-model",
                "previous-acoustic-model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--extra-development", type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        torch.set_num_threads(2)
        fit(parser.parse_args())


if __name__ == "__main__":
    main()
