"""Train complete-clip review with human-labeled short-utterance supervision."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_source_signal as signal
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file


previous = signal.previous
temporal = previous.temporal
ARM = "cmma_segment_supervised"
WHOLE_ONLY = "cmma_segment_supervised_whole_only"
UNORDERED = "cmma_segment_supervised_unordered"
MODES = (ARM, WHOLE_ONLY, UNORDERED)
N, U, P = range(3)
ROUTES = ((N, U), (P, U), (U, N), (U, P))


def observations(streams):
    view = temporal.feature_inputs(streams, streams["prior"])
    audio_available = view["windows"][:, :, 11:13].any(axis=2)
    visual_available = view["windows"][:, :, 3] > 0.
    duration_features = view["windows"][:, :, :-1]
    return {"whole": view["whole"], "windows": duration_features, "eligible": view["eligible"],
            "timed": audio_available.all(axis=1) | visual_available.all(axis=1),
            "audio": audio_available, "visual": visual_available}


def normalize(values, scaling):
    return np.clip((values - scaling["center"]) / scaling["scale"], -6., 6.)


def local_posterior(windows, local):
    values = normalize(windows, local["scaling"])
    return signal.head_scores(values.reshape(-1, values.shape[-1]), local["head"]).reshape(*values.shape[:-1], 3)


def pair_design(windows, local, ordered):
    probabilities = local_posterior(windows, local)
    change = windows[:, 1] - windows[:, 0]
    shift = probabilities[:, 1] - probabilities[:, 0]
    return np.column_stack((windows.mean(1), change if ordered else abs(change),
                            probabilities.mean(1), shift if ordered else abs(shift)))


def pair_posterior(windows, local, pair, ordered):
    matrix = normalize(pair_design(windows, local, ordered), pair["scaling"])
    return signal.head_scores(matrix, pair["head"])


def design(info, mode, local, pair):
    windows = info["windows"]
    mean = windows.mean(1)
    difference = windows[:, 1] - windows[:, 0]
    if mode == UNORDERED:
        difference = abs(difference)
    matrix = [info["whole"], mean, difference]
    if local is not None:
        chances = local_posterior(windows, local)
        present = info["audio"] | info["visual"]
        chances = np.where(present[:, :, None], chances, 0.)
        delta = chances[:, 1] - chances[:, 0]
        matrix.extend((chances.mean(1), abs(delta) if mode == UNORDERED else delta))
        if pair is not None:
            endpoint = pair_posterior(windows, local, pair, mode != UNORDERED)
            matrix.append(np.where(present.all(1)[:, None], endpoint, 0.))
    return np.column_stack(matrix)


def change(rule, raw, prior, eligible):
    source, target = rule["from"], rule["to"]
    selected = (eligible & (temporal.prior.choices(prior) == source) & (raw.argmax(1) == target)
                & (raw[:, target] >= rule["confidence"])
                & (raw[:, target] - raw[:, source] >= rule["support"])
                & (prior[:, source] - prior[:, target] <= rule["old_margin"]))
    mixed = (1. - rule["weight"]) * prior + rule["weight"] * raw
    return np.where(selected[:, None] & (mixed.argmax(1) == target)[:, None], mixed, prior)


def infer(policy, streams, previous_probs):
    if not policy["rules"]:
        return np.array(previous_probs, copy=True)
    info = observations(streams)
    values = normalize(design(info, policy["mode"], policy["local"], policy["pair"]), policy["scaling"])
    raw = signal.head_scores(values, policy["head"])
    return predict_routes(policy["rules"], raw, previous_probs, info["eligible"] & info["timed"])


def predict_routes(rules, raw, prior, eligible):
    result = np.array(prior, copy=True)
    for rule in rules:
        updated = change(rule, raw, prior, eligible)
        switched = temporal.prior.choices(updated) != temporal.prior.choices(prior)
        result[switched] = updated[switched]
    return result


def read_development(runtime):
    from scripts import prepare_chsims_teacher_segment_acoustics as sound
    from scripts import prepare_cmma_temporal_sources as addon

    paths = {"development": runtime / "cmma-desktop-visual-development/development.json",
             "visual": runtime / "cmma-window-vision/visual-confirmation.json",
             "visual_supplement": runtime / "cmma-dynamic-neutral-development/development-visual-evidence.json",
             "acoustic": runtime / "cmma-segment-acoustic-development/development-acoustic-evidence.json",
             "additional": runtime / "cmma-temporal-development/temporal-development.json",
             "repair": runtime / "cmma-corroborated-guard/corroborated-policy.json",
             "temporal": runtime / "cmma-temporal-head/temporal-head-policy.json",
             "polarity": runtime / "cmma-temporal-polarity/temporal-polarity-policy.json",
             "transition": runtime / "cmma-transition-review/transition-policy.json",
             "source_signal": runtime / "cmma-source-signal/source-signal-policy.json",
             "source_predictions": runtime / "cmma-source-signal/development-predictions.json"}
    direct = read_json(paths["source_signal"])
    if direct["development_predictions_sha256"] != sha_file(paths["source_predictions"]):
        raise ValueError("The prior source signal's development reference changed")
    stages = temporal.dynamic.load_development(paths["development"], paths["visual"], paths["visual_supplement"])
    sound.attach_development(stages, paths["development"], paths["acoustic"].with_name("development-acoustic-jobs.json"), paths["acoustic"])
    additions, _ = addon.read_temporal_development(paths["additional"])
    old_predictions = read_json(paths["source_predictions"])
    repair = read_json(paths["repair"])["arms"][temporal.repair.REPAIR]["policy"]
    ordered = read_json(paths["temporal"])["arms"][temporal.ORDERED]["policy"]
    polarity = read_json(paths["polarity"])["arms"][previous.polarity.ARM]["policy"]
    transition = read_json(paths["transition"])["arms"][previous.ARM]["policy"]
    dataset_rows = read_json(paths["development"])["cohorts"]["cmma_train"]["rows"]
    train_catalog = {row["id"]: row["dataset"] for row in dataset_rows}
    train_catalog.update({identifier: "cmma-temporal-development/train" for identifier in additions["train"]["ids"]})
    groups = {}
    for name, split in {"cmma_train": [stages["cmma_train"], additions["train"]],
                        "cmma_valid": [stages["cmma_valid"]], "cmma_valid_extra": [additions["valid"]],
                        "chsims_valid": [stages["chsims_valid"]]}.items():
        converted = [{**observations(item), **{k: item[k] for k in ("ids", "truth", "sources", "base_seen_source")}}
                     for item in split]
        row = {k: np.concatenate([v[k] for v in converted]) for k in converted[0]}
        groups[name] = row
        if name == "cmma_train":
            continue
        raw = split[0]
        location = [runtime / "full"] if name == "chsims_valid" else sorted(runtime.glob("cmma-*development*/valid"))
        features = signal.load_features(raw["ids"], location)
        earlier = previous.infer(raw, transition, repair, ordered, polarity)
        row["prior"] = signal.infer(direct["arms"][signal.ARM]["policy"], raw, earlier, features)
        registered = old_predictions[name]
        if (row["ids"].tolist() != registered["ids"] or row["truth"].tolist() != registered["truth"]
                or temporal.prior.choices(row["prior"]).tolist() != registered[signal.ARM]["candidate"]):
            raise ValueError("Source signal development decisions did not replay")
    partitions = [set(item["sources"]) for item in groups.values()]
    if any(a & b for i, a in enumerate(partitions) for b in partitions[i+1:]):
        raise ValueError("The training and validation source sets overlap")
    return groups, train_catalog, {key: sha_file(path) for key, path in paths.items()}


def local_fit(receipt):
    train = receipt["splits"]["train"]
    x = np.asarray([row["window"] for row in train])
    y = np.asarray([row["class"] for row in train])
    groups = np.asarray([row["source"] for row in train])
    standard = signal.fit_scaler(x, np.ones(len(x), dtype=bool))
    x = normalize(x, standard)
    head = signal.train_head(x, y, groups, c=.18)
    local = {"scaling": standard, "head": head}
    diagnostics = {}
    for name, split in receipt["splits"].items():
        window = np.asarray([row["window"] for row in split])
        truth = np.asarray([row["class"] for row in split])
        values = local_posterior(window, local)
        diagnostics[name] = signal.compact(truth, values, np.asarray([row["source"] for row in split]))
    return local, diagnostics


def pair_fit(receipt, local, ordered):
    def arrays(records):
        return (np.asarray([[row["early"]["window"], row["late"]["window"]] for row in records]),
                np.asarray([row["late"]["class"] for row in records], dtype=int),
                np.asarray([row["source"] for row in records]))

    train, gold, source = arrays(receipt["pairs"]["train"])
    if len(gold) == 0 or min(np.bincount(gold, minlength=3)) < 3:
        return None, {"fitted": False, "training_labels": np.bincount(gold, minlength=3).tolist()}
    values = pair_design(train, local, ordered)
    scaling = signal.fit_scaler(values, np.ones(len(values), dtype=bool))
    head = signal.train_head(normalize(values, scaling), gold, source, c=.08)
    model = {"scaling": scaling, "head": head}
    validation, expected, groups = arrays(receipt["pairs"]["validation"])
    report = {"fitted": True, "training_rows": len(gold), "training_sources": len(set(source)),
              "training_labels": np.bincount(gold, minlength=3).tolist()}
    if len(expected):
        report["validation"] = signal.compact(expected, pair_posterior(validation, local, model, ordered), groups)
    return model, report


def protect(after, before):
    return (after["correct"] >= before["correct"] and after["macro_f1"] + 1.e-12 >= before["macro_f1"]
            and after["source_accuracy"] + 1.e-12 >= before["source_accuracy"]
            and np.all(np.asarray(after["recall_counts"]) >= before["recall_counts"]))


def validated_model(groups, mode, local, pair):
    train = groups["cmma_train"]
    used = train["eligible"] & train["timed"]
    matrix = {name: design(item, mode, local, pair) for name, item in groups.items()}
    scaling = signal.fit_scaler(matrix["cmma_train"], used)
    matrix = {name: normalize(values, scaling) for name, values in matrix.items()}
    validation = {k: dict(v) for k, v in groups.items() if k != "cmma_train"}
    ch = validation["chsims_valid"]
    include = ~ch["base_seen_source"]
    validation["chsims_unseen"] = {k: value[include] for k, value in ch.items()}
    matrix["chsims_unseen"] = matrix["chsims_valid"][include]
    def score(prediction):
        return {k: signal.compact(v["truth"], prediction[k], v["sources"]) for k, v in validation.items()}
    start = {k: item["prior"] for k, item in validation.items()}
    before = score(start)
    best, tested, feasible = None, 0, 0
    for c in (.025, .12, .6, 3.):
        head = signal.train_head(matrix["cmma_train"][used], train["truth"][used], train["sources"][used], c)
        raw = {k: signal.head_scores(matrix[k], head) for k in validation}
        rules, result, current = [], start, before
        for old, new in ROUTES:
            chosen = None
            for conf, support, margin, weight in product((.45, .55, .65, .78, .9), (.07, .18, .32),
                                                         (.16, .32, .55, .8, 1.), (.58, .78, 1.)):
                rule = {"from": old, "to": new, "confidence": conf, "support": support,
                        "old_margin": margin, "weight": weight}
                next_scores = {k: predict_routes([*rules, rule], raw[k], start[k], item["eligible"] & item["timed"])
                               for k, item in validation.items()}
                tested += 1
                if all(np.array_equal(next_scores[k], result[k], equal_nan=True) for k in validation):
                    continue
                metrics = score(next_scores)
                if not all(protect(metrics[k], current[k]) for k in validation):
                    continue
                names = [name for name in validation if name != "chsims_unseen"]
                delta = sum(metrics[k]["correct"] - current[k]["correct"] for k in names)
                if delta <= 0:
                    continue
                feasible += 1
                rank = (delta, sum(metrics[k]["macro_f1"] for k in names), -margin, conf)
                if chosen is None or rank > chosen[0]:
                    chosen = (rank, rule, next_scores, metrics)
            if chosen:
                _, rule, result, current = chosen
                rules.append(rule)
        rank = (sum(v["correct"] for k, v in current.items() if k != "chsims_unseen"),
                sum(v["macro_f1"] for k, v in current.items() if k != "chsims_unseen"), -len(rules), -c)
        if best is None or rank > best[0]:
            best = (rank, rules, result, current, head, c, raw)
    _, rules, result, after, head, c, raw = best
    development = {"before": before, "after": after, "tried": tested, "feasible": feasible,
                   "train_complete_dual_window": int(used.sum()), "train_sources": len(set(train["sources"][used])),
                   "train_labels": np.bincount(train["truth"][used], minlength=3).tolist(),
                   "raw_formula_c": c, "timed_validation": {k: int((v["eligible"] & v["timed"]).sum()) for k, v in validation.items()}}
    return {"policy": {"mode": mode, "scaling": scaling, "head": head, "local": local, "pair": pair, "rules": rules},
            "development": development}, result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "supervision", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        groups, _, hashes = read_development(args.runtime)
        receipt = read_json(args.supervision)
        if receipt["training_provenance_sha256"] != hashes["development"] or receipt["scope"] != "author_labeled_utterances":
            raise ValueError("Unknown local author-label evidence")
        for name, allowed in (("train", "cmma_train"), ("validation", "cmma_valid")):
            sources = set(groups[allowed]["sources"])
            if name == "validation":
                sources.update(groups["cmma_valid_extra"]["sources"])
            if any(row["id"].split("/")[0] != row["source"] or row["source"] not in sources
                   for row in receipt["splits"][name]):
                raise ValueError("A shorter utterance crosses a development source boundary")
            if any(pair["source"] not in sources or pair["early"]["source"] != pair["source"]
                   or pair["late"]["source"] != pair["source"] for pair in receipt["pairs"][name]):
                raise ValueError("An adjacent utterance crosses a development source boundary")
        local, diagnostics = local_fit(receipt)
        arms = {}
        for mode in MODES:
            chosen_local = None if mode == WHOLE_ONLY else local
            pair, pair_audit = pair_fit(receipt, local, mode != UNORDERED) if chosen_local else (None, None)
            arm, _ = validated_model(groups, mode, chosen_local, pair)
            arm["development"]["adjacent_endpoint"] = pair_audit
            arms[mode] = arm
            print(mode, arm["policy"]["rules"], {k: m["correct"] for k, m in arm["development"]["after"].items()}, flush=True)
        save_json(args.output, {"implementation": sha_file(Path(__file__)), "development_inputs": hashes,
                                "utterance_receipt_sha256": sha_file(args.supervision), "utterance_diagnostics": diagnostics,
                                "supervision_type": "author_labels_for_original_short_utterances", "arms": arms})
        print("Frozen", sha_file(args.output), flush=True)


if __name__ == "__main__":
    main()
