"""Measure complementary lexical evidence from additional utterances in training conversations."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import unicodedata

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_transition_review as transition
from scripts import prepare_chsims_teacher_segment_acoustics as audio
from scripts import prepare_cmma_temporal_sources as extra
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS


ARM = "cmma_source_lexical"
U = LABELS.index("neutral")


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text or "").casefold() if c.isalnum())


def author_rows(path, sources):
    with path.open(encoding="gb18030", newline="") as stream:
        return {f"{row['ConversationID']}/{row['UtteranceID']}": (row["Utterance"], LABELS.index(row["Sentiment"]))
                for row in csv.DictReader(stream) if row["ConversationID"] in sources and row["Sentiment"] in LABELS}


def vectorizer(vocabulary=None):
    return TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True,
                           min_df=2, lowercase=False, vocabulary=vocabulary)


def fit_text(records):
    ids = sorted(records)
    values = [normalized(records[key][0]) for key in ids]
    labels = np.array([records[key][1] for key in ids])
    sources = [key.split("/")[0] for key in ids]
    source_size = Counter(sources)
    class_size = np.bincount(labels, minlength=len(LABELS))
    # Preserve individual words and short negations while limiting dominant conversations and classes.
    weights = np.array([(source_size[s] * class_size[y]) ** -.5 for s, y in zip(sources, labels, strict=True)])
    encoder = vectorizer()
    design = encoder.fit_transform(values)
    model = LogisticRegression(C=4., max_iter=500, solver="lbfgs")
    model.fit(design, labels, sample_weight=weights / weights.mean())
    if list(model.classes_) != list(range(len(LABELS))):
        raise ValueError("Training records must contain three sentiments")
    return {"terms": encoder.get_feature_names_out().tolist(), "idf": encoder.idf_.tolist(),
            "coef": model.coef_.tolist(), "intercept": model.intercept_.tolist()}


def text_probability(model, texts):
    encoder = vectorizer(model["terms"])
    encoder.idf_ = np.asarray(model["idf"])
    design = encoder.transform([normalized(text) for text in texts])
    return softmax(design @ np.asarray(model["coef"]).T + np.asarray(model["intercept"]), axis=1)


def blend(policy, texts, scores, previous, eligible):
    output = np.array(previous, copy=True)
    active = np.asarray(eligible, dtype=bool) & np.isfinite(previous).all(1)
    active &= np.array([len(normalized(value)) >= policy["min_characters"] for value in texts])
    active &= scores.max(1) >= policy["confidence"]
    w = policy["weight"]
    output[active] = previous[active] * (1. - w) + scores[active] * w
    return output


def predict(policy, asr_strings, previous_probs, eligible):
    return blend(policy["blend"], asr_strings, text_probability(policy["model"], asr_strings), previous_probs, eligible)


def measures(truth, predictions):
    cm = confusion_matrix(truth, predictions, labels=np.arange(len(LABELS)))
    hits = cm.diagonal()
    f1 = np.divide(2. * hits, cm.sum(0) + cm.sum(1), out=np.zeros(3), where=(cm.sum(0) + cm.sum(1)) > 0)
    return {"n": int(cm.sum()), "correct": int(hits.sum()), "accuracy": float(hits.sum() / cm.sum()),
            "hits": hits.tolist(), "macro_f1": float(f1.mean()), "confusion": cm.tolist()}


def edit_count(a, b):
    prior = list(range(len(b) + 1))
    for i, token in enumerate(a, start=1):
        row = [i]
        for j, other in enumerate(b, start=1):
            row.append(min(1 + row[-1], 1 + prior[j], prior[j-1] + (token != other)))
        prior = row
    return prior[-1]


def read_asr(runtime, rows):
    out = []
    for row in rows:
        with np.load(runtime / row["dataset"] / "media" / (row["id"] + ".npz"), allow_pickle=False) as cache:
            out.append(json.loads(cache["info"].item())["text"] or "")
    return out


def validation(runtime, development, extra_dev):
    base = transition.temporal.dynamic.load_development(
        development, runtime / "cmma-window-vision/visual-confirmation.json",
        runtime / "cmma-dynamic-neutral-development/development-visual-evidence.json")
    sound = runtime / "cmma-segment-acoustic-development/development-acoustic-evidence.json"
    audio.attach_development(base, development, sound.with_name("development-acoustic-jobs.json"), sound)
    addons, _ = extra.read_temporal_development(extra_dev)
    extra_raw = read_json(extra_dev)["splits"]
    original = read_json(development)["cohorts"]
    def additional(split):
        return [{"id": uid, "source": uid.split("/")[0], "dataset": "cmma-temporal-development/" + split,
                 "truth": int(y)} for uid, y in zip(extra_raw[split]["ids"], extra_raw[split]["truth"], strict=True)]
    seeds = original["cmma_train"]["rows"] + additional("train")
    groups = {k: (original[k]["rows"], base[k]) for k in ("cmma_valid", "chsims_valid")}
    groups["cmma_valid_extra"] = (additional("valid"), addons["valid"])
    def policy(filename, name):
        return read_json(runtime / filename)["arms"][name]["policy"]
    repair = policy("cmma-corroborated-guard/corroborated-policy.json", transition.temporal.repair.REPAIR)
    order = policy("cmma-temporal-head/temporal-head-policy.json", transition.temporal.ORDERED)
    previous = policy("cmma-temporal-polarity/temporal-polarity-policy.json", transition.polarity.ARM)
    predecessor = read_json(runtime / "cmma-transition-review/transition-policy.json")["arms"][transition.ARM]
    reference = transition.temporal.acoustic.replay_repair(base, repair)["cmma_valid"]
    existing = [reference["modal"][:, q] for q in range(3)] + [reference["base"]]
    existing += [reference["windows"][:, q] for q in (0, 1)]
    sound = transition.temporal.acoustic.sound_arrays(reference["acoustic_window_records"])["scores"]
    def any_neutral(arrays):
        return np.any([np.isfinite(a).all(1) & (np.argmax(a, axis=1) == U) for a in arrays], axis=0)
    eo, so = any_neutral(existing), any_neutral(sound.reshape(len(sound), -1, 3).transpose(1, 0, 2))
    old = reference["prior"].argmax(1)
    categories = np.select([old == U, eo, so], ["anchor_neutral", "prior_top", "sound_only"], default="none")
    output = {}
    for group, (rows, stream) in groups.items():
        pred = transition.infer(stream, predecessor["policy"], repair, order, previous)
        truth = np.array([r["truth"] for r in rows])
        if not np.array_equal(truth, stream["truth"]):
            raise ValueError("Validation identifiers and truth differ")
        mask = stream["eligible"] & np.isfinite(pred).all(1)
        labels = transition.prior.choices(pred)
        cm = np.bincount(4 * truth + np.where(labels < 0, 3, labels), minlength=12).reshape(3, 4)
        if cm.tolist() != predecessor["development"]["after"][group]["confusion"]:
            raise ValueError(f"Could not replay the previous development baseline in {group}: {cm.tolist()}")
        output[group] = {"rows": rows, "texts": read_asr(runtime, rows), "old": pred, "eligible": mask,
                         "truth": truth, "strict": ~stream["base_seen_source"] if group == "chsims_valid" else mask}
    return seeds, output, categories


def text_comparison(data, author, seed_model, model):
    ids = [row["id"] for row in data["rows"]]
    labels = data["truth"]
    if [author[uid][1] for uid in ids] != labels.tolist():
        raise ValueError("Transcript and validation label belong to different clips")
    asr, human = data["texts"], [author[uid][0] for uid in ids]
    pairs = [(normalized(a), normalized(b)) for a, b in zip(human, asr, strict=True)]
    usable = [(a, b) for a, b in pairs if a]
    fields = {"n": len(ids), "nonempty_reference": len(usable), "empty_asr": sum(not b for _, b in pairs),
              "identical_normalized": sum(a == b for a, b in pairs),
              "edited_characters": sum(edit_count(a, b) for a, b in usable),
              "reference_characters": sum(len(a) for a, _ in usable), "class_order": list(LABELS)}
    for name, head in (("one_utterance_per_seed", seed_model), ("all_training_dialogue", model)):
        a, b = [text_probability(head, x).argmax(1) for x in (asr, human)]
        fields[name] = {"asr": measures(labels, a), "reference": measures(labels, b),
                        "asr_only_correct": int(((a == labels) & (b != labels)).sum()),
                        "reference_only_correct": int(((b == labels) & (a != labels)).sum())}
    return fields


def select(data, model):
    for item in data.values():
        item["lex"] = text_probability(model, item["texts"])
    masks = [(name, item, item["eligible"]) for name, item in data.items()]
    masks.append(("chsims_strict", data["chsims_valid"], data["chsims_valid"]["eligible"] & data["chsims_valid"]["strict"]))
    def score(policy):
        results = {}
        for name, item, mask in masks:
            probs = blend(policy, item["texts"], item["lex"], item["old"], mask)
            results[name] = measures(item["truth"][mask], probs[mask].argmax(1))
        return results
    rule = {"weight": 0., "confidence": 0., "min_characters": 1}
    before = score(rule)
    best, incumbent, passed = (0., 0., 0.), before, 0
    # Validation strata use disjoint training sources; require per-stratum macro-F1
    # and count protection, with at most one lost example per class in each stratum.
    for w in (.15, .30, .45, .60):
        for confidence in (.48, .60, .72, .84):
            for length in (2, 5):
                trial = {"weight": w, "confidence": confidence, "min_characters": length}
                metrics = score(trial)
                if any(m["correct"] < before[k]["correct"] or m["macro_f1"] < before[k]["macro_f1"] - 1e-12
                       or min(np.array(m["hits"]) - before[k]["hits"]) < -1 for k, m in metrics.items()):
                    continue
                passed += 1
                macro = np.mean([metrics[k]["macro_f1"] - before[k]["macro_f1"] for k in data])
                acc = np.mean([metrics[k]["accuracy"] - before[k]["accuracy"] for k in data])
                key = (macro, acc, -w)
                if key > best:
                    best, rule, incumbent = key, trial, metrics
    return rule, {"before": before, "after": incumbent, "safe_grid": passed, "grid_total": 32}


def run(runtime, folder):
    dev = runtime / "cmma-desktop-visual-development/development.json"
    additional = runtime / "cmma-temporal-development/temporal-development.json"
    seeds, groups, strata = validation(runtime, dev, additional)
    sources = {r["source"] for r in seeds}
    valid_sources = {x["source"] for g in groups.values() for x in g["rows"]}
    if sources & valid_sources or any(r["dataset"].split("/")[-1] != "train" for r in seeds):
        raise ValueError("Only frozen training conversations may supply lexical supervision")
    manual = runtime / "cmma-review-development"
    train = author_rows(manual / "author-train.csv", sources)
    seed_only = {r["id"]: train[r["id"]] for r in seeds}
    if any(seed_only[r["id"]][1] != r["truth"] for r in seeds):
        raise ValueError("The training source manifest must agree with author labels")
    seed_head, head = fit_text(seed_only), fit_text(train)
    # Enforce exclusion before accessing held-development reference transcripts.
    dev_reference = author_rows(manual / "author-dev.csv", valid_sources)
    extra_reference = author_rows(manual / "author-train.csv", valid_sources)
    oracle = {k: text_comparison(groups[k], reference, seed_head, head)
              for k, reference in (("cmma_valid", dev_reference), ("cmma_valid_extra", extra_reference))}
    selected, search = select(groups, head)
    folder.mkdir(parents=True, exist_ok=True)
    policy = {"arm": ARM, "implementation_sha256": sha_file(Path(__file__)), "labels": list(LABELS),
              "previous_policy_sha256": sha_file(runtime / "cmma-transition-review/transition-policy.json"),
              "development_sha256": sha_file(dev), "additional_sha256": sha_file(additional),
              "author_train_sha256": sha_file(manual / "author-train.csv"), "validation_sources_in_fit": 0,
              "training_sources": len(sources), "seed_count": len(seed_only), "training_utterances": len(train),
              "training_counts": np.bincount([row[1] for row in train.values()], minlength=3).tolist(),
              "blend": selected, "model": head}
    save_json(folder / "lexical-policy.json", policy)
    original = groups["cmma_valid"]
    rows = [{"id": row["id"], "eligible": bool(active), "truth": int(y), "prior_neutral_support": category,
             "lexical_choice": int(lab)} for row, active, y, category, lab in zip(
                original["rows"], original["eligible"], original["truth"], strata, original["lex"].argmax(1), strict=True)]
    old_counts = Counter(r["prior_neutral_support"] for r in rows if r["truth"] == U and r["eligible"])
    if old_counts != {"anchor_neutral": 66, "prior_top": 129, "sound_only": 75, "none": 118}:
        raise ValueError(f"Inconsistent prior development comparison {old_counts}")
    save_json(folder / "development-lexical-audit.json", {
        "policy_sha256": sha_file(folder / "lexical-policy.json"), "training_sources": len(sources),
        "training_utterances": len(train), "seed_utterances": len(seed_only), "blend": selected,
        "development_validation": search, "paired_asr_reference": oracle, "cmma_valid_rows": rows})
    print("Frozen lexical control", selected, "development", search, "paired references", oracle, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=2):
        run(args.runtime, args.output)
