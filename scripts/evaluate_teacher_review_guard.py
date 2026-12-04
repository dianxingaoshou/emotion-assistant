"""Learn and test a source-separated, direction-specific review guard."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emotion_assistant import teacher_model_review as model
from scripts.benchmark_chsims_teacher import save_json
from scripts.chsims_teacher_data import sha_file
from scripts.evaluate_teacher_model_review import (
    BASELINE, LABELS, MODES, SOURCE_TAPE_HASH, key, metric, read_rows,
)


EVIDENCE = ("av_support_previous", "av_polarity_conflict", "av_disagree", "other")
CONTEXTS = (EVIDENCE, EVIDENCE[1:], EVIDENCE[1:3], ("av_polarity_conflict",), ("av_disagree",), ("other",))


def examples(rows, gold, mode):
    for row in rows:
        packet = row["packet"]
        proposal = model.comparative_proposal(packet, row["review"], mode)
        if proposal is not None:
            label, _, features, direction, evidence = proposal
            truth = gold[key(row)]
            yield {"source": row["source"], "truth": truth, "features": features, "direction": direction,
                   "evidence": evidence, "gain": int(truth == label) - int(truth == packet["label"])}


def scores(rows, head):
    return [(row, model.adoption_score(row["features"], head)) for row in rows]


def support(rows, threshold):
    selected = [row for row, score in rows if score >= threshold]
    repairs = {row["source"] for row in selected if row["gain"] > 0}
    harm = sum(row["gain"] < 0 for row in selected)
    return len(repairs), harm, sum(row["gain"] for row in selected)


def learn_head(train, valid):
    from sklearn.linear_model import LogisticRegression

    decisive = [row for row in train if row["gain"]]
    target = [int(row["gain"] > 0) for row in decisive]
    if len(set(target)) != 2 or not valid:
        return None
    counts = Counter(row["source"] for row in decisive)
    learner = LogisticRegression(C=.4)
    learner.fit([row["features"] for row in decisive], target,
                sample_weight=[1. / counts[row["source"]] for row in decisive])
    head = {"weights": learner.coef_[0].tolist(), "intercept": float(learner.intercept_[0])}
    fitted, checked = scores(train, head), scores(valid, head)
    directions = {}
    for direction in sorted({row["direction"] for row in valid}):
        choices = []
        for context in CONTEXTS:
            group_train = [(row, score) for row, score in fitted
                           if row["direction"] == direction and row["evidence"] in context]
            group_valid = [(row, score) for row, score in checked
                           if row["direction"] == direction and row["evidence"] in context]
            edges = sorted({score for _, score in (*group_train, *group_valid)})
            thresholds = ([edges[0], *((left + right) / 2 for left, right in zip(edges, edges[1:]))]
                          if edges else [])
            for threshold in thresholds:
                train_sources, _, train_gain = support(group_train, threshold)
                valid_sources, harmed, valid_gain = support(group_valid, threshold)
                if train_sources >= 2 and train_gain > 0 and valid_gain > 0 and harmed == 0:
                    rank = (valid_sources, valid_gain, len(context), train_gain, threshold)
                    choices.append((rank, threshold, context, train_sources, valid_sources, valid_gain))
        if choices:
            _, threshold, context, train_sources, valid_sources, gain = max(choices)
            directions[direction] = {"threshold": threshold, "evidence": list(context), "train_sources": train_sources,
                                     "validation_sources": valid_sources, "validation_gain": gain}
    return {**head, "directions": directions} if directions else None


def fit(development, gold, test_sources):
    by_split = {split: [row for row in development if row["split"] == split] for split in ("train", "valid")}
    sources = {split: {row["source"] for row in rows} for split, rows in by_split.items()}
    if sources["train"] & sources["valid"] or any(group & test_sources for group in sources.values()):
        raise ValueError("Source overlap in comparative guard calibration")
    heads = {mode: {} for mode in MODES}
    for condition in sorted({row["condition"] for row in development}):
        subsets = {split: [row for row in rows if row["condition"] == condition] for split, rows in by_split.items()}
        for mode in MODES:
            head = learn_head(*(list(examples(subsets[split], gold, mode)) for split in ("train", "valid")))
            if head is not None:
                heads[mode][condition] = head
    return {"version": 2, "heads": heads, "development_sources": {k: len(v) for k, v in sources.items()}}


def compare(cohorts, reviews, policies):
    replies = {key(row): row for row in reviews}
    total_gold, total_base, aggregate = [], [], {name: [] for name in
        ("baseline", "desktop", "unfiltered", "original_guard", "comparative_evidence", "comparative_targeted")}
    groups = {}
    for group, cohort in cohorts.items():
        cases = groups[group] = {}
        truth = [LABELS[i] for i in cohort["truth"]]
        lookup = "official" if group == "unseen_sources" else group
        for condition, arms in cohort["cases"].items():
            baseline = [LABELS[i] for i in arms[BASELINE]]
            inferred = {name: [] for name in aggregate}
            proposals = [replies.get((lookup, identifier, condition)) for identifier in cohort["id"]]
            for i, (current, row) in enumerate(zip(baseline, proposals, strict=True)):
                names = {name: current for name in inferred}
                names["desktop"] = LABELS[arms["desktop_base_v1"][i]]
                if row:
                    packet, review = row["packet"], row["review"]
                    if packet["label"] != current:
                        raise ValueError(f"Baseline label differs from the frozen tape for {row['id']}")
                    raw = model.proposal_features(packet, review, "targeted")
                    names["unfiltered"] = raw[0] if raw else current
                    for name, mode, policy in (("original_guard", "targeted", policies["previous"]),
                                               ("comparative_evidence", "evidence", policies["new"]),
                                               ("comparative_targeted", "targeted", policies["new"])):
                        accepted = model.select(packet, review, mode, policy)
                        names[name] = accepted[0] if accepted else current
                for name, label in names.items():
                    inferred[name].append(label)
            cases[condition] = {name: metric(truth, baseline, outcome) for name, outcome in inferred.items()}
            if group != "unseen_sources" and condition == "complete":
                total_gold.extend(truth)
                total_base.extend(baseline)
                for name, outcome in inferred.items():
                    aggregate[name].extend(outcome)
    pooled = {name: metric(total_gold, total_base, outcome) for name, outcome in aggregate.items()}
    return {"groups": groups, "complete_pooled": pooled}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "score"))
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime, output = args.runtime.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    studies = runtime / "qwen-model-review/full-study"
    inputs = runtime / "omni-evidence-review"
    policy_path = output / "comparative-policy.json"
    if args.phase == "fit":
        development_path = studies / "development.jsonl"
        label_path = inputs / "development-labels.jsonl"
        test_sources = {r["source"] for r in read_rows(inputs / "test-jobs.jsonl")}
        labels = {key(row): row["label"] for row in read_rows(label_path)}
        policy = fit(read_rows(development_path), labels, test_sources)
        policy["provenance"] = {"development": sha_file(development_path), "labels": sha_file(label_path)}
        save_json(policy_path, policy)
        print(json.dumps(policy, ensure_ascii=False))
        return
    tape = runtime / "segment-supervision/predictions.json"
    if sha_file(tape) != SOURCE_TAPE_HASH:
        raise ValueError("Unexpected frozen evaluation tape")
    cohorts = json.loads(tape.read_text("utf-8"))["cohorts"]
    policy = json.loads(policy_path.read_text("utf-8"))
    previous = json.loads((studies / "study-policy.json").read_text("utf-8"))
    result = compare(cohorts, read_rows(studies / "test.jsonl"), {"new": policy, "previous": previous})
    result["policy_sha256"] = sha_file(policy_path)
    save_json(output / "metrics.json", result)
    print(json.dumps(result["complete_pooled"], ensure_ascii=False))


if __name__ == "__main__":
    main()
