"""Fit on source-disjoint development data and compare three teacher review modes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emotion_assistant import teacher_model_review as model
from scripts.benchmark_chsims_teacher import prepared, save_json
from scripts.chsims_teacher_data import sha_file
from scripts.desktop_teacher_runtime import configure
from scripts.teacher_model_evidence import ReviewMedia, WindowScorer, packet_for


MODES = ("evidence", "targeted")
BASELINE = "cmma_segment_supervised"
LABELS = (*model.LABELS, "abstain")
GAPS = {"text_gap": {"text"}, "audio_gap": {"audio"}, "visual_gap": {"visual"},
        "audio_visual_gap": {"audio", "visual"}, "synchronous_gap": {"text", "audio", "visual"},
        "audio_only_with_gap": {"audio"}}
SOURCE_TAPE_HASH = "89dab310c34060d78feb27de1baa8e1247967ab1ec921334393d4ca83792d6e3"


def read_rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def key(row):
    return row["group"], row["id"], row["condition"]


def archive(runtime, row):
    from scripts.chsims_teacher_robustness import CHANNEL, WHOLE

    # Only these registered roots may select a media cache.
    registered = Path(row["cache"])
    suffix = registered.parts[registered.parts.index("chsims-teacher") + 1:]
    cache = runtime.joinpath(*suffix).resolve()
    item = Path(row["id"])
    if not cache.is_relative_to(runtime) or item.is_absolute() or item.drive or ".." in item.parts:
        raise ValueError("Invalid registered media cache")
    condition = row["condition"]
    if condition == "no_evidence":
        return ReviewMedia({"duration_s": 0., "text": "", "frame_times": []}, np.empty(0), np.empty(0), ())
    info, pcm, video, _ = prepared(cache, item.as_posix())
    mask = WHOLE.get(condition, 2 if condition == "audio_only_with_gap" else 7)
    available = {name for name, bit in CHANNEL.items() if mask & bit}
    gaps = {}
    if condition in GAPS:
        with np.load(cache / "missing-evidence/inputs" / item.with_suffix(".npz"), allow_pickle=False) as raw:
            gap = json.loads(raw["info"].item())
            if gap["provenance"]["input"] != sha_file(cache / "media" / item.with_suffix(".npz")):
                raise ValueError("Masked archive does not match the complete data")
            affected = GAPS[condition]
            if "text" in affected:
                info["text"] = gap["joint_text" if condition == "synchronous_gap" else "text"]
            if "audio" in affected:
                pcm = raw["pcm"]
            if "visual" in affected:
                video, info["frame_times"] = raw["video"], gap["frame_times"]
            gaps = {modality: tuple(gap["gap"]) for modality in affected - {"text"}}
    return ReviewMedia(info, pcm, video, available, gaps)


def _signals(row):
    from scripts.chsims_teacher_robustness import CHANNEL, WHOLE

    # Scores must come from a feature receipt for this exact condition.
    mask = WHOLE.get(row["condition"], 2 if row["condition"] == "audio_only_with_gap" else 7)
    return [cue for modality, scores in row["modal_scores"].items()
            if mask & CHANNEL[modality]
            and (cue := model.signal(modality, modality, "冻结教师分路头", scores)) is not None]


def verify_masks(runtime, jobs):
    from scripts.chsims_teacher_robustness import CHANNEL, WHOLE

    chosen = {}
    for row in jobs:
        chosen.setdefault((row["group"], row["condition"]), row)
    results = []
    for (group, condition), row in chosen.items():
        media = archive(runtime, row)
        mask = WHOLE.get(condition, 2 if condition == "audio_only_with_gap" else 7)
        sources = {"text": media.text, "audio": media.audio, "visual": media.frames}
        if any(len(data) and not mask & CHANNEL[name] for name, data in sources.items()):
            raise ValueError(f"Masked channel exposed: {group}/{condition}")
        windows = media.windows()
        for window in windows:
            name = window["modality"]
            gap = media.gaps.get(name)
            if not mask & CHANNEL[name] or gap and window["start"] < gap[1] and window["end"] > gap[0]:
                raise ValueError(f"Inadmissible review window: {group}/{condition}")
        results.append({"group": group, "id": row["id"], "condition": condition, "windows": len(windows)})
    return results


def run_jobs(runtime, jobs, destination, limit):
    signature = ":".join(sha_file(path) for path in (Path(__file__), Path(model.__file__),
                                                     Path(__file__).with_name("teacher_model_evidence.py")))
    completed = {key(row): row for row in read_rows(destination) if row.get("signature") == signature
                 and row["review"]["status"] not in ("timeout", "unavailable", "service_error")} if destination.exists() else {}
    counts = Counter()
    outputs = []
    scorer = WindowScorer(runtime, runtime.parents[1] / "models",
                          runtime / "full/teacher-timeline/timeline-fusion.json")
    ordered = sorted(jobs, key=lambda row: hashlib.sha256("|".join(key(row)).encode()).digest())
    with destination.open("a", encoding="utf-8") as log:
        for row in ordered:
            preliminary = {"baseline": model.probabilities(row["baseline"]), "label": row["baseline_label"],
                           "signals": _signals(row)}
            if not model.should_review(preliminary):
                continue
            bucket = row["split"], row["group"]
            if limit and counts[bucket] >= limit:
                continue
            counts[bucket] += 1
            output = completed.get(key(row))
            if output is None:
                media = archive(runtime, row)
                packet = packet_for({"condition": row["condition"], "label": row["baseline_label"],
                                     "scores": row["baseline"]}, media, preliminary["signals"])
                reply = model.review(packet, "targeted", lambda window: scorer.observe(media, window))
                output = {**{name: row[name] for name in ("group", "id", "condition", "source", "split")},
                          "signature": signature, "packet": packet, "review": reply}
                # The cache keeps scores and evidence IDs. Quotes and transcripts are not needed by the gate.
                output["packet"]["utterance"] = ""
                for proposal in (reply["first"], reply["final"]):
                    if proposal is not None:
                        proposal["quote"] = bool(proposal["quote"])
                log.write(json.dumps(output, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
            outputs.append(output)
            if len(outputs) % 8 == 0:
                print(f"{destination.stem}: {len(outputs)} reviewed", flush=True)
    return outputs


def candidate_rows(output, gold, mode):
    rows = []
    for row in output:
        proposal = model.proposal_features(row["packet"], row["review"], mode)
        if proposal is not None:
            label, _, values = proposal
            actual = gold[key(row)]
            baseline = row["packet"]["label"]
            rows.append((row["source"], actual, baseline, label, values))
    return rows


def learn(train, valid):
    from sklearn.linear_model import LogisticRegression

    useful = [row for row in train if (row[1] == row[2]) != (row[1] == row[3])]
    target = [int(actual == label) for _, actual, _, label, _ in useful]
    if len(set(target)) < 2 or not valid:
        return None
    counts = Counter(row[0] for row in useful)
    estimator = LogisticRegression(C=.2)
    estimator.fit([row[4] for row in useful], target, sample_weight=[1. / counts[row[0]] for row in useful])
    head = {"weights": estimator.coef_[0].tolist(), "intercept": float(estimator.intercept_[0])}
    scores = [model.adoption_score(row[4], head) for row in valid]
    choices = []
    for threshold in sorted(set(scores)):
        gains = Counter()
        for (_, actual, baseline, label, _), score in zip(valid, scores, strict=True):
            if score >= threshold:
                gains[actual] += int(actual == label) - int(actual == baseline)
        if sum(gains.values()) > 0 and all(delta >= 0 for delta in gains.values()):
            choices.append((sum(gains.values()), float(threshold)))
    if not choices:
        return None
    gain, threshold = max(choices)
    return {**head, "threshold": threshold, "validation_gain": gain, "training_decisive": len(useful)}


def fit(rows, gold, test_sources):
    dev_sources = {part: {row["source"] for row in rows if row["split"] == part} for part in ("train", "valid")}
    if dev_sources["train"] & dev_sources["valid"] or any(v & test_sources for v in dev_sources.values()):
        raise ValueError("Source overlap in gate calibration")
    heads = {mode: {} for mode in MODES}
    for condition in sorted({row["condition"] for row in rows}):
        parts = {part: [row for row in rows if row["split"] == part and row["condition"] == condition]
                 for part in dev_sources}
        for mode in MODES:
            head = learn(*(candidate_rows(parts[part], gold, mode) for part in ("train", "valid")))
            if head is not None:
                heads[mode][condition] = head
    return {"version": 1, "heads": heads, "development_sources": {part: len(v) for part, v in dev_sources.items()}}


def metric(truth, baseline, predictions):
    from sklearn.metrics import confusion_matrix, f1_score

    n = len(truth)
    counts = confusion_matrix(truth, predictions, labels=LABELS)
    correct = int(np.trace(counts[:3, :3]))
    return {"n": n, "correct": correct, "accuracy": correct / n,
            "macro_f1": f1_score(truth, predictions, labels=model.LABELS, average="macro", zero_division=0),
            "recall_counts": {label: [int(counts[i, i]), int(counts[i].sum())] for i, label in enumerate(model.LABELS)},
            "abstain": predictions.count("abstain"),
            "rescued": sum(a != t and b == t for t, a, b in zip(truth, baseline, predictions, strict=True)),
            "spoiled": sum(a == t and b != t for t, a, b in zip(truth, baseline, predictions, strict=True))}


def summarize(cohorts, test, policy):
    replies = {key(row): row for row in test}
    groups = {}
    for group, cohort in cohorts.items():
        cases = groups[group] = {}
        truth = [LABELS[i] for i in cohort["truth"]]
        lookup = "official" if group == "unseen_sources" else group
        for condition, arms in cohort["cases"].items():
            baseline = [LABELS[i] for i in arms[BASELINE]]
            output = [replies.get((lookup, identifier, condition)) for identifier in cohort["id"]]
            modes = {"baseline": baseline, "desktop": [LABELS[i] for i in arms["desktop_base_v1"]]}
            for mode in MODES:
                values = []
                for base, row in zip(baseline, output, strict=True):
                    chosen = model.select(row["packet"], row["review"], mode, policy) if row else None
                    values.append(chosen[0] if chosen else base)
                modes[mode] = values
            cases[condition] = {"modes": {name: metric(truth, baseline, scores) for name, scores in modes.items()},
                                "reviewed": sum(row is not None for row in output)}
    return groups


def fresh_replay(runtime, manifest, output, conditions=("complete", "no_visual")):
    """Exercise the real raw-media worker after the adoption policy is frozen."""
    from unittest.mock import patch
    from scripts.desktop_teacher_runtime import infer_media

    document = json.loads(manifest.read_text("utf-8"))
    policy_path = manifest.parent.parent / "study-policy.json"
    if sha_file(policy_path) != document["policy_sha256"]:
        raise ValueError("Fresh evaluation requires the pre-registered policy")
    policy = json.loads(policy_path.read_text("utf-8"))
    receipts = {identifier: digest for identifier, _, digest in json.loads(
        (manifest.parent / "download-receipts.json").read_text("utf-8"))}
    actual_review = model.review
    capture = {}

    def capture_review(packet, mode, observe):
        reply = actual_review(packet, mode, observe)
        capture.update(packet=packet, review=reply)
        return reply

    rows = []
    with patch.object(model, "review", capture_review), (output / "fresh-replay.jsonl").open("w", encoding="utf-8") as log:
        for row in document["rows"]:
            source = manifest.parent / (row["id"] + ".mp4")
            if sha_file(source) != receipts[row["id"]]:
                raise ValueError(f"Unexpected fresh test media: {row['id']}")
            for condition in conditions:
                capture.clear()
                path = output / "fresh-worker" / condition / (row["id"] + ".json")
                result = infer_media(source, runtime, path, condition=condition, review_mode="targeted")
                trace = result.get("model_review", {})
                scores = {"baseline": trace.get("baseline_label", result["label"])}
                for mode in MODES:
                    eligible = capture and (policy.get("version") != 2 or trace.get("aligned_review_evidence"))
                    chosen = model.select(capture["packet"], capture["review"], mode, policy) if eligible else None
                    scores[mode] = chosen[0] if chosen else scores["baseline"]
                record = {"id": row["id"], "truth": row["label"], "condition": condition,
                          "available": result["condition"], "predictions": scores, "review": trace}
                if capture:
                    packet = {**capture["packet"], "utterance": ""}
                    evidence = dict(capture["review"])
                    for field in ("first", "final"):
                        if evidence[field] is not None:
                            evidence[field] = {**evidence[field], "quote": bool(evidence[field]["quote"])}
                    record["review_input"] = packet
                    record["review_response"] = evidence
                log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                rows.append(record)
                print(f"{condition} {row['id']} {scores} {trace.get('status')}", flush=True)
    summary = {}
    for condition in conditions:
        data = [row for row in rows if row["condition"] == condition]
        truth = [row["truth"] for row in data]
        baseline = [row["predictions"]["baseline"] for row in data]
        summary[condition] = {mode: metric(truth, baseline, [row["predictions"][mode] for row in data])
                              for mode in ("baseline", *MODES)}
    save_json(output / "fresh-metrics.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Maximum triggered cases per split/group, zero for all")
    parser.add_argument("--test-limit", type=int, help="Optional separate bound on triggered test cases per group")
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--fresh-manifest", type=Path, help="Verify newly registered raw Chinese video sources")
    parser.add_argument("--fresh-conditions", nargs="+", choices=("complete", "no_visual"), default=("complete", "no_visual"))
    parser.add_argument("--verify-masks", action="store_true", help="Check all registered missing conditions without LLM calls")
    args = parser.parse_args()
    runtime, output = args.runtime.resolve(), args.output.resolve()
    configure(runtime)
    output.mkdir(parents=True, exist_ok=True)
    if args.fresh_manifest is not None:
        fresh_replay(runtime, args.fresh_manifest.resolve(), output, args.fresh_conditions)
        return
    inputs = runtime / "omni-evidence-review"
    tape = runtime / "segment-supervision/predictions.json"
    if sha_file(tape) != SOURCE_TAPE_HASH:
        raise ValueError("Unexpected frozen teacher predictions")
    cohorts = json.loads(tape.read_text("utf8"))["cohorts"]
    test_jobs = read_rows(inputs / "test-jobs.jsonl")
    if args.verify_masks:
        save_json(output / "mask-qa.json", verify_masks(runtime, test_jobs))
        return
    dev_jobs = read_rows(inputs / "development-jobs.jsonl")
    gold = {key(row): row["label"] for row in read_rows(inputs / "development-labels.jsonl")}
    dev = run_jobs(runtime, dev_jobs, output / "development.jsonl", args.limit)
    policy = fit(dev, gold, {row["source"] for row in test_jobs})
    save_json(output / "study-policy.json", policy)
    print(f"Froze {sum(map(len, policy['heads'].values()))} development heads", flush=True)
    if not args.development_only:
        test_limit = args.limit if args.test_limit is None else args.test_limit
        test = run_jobs(runtime, test_jobs, output / "test.jsonl", test_limit)
        groups = summarize(cohorts, test, policy)
        save_json(output / "metrics.json", {"groups": groups, "limit": args.limit, "test_limit": test_limit,
                                            "development": len(dev), "test": len(test),
                                            "policy_sha256": sha_file(output / "study-policy.json")})


if __name__ == "__main__":
    main()
