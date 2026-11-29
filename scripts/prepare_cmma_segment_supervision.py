"""Use author-annotated short CMMA utterances as temporally localized training examples."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emotion_assistant.foundation_fusion import cue_scores
from scripts.chsims_omni_model_comparison import predict
from scripts import prepare_cmma_adjacent_supervision as adjacency
from scripts import prepare_chsims_teacher_cmma_window_vision as visual
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS


def text_labels(path):
    with path.open(encoding="gb18030", newline="") as handle:
        return {f"{row['ConversationID']}/{row['UtteranceID']}": LABELS.index(row["Sentiment"])
                for row in csv.DictReader(handle) if row["Sentiment"] in LABELS}


def valid_vector(values, size):
    return values.shape == (size,) and np.isfinite(values).all() and np.linalg.norm(values) > 1e-6


def utterance(runtime, dataset, identifier, audio_head, visual_head, label, duration_limit):
    dirname = (runtime / dataset).resolve()
    if not dirname.is_relative_to(runtime.resolve()) or Path(identifier).is_absolute() or ".." in Path(identifier).parts:
        raise ValueError("Expected a registered development media cache within the experiment root")
    media, representation = (dirname / subdir / (identifier + ".npz") for subdir in ("media", "representations"))
    with np.load(media, allow_pickle=False) as cached:
        info = json.loads(cached["info"].item())
        duration = float(info["duration_s"])
        if not 0.40 <= duration <= duration_limit:
            return None
        speech = cached["speech"]
        frames = cached["video"]
    with np.load(representation, allow_pickle=False) as cached:
        face = cached["visual_frames"] if "visual_frames" in cached else np.empty(0)
    view = np.zeros(3)
    present_times = np.asarray(info["frame_times"])
    usable_frames = [i for i, frame in enumerate(frames) if visual.visual_quality(frame) is not None]
    times = present_times[usable_frames]
    coverage = np.minimum(np.diff(np.r_[times, duration]), visual.FRAME_PERIOD).sum() / duration
    has_face = bool(coverage >= .20 and valid_vector(face, 4096))
    if has_face:
        view = predict(visual_head, {"visual_frames": face[None]}, None)[0]
    audio = info["audio"] or {}
    native, _ = cue_scores(audio)
    reliability = np.sqrt(max(0., float(audio.get("quality") or 0.) * float(audio.get("coverage") or 0.)))
    acoustic = reliability > 0. and valid_vector(speech, 768)
    if not acoustic and not has_face:
        return None
    calibrated = predict(audio_head, {"audio_speech": speech[None]}, None)[0] if acoustic else np.zeros(3)
    has_native = native is not None and reliability > 0.
    native = native if has_native else np.zeros(3)
    window = np.r_[view, has_face, coverage if has_face else 0., native, calibrated,
                   has_native, acoustic, reliability if acoustic else 0., float(audio.get("coverage") or 0.) if acoustic else 0.]
    if window.shape != (15,) or not np.isfinite(window).all():
        raise ValueError(f"Invalid author-annotated utterance evidence in {identifier}")
    return {"id": identifier, "source": identifier.split("/")[0], "class": label, "seconds": duration,
            "raw_sha256": info["source_sha256"], "media_sha256": sha_file(media),
            "encoding_sha256": sha_file(representation), "window": window.tolist()}


def catalog(runtime, development):
    doc = read_json(development)["cohorts"]
    extra = read_json(runtime / "cmma-temporal-development/temporal-development.json")["splits"]
    return {"train": [*doc["cmma_train"]["rows"], *[
        {"id": identifier, "truth": label, "dataset": "cmma-temporal-development/train"}
        for identifier, label in zip(extra["train"]["ids"], extra["train"]["truth"], strict=True)]],
        "validation": [*doc["cmma_valid"]["rows"], *[
        {"id": identifier, "truth": label, "dataset": "cmma-temporal-development/valid"}
        for identifier, label in zip(extra["valid"]["ids"], extra["valid"]["truth"], strict=True)]]}


def prepare(runtime, output, pairs_input=None):
    development = runtime / "cmma-desktop-visual-development/development.json"
    specialist = runtime / "full/teacher-timeline/timeline-fusion.json"
    heads = read_json(specialist)["specialists"]
    authors = runtime / "cmma-review-development"
    manuals = {split: text_labels(authors / f"author-{split}.csv") for split in ("train", "dev")}
    raw = catalog(runtime, development)
    active = {}
    for split, rows in raw.items():
        measurements = []
        for record in rows:
            source = "train" if record["dataset"] == "cmma-temporal-development/valid" or split == "train" else "dev"
            original, label = record["id"], record["truth"]
            if label != manuals[source][original]:
                raise ValueError("The short-window author label disagrees with the development manifest")
            row = utterance(runtime, record["dataset"], original, heads["window_audio"], heads["window_visual"], label, 3.20)
            if row is not None:
                measurements.append(row)
        active[split] = measurements
    unique_training = {r["raw_sha256"] for r in active["train"]}
    if unique_training & {r["raw_sha256"] for r in active["validation"]}:
        raise ValueError("Training and validation contain duplicate raw media")
    pairs = {"train": [], "validation": []}
    if pairs_input:
        doc = read_json(pairs_input)
        if doc["protocol"] != adjacency.PROTOCOL or set(doc["rows"]) != set(pairs):
            raise ValueError("Only registered development adjacency is allowed")
        for split, records in doc["rows"].items():
            allowed = {row["id"].split("/")[0] for row in raw[split]}
            chronology = {kind: adjacency.original_annotations(authors / f"author-{kind}.csv", allowed)
                          for kind in manuals}
            for item in records:
                prefix = item["source"]
                stamps = chronology[item["author_split"]].get(prefix, [])
                anchors = {row["id"]: i for i, row in enumerate(stamps)}
                first_idx = anchors.get(item["early_id"], -2)
                second_idx = anchors.get(item["late_id"], -2)
                if prefix not in allowed or not 0 <= item["gap_ms"] <= 1000 or first_idx < 0 or second_idx != first_idx + 1:
                    raise ValueError("Invalid source or chronology of neighboring utterances")
                first, second = stamps[first_idx], stamps[second_idx]
                if (not first["speaker"] or first["speaker"] != second["speaker"]
                        or [first["start"], first["end"]] != item["early_span_s"]
                        or [second["start"], second["end"]] != item["late_span_s"]
                        or round(1000 * (second["start"] - first["end"])) != item["gap_ms"]):
                    raise ValueError("Original timing or speaker differs from the adjacent-utterance receipt")
                author = manuals[item["author_split"]]
                converted = []
                for side in ("early", "late"):
                    key = item[side + "_id"]
                    expected = item[side + "_class"]
                    label = expected if isinstance(expected, int) else LABELS.index(expected)
                    if label != author.get(key) or key.split("/")[0] != prefix:
                        raise ValueError("Paired utterance has a mismatched source or author label")
                    row = utterance(runtime, item[side + "_dataset"], key, heads["window_audio"], heads["window_visual"], label, 6.)
                    if row is not None and (item[side + "_raw_sha256"] != row["raw_sha256"]
                                                or item[side + "_media_sha256"] != row["media_sha256"]
                                                or item[side + "_representations_sha256"] != row["encoding_sha256"]):
                        raise ValueError("Paired source or prepared features differ from the archive receipt")
                    converted.append(row)
                if all(converted):
                    early, late = converted
                    if early["class"] != LABELS.index("neutral") or early["id"] == late["id"]:
                        raise ValueError("Expected distinct real sentences with a neutral first label")
                    pairs[split].append({"source": prefix, "gap_ms": item["gap_ms"], "early": early, "late": late})
    paired = [{r["raw_sha256"] for pair in pairs[k] for r in (pair["early"], pair["late"])} for k in pairs]
    if (unique_training | paired[0]) & ({r["raw_sha256"] for r in active["validation"]} | paired[1]):
        raise ValueError("A raw utterance crosses the training and validation partitions")
    save_json(output, {"scope": "author_labeled_utterances", "training_provenance_sha256": sha_file(development),
                       "implementation_sha256": sha_file(Path(__file__)), "specialists_sha256": sha_file(specialist),
                       "author_sha256": {name: sha_file(authors / f"author-{name}.csv") for name in manuals},
                       "pairs_input_sha256": sha_file(pairs_input) if pairs_input else None,
                       "splits": active, "pairs": pairs})
    print("Short author utterances", {k: Counter(row["class"] for row in v) for k, v in active.items()},
          "Adjacent author pairs", {k: Counter(pair["late"]["class"] for pair in v) for k, v in pairs.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--pairs", type=Path)
    a = cli.parse_args()
    with threadpool_limits(limits=2):
        prepare(a.runtime, a.output, a.pairs)
