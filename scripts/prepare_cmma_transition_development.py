"""Bind development-only matched transitions and physically re-cut training examples."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS
from scripts.prepare_chsims_teacher_segment_acoustics import SCORE_NAMES


N, U, P = range(len(LABELS))
ARTIFACTS = {"original": "curated-original-matched-examples.json", "jobs": "native-recut-jobs.json",
             "recut": "native-recut-developments.json"}
GROUPS = ("cmma_train", "cmma_valid", "cmma_valid_extra", "chsims_valid")
TRAINING = ("cmma_train", "chsims_valid")
COMPLETE = ("anchor", "reference", "modal", "desktop")


def starting_match(group, target):
    audio, visual = group["acoustic"], group["visual"]
    observed = ((audio.sum(2) > 0.) & (group["acoustic_reliability"] > 0.) & np.isfinite(visual).all(2)).all(1)
    sound_class, view_class = audio.argmax(2), np.nan_to_num(visual, nan=-1).argmax(2)
    return (group["eligible"] & observed & ((sound_class[:, 0] == U) | (view_class[:, 0] == U))
            & (sound_class[:, 1] == target) & (view_class[:, 1] == target))


def class_counts(gold):
    return np.bincount(np.asarray(gold, dtype=int), minlength=len(LABELS)).tolist()


def verified_inputs(path):
    manifest = read_json(path)
    if manifest["mode"] != "development_only" or manifest["implementation_sha256"] != sha_file(Path(__file__)):
        raise ValueError("Transition supplement must match the locked development-only loader")
    files = {kind: path.parent / file for kind, file in ARTIFACTS.items()}
    if {kind: sha_file(file) for kind, file in files.items()} != manifest["sha256"]:
        raise ValueError("A pinned transition supplement changed after collection")
    original, jobs, recut = (read_json(files[kind]) for kind in ("original", "jobs", "recut"))
    if (set(original["cohorts"]) != set(GROUPS) or set(jobs["groups"]) != set(GROUPS)
            or set(recut["cohorts"]) != set(GROUPS) or original["source_sha256"] != jobs["source_sha256"]
            or jobs["selection_uses_labels"] is not False or recut["jobs_sha256"] != manifest["sha256"]["jobs"]
            or jobs["cut_fractions"] != recut["native_cut_fractions"] or not recut["window_audio_visual_same_raw_timing"]
            or any(doc["mode"] != "development_only" for doc in (original, jobs, recut))):
        raise ValueError("The two transition measurements differ in original development or timestamp provenance")
    return manifest, original, jobs, recut


def probability(raw):
    if raw is None:
        return np.full(len(LABELS), np.nan)
    array = np.asarray([raw[label] for label in LABELS] if isinstance(raw, dict) else raw, dtype=float)
    if array.shape != (len(LABELS),) or not np.isfinite(array).all() or (array < 0).any() or not np.isclose(array.sum(), 1.):
        raise ValueError("Invalid posterior from native re-cut")
    return array


def re_cut(variant, job, cuts):
    fraction, length = variant["native_cut_fraction"], variant["duration"]
    if (fraction not in cuts or length <= 0 or len(variant["windows"]) != 2
            or any(job[key] != variant[key] for key in ("id", "source", "dataset", "raw_sha256"))):
        raise ValueError("Native re-cut uses a different registered source or cut point")
    bounds = ((0., fraction * length), (fraction * length, length))
    heads, visual, audio_quality, camera_coverage = [], [], [], []
    for half, (start, end) in zip(variant["windows"], bounds, strict=True):
        sound = half["acoustic"]
        if ((half["start"], half["end"]) != (start, end) or (sound["start"], sound["end"]) != (start, end)
                or any(not start <= time < end for time in half["visual_sample_times"])):
            raise ValueError("The acoustic samples and video frames must use disjoint shared native spans")
        heads.append(np.stack([probability(sound[key]) for key in SCORE_NAMES]))
        visual.append(probability(half["visual"]))
        audio_quality.append(np.sqrt(sound["quality"] * sound["coverage"]))
        camera_coverage.append(half["visual_coverage"])
    heads, visual, audio_quality = map(np.asarray, (heads, visual, audio_quality))
    both = np.isfinite(heads).all(2)
    if not (both.any(1).all() and np.isfinite(visual).all() and np.all(audio_quality > 0.) and min(camera_coverage) >= .20):
        return None
    acoustic = np.nan_to_num(heads).sum(1) / both.sum(1)[:, None]
    return {"sound_heads": heads, "acoustic": acoustic, "visual": visual, "acoustic_reliability": audio_quality,
            "visual_quality": min(camera_coverage)}


def select_recut(record, job, cuts, target):
    if [row["native_cut_fraction"] for row in record["observations"]] != cuts:
        raise ValueError("Expected exactly the two predeclared native cut points")
    selected = []
    for order, variant in enumerate(record["observations"]):
        values = re_cut(variant, job, cuts)
        if values is None:
            continue
        a, v = values["acoustic"].argmax(1), values["visual"].argmax(1)
        if a[1] == v[1] == target and (a[0] == U or v[0] == U):
            selected.append((a[0] == v[0] == U, -order, values))
    return max(selected, key=lambda option: option[:2])[2] if selected else None


def load_supplement(path, groups, evidence_function):
    """Return source-matched support IDs and only CMMA training native variants."""
    path = Path(path)
    manifest, original, jobs, recut = verified_inputs(path)
    if set(groups) != set(GROUPS):
        raise ValueError("Only the four source-held development arrays may be joined")
    state = {"ids": {}, "recut": {}}
    audit = {"source_receipts_sha256": manifest["sha256"], "scope": "development_only_with_recuts_training_only",
             "criterion": original["criterion"], "original": {}, "recut": {}}
    pool = {row["id"]: row for row in jobs["groups"]["cmma_train"]}
    records = recut["cohorts"]["cmma_train"]
    if len(pool) != len(records) or list(pool) != [row["id"] for row in records]:
        raise ValueError("Training re-cut utterances must preserve all predeclared source rows")
    train = groups["cmma_train"]
    indices = {identifier: i for i, identifier in enumerate(train["ids"])}
    for target in (N, P):
        name = LABELS[target]
        state["ids"][name], audit["original"][name] = {}, {}
        for key, group in groups.items():
            matched = starting_match(group, target)
            if target == N:
                curated = original["cohorts"][key]["rows"]
                selected_rows = zip(group["ids"][matched], group["sources"][matched], group["truth"][matched], strict=True)
                if [(a, b, int(c)) for a, b, c in selected_rows] != [(row["id"], row["source"], row["truth"]) for row in curated]:
                    raise ValueError(f"Frozen negative/neutral example identities or labels changed in {key}")
            usable = matched & np.isin(group["truth"], (U, target))
            audit["original"][name][key] = {"n": int(usable.sum()), "truth": class_counts(group["truth"][usable]),
                                           "sources": len(set(group["sources"][usable]))}
            if key in TRAINING:
                state["ids"][name][key] = group["ids"][usable].tolist()
        rows, replacements = [], []
        for record in records:
            identifier = record["id"]
            job = pool[identifier]
            i = indices[identifier]
            if train["sources"][i] != job["source"] or record["source"] != job["source"] or not train["eligible"][i]:
                raise ValueError(f"Native training re-cut source does not match the original clip {identifier}")
            values = select_recut(record, job, jobs["cut_fractions"], target)
            if values is not None and train["truth"][i] in (target, U):
                rows.append(i)
                replacements.append(values)
        original_match = np.isin(train["ids"][rows], state["ids"][name]["cmma_train"])
        strict = np.array([value["acoustic"][0].argmax() == value["visual"][0].argmax() == U
                           for value in replacements], dtype=bool)
        target_truth = train["truth"][rows]
        audit["recut"][name] = {"n": len(rows), "truth": class_counts(target_truth),
                                "sources": len(set(train["sources"][rows])),
                                "strict_truth": class_counts(target_truth[strict]),
                                "overlap_original_matched_truth": class_counts(target_truth[original_match]),
                                "new_original_candidates_truth": class_counts(target_truth[~original_match])}
        if rows:
            native = {key: train[key][rows] for key in COMPLETE}
            native.update({key: np.asarray([value[key] for value in replacements]) for key in replacements[0]})
            state["recut"][name] = {"features": evidence_function(native, target)["design"],
                                    "truth": train["truth"][rows], "sources": train["sources"][rows]}
    return state, audit


def seal(directory):
    manifest = {"mode": "development_only", "implementation_sha256": sha_file(Path(__file__)),
                "sha256": {kind: sha_file(directory / file) for kind, file in ARTIFACTS.items()}}
    output = directory / "transition-supplement.json"
    save_json(output, manifest)
    verified_inputs(output)
    print(sha_file(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    seal(parser.parse_args().directory)
