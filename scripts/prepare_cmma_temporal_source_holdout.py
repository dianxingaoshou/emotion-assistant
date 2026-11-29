"""Freeze three experimental partitions from unused CMMA author-train conversations."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_cmma_review_development as cmma
from scripts.prepare_cmma_positive_trigger_development import exclusions


SEED = "cmma-temporal-source-held-20261129-v1"
QUOTAS = {"train": {"negative": 36, "neutral": 72, "positive": 36},
          "valid": {"negative": 24, "neutral": 48, "positive": 24},
          "heldout": {"negative": 30, "neutral": 30, "positive": 30}}
OLDER_ENRICHED = "cmma-positive-trigger-development"
DEV = "cmma-temporal-development"
HELDOUT = "cmma-temporal-fresh-test"


def dataset(runtime, name):
    return runtime / HELDOUT if name == "heldout" else runtime / DEV / name


def read(path):
    return json.loads(path.read_text("utf8"))


def exclude(runtime):
    retired, hashes, test_manifests, previous_n, clip_ids, author, development = exclusions(runtime)
    for name in ("train", "valid"):
        path = runtime / OLDER_ENRICHED / name / "cohort.json"
        rows = read(path)["rows"]
        author[name].update(row["id"].split("/")[0] for row in rows)
        fingerprints = {row["raw_sha256"] for row in rows}
        if fingerprints & hashes or clip_ids & {row["id"] for row in rows}:
            raise ValueError("The most recent development set repeats media")
        clip_ids.update(row["id"] for row in rows)
        hashes.update(fingerprints)
        development[f"{OLDER_ENRICHED}/{name}"] = {"count": len(rows), "cohort_sha256": cmma.sha_file(path)}
    legacy = runtime.parent / "chsims-foundation"
    raw_paths = list((runtime.parent / "chsims/Raw").glob("*/*.mp4"))
    with ThreadPoolExecutor(max_workers=8) as executor:
        hashes.update(executor.map(cmma.sha_file, raw_paths))
    for line in (legacy / "rows.jsonl").read_text("utf8").splitlines():
        retired.add(json.loads(line)["id"].split("/")[0])
    blocked = retired | author["train"] | author["valid"]
    proof = {"previous_cmma_evaluation_conversations": previous_n, "previous_cmma_evaluation_manifests": test_manifests,
             "previous_cmma_development_clips": len(clip_ids), "previous_cmma_development_manifests": development,
             "previous_cmma_development_sources": {phase: len(groups) for phase, groups in author.items()},
             "chsims_prepared_clips_checked": 4403, "legacy_chsims_raw_fingerprints_checked": len(raw_paths),
             "legacy_desktop_manifest_sha256": cmma.sha_file(legacy / "rows.jsonl"),
             "legacy_desktop_fit_sha256": cmma.sha_file(legacy / "fit.json")}
    return blocked, hashes, proof


def partition(runtime):
    original = runtime / "cmma-review-development"
    index = cmma.archive_index(original)
    annotations = cmma.annotations(runtime, original, index)
    excluded, hashes, proof = exclude(runtime)
    by_label = cmma.candidates("train", annotations["train"], index, excluded, SEED)
    val_candidates = cmma.candidates("valid", annotations["valid"], index, excluded, SEED)
    standard_val = {row["id"].split("/")[0] for rows in val_candidates.values() for row in rows}
    older_test = read(runtime / "cmma-all-unseen" / "cohort.json")
    if standard_val or not older_test["one_per_available_conversation"]:
        raise ValueError("Independent author validation/test availability changed; verify selection before proceeding")
    combined = {name: iter(rows) for name, rows in by_label.items()}
    config = {"source": "CMMA official train", "author_split": "train", "selection": SEED,
              "earlier_test_already_exhausted_standard_duration_pool": True, "unused_author_dev_sources_standard_filter": 0,
              "author_duration_seconds": [cmma.MIN_SECONDS, cmma.MAX_SECONDS], "labels_sha256": cmma.ANNOTATION_SHA["train"],
              "labels_source": "CMMA/train/text/train.csv", "selection_uses_model_predictions": False, "label_stratified": True,
              "one_clip_per_conversation": True, "frozen_exclusions": proof}
    seen = excluded.copy()
    selected = {}
    # Reserve positive conversations first because they are the least represented pool.
    for name, quota in QUOTAS.items():
        path = dataset(runtime, name) / "selection.json"
        expected = {**config, "experimental_split": name, "quota": quota}
        if path.is_file():
            current = read(path)
            rows = current["rows"]
            sources = {row["id"].split("/")[0] for row in rows}
            if (any(current[k] != v for k, v in expected.items()) or len(rows) != len(sources)
                    or sources & seen or dict(Counter(row["truth"]["full"] for row in rows)) != quota):
                raise ValueError(f"The frozen {name} source selection changed")
            seen.update(sources)
            selected[name] = current
            continue
        picked = {label: [cmma.reserve(combined[label], seen) for _ in range(quota[label])]
                  for label in ("positive", "negative", "neutral")}
        interleaved = sorted((row for rows in picked.values() for row in rows), key=lambda row: row["selection_hash"])
        selected[name] = {**expected, "rows": interleaved}
        cmma.save_json(path, selected[name])
    return index, hashes, selected


def download(runtime, phases, workers):
    index, seen_hashes, selections = partition(runtime)
    print("Frozen experiment selection", {phase: (len(doc["rows"]), doc["quota"]) for phase, doc in selections.items()}, flush=True)
    seen_hashes = seen_hashes.copy()
    for phase in QUOTAS:
        root = dataset(runtime, phase)
        if (root / "cohort.json").is_file() and phase not in phases:
            raw = {row["raw_sha256"] for row in read(root / "cohort.json")["rows"]}
            if raw & seen_hashes:
                raise ValueError(f"Earlier independently verified {phase} bytes now overlap")
            seen_hashes.update(raw)
    for phase in phases:
        root, manifest = dataset(runtime, phase), selections[phase]
        rows = manifest["rows"]
        received = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(lambda row: cmma.fetch(index, root, row), rows):
                path, content, row = result
                digest = row["raw_sha256"]
                if digest in seen_hashes:
                    raise ValueError(f"An independently selected video has overlapping original bytes at {row['id']}")
                if not path.is_file() or cmma.sha_file(path) != digest:
                    cmma.write_atomic(path, content)
                seen_hashes.add(digest)
                received.append(row)
                if len(received) % 12 == 0 or len(received) == len(rows):
                    print(f"{phase} verified and downloaded {len(received)}/{len(rows)}", flush=True)
        output = {**manifest, "rows": received, "selection_sha256": cmma.sha_file(root / "selection.json"),
                  "verified_distinct_sources_and_raw": True}
        cmma.save_json(root / "cohort.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--phases", nargs="+", choices=tuple(QUOTAS), default=list(QUOTAS))
    args = parser.parse_args()
    download(args.runtime, tuple(dict.fromkeys(args.phases)), args.workers)


if __name__ == "__main__":
    main()
