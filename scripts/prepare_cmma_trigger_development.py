"""Stream verified, label-independent CMMA training and validation clips in shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_cmma_review_development as source
from scripts.benchmark_chsims_teacher import save_json


SEED = "cmma-trigger-screen-20261129-v1"
EXPANSION_SEED = "cmma-trigger-screen-expansion-20261129-v1"
SHARD_SIZE = 20
PARTITIONS = ("train", "valid")


def read(path):
    return json.loads(path.read_text("utf8"))


def publication_exclusions(cache):
    used, raw, held, held_count = source.exclude(cache)
    previous = {"train": cache / "cmma-review-development/train/cohort.json",
                "valid": cache / "cmma-review-development-expanded/valid/cohort.json"}
    earlier = {}
    for split, path in previous.items():
        rows = read(path)["rows"]
        groups = {row["id"].split("/")[0] for row in rows}
        hashes = {row["raw_sha256"] for row in rows}
        if len(groups) != len(rows) or len(hashes) != len(rows) or groups & used or hashes & raw:
            raise ValueError("Previously acquired CMMA conversations are no longer disjoint")
        used.update(groups)
        raw.update(hashes)
        earlier[split] = {"conversations": len(groups), "cohort_sha256": source.sha_file(path)}
    return used, raw, held, held_count, earlier


def make_plans(output, inputs, index, targets, used, held, held_count, earlier, seed=SEED, valid_all=False):
    pools, rows, config, rejected = {}, {}, {}, {}
    available = {}
    for split in PARTITIONS:
        classes = source.candidates(split, inputs[split], index, used, seed)
        # Only the eligible member and its predeclared hash determine priority.
        ordered = sorted((row for group in classes.values() for row in group),
                         key=lambda row: (row["selection_hash"], row["id"]))
        available[split] = {row["id"]: row for row in ordered}
        pools[split] = iter(ordered)
        if split == "valid" and valid_all:
            targets[split] = len({row["id"].split("/")[0] for row in ordered})
        phase = source.AUTHOR_SPLIT[split]
        config[split] = {"source": f"CMMA official {phase}", "author_split": phase,
                         "purpose": "development trigger screen", "selection": seed,
                         "labels_sha256": source.ANNOTATION_SHA[split],
                         "labels_source": "CMMA/train/text/train.csv" if split == "train" else source.DEV_SOURCE,
                         "label_used_for_selection": False, "one_clip_per_conversation": True,
                         "author_duration_seconds": [source.MIN_SECONDS, source.MAX_SECONDS],
                         "target_sources": targets[split], "shard_size": SHARD_SIZE,
                         "excluded_heldout_cmma_conversations": held_count, "excluded_cmma_cohort_sha256": held,
                         "excluded_prior_development": earlier, "excluded_prepared_chsims_utterances": 4403}
    for split in PARTITIONS:
        path = output / split / "selection.json"
        if path.is_file():
            snapshot = read(path)
            if any(snapshot.get(key) != value for key, value in config[split].items()):
                raise ValueError(f"The {split} selection parameters changed")
            rows[split], rejected[split] = snapshot["rows"], snapshot["rejected_members"]
            for row in rows[split]:
                candidate = {key: value for key, value in row.items() if key != "shard"}
                if available[split].get(row["id"]) != candidate:
                    raise ValueError(f"The {split} resumed target is not a pinned eligible member")
            groups = {row["id"].split("/")[0] for row in rows[split]}
            missing = targets[split] - len(groups)
            allowed_missing = len(rejected[split]) if split == "valid" and valid_all else 0
            if len(groups) != len(rows[split]) or not 0 <= missing <= allowed_missing or groups & used:
                raise ValueError(f"The {split} resumed selection overlaps a reserved source")
            used.update(groups)
            used.update(row["id"].split("/")[0] for row in rejected[split])
    for split in PARTITIONS:
        if split not in rows:
            rows[split] = [{**source.reserve(pools[split], used), "shard": j // SHARD_SIZE}
                           for j in range(targets[split])]
            rejected[split] = []
    return pools, rows, config, rejected


def publish_plan(output, split, config, rows, rejected):
    ordered = sorted(rows[split], key=lambda row: (row["shard"], row["selection_hash"], row["id"]))
    save_json(output / split / "selection.json", {**config[split], "rows": ordered,
                                                  "rejected_members": rejected[split]})


def publish_shard(output, split, number, config, rows, ready):
    members = [row["id"] for row in rows[split] if row["shard"] == number]
    if not members or not all(member in ready[split] for member in members):
        return
    path = output / split / "ready" / f"shard-{number:03d}.json"
    payload = {**config[split], "shard": number, "rows": [ready[split][member] for member in sorted(members)]}
    if path.is_file() and read(path) != payload:
        raise ValueError(f"An already verified shard changed in {split}/{number}")
    if not path.is_file():
        save_json(path, payload)
        print(f"{split} shard {number:03d} ready ({len(members)} clips, {len(ready[split])} total)", flush=True)


def fetch_shards(output, index, rows, config, pools, used, raw, rejected, workers, valid_all=False):
    source_order = {split: sorted(rows[split], key=lambda row: (row["shard"], row["selection_hash"])) for split in PARTITIONS}
    pending = [(split, source_order[split][j]) for j in range(max(map(len, source_order.values())))
               for split in PARTITIONS if j < len(source_order[split])]
    ready = {split: {} for split in PARTITIONS}
    attempts = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while pending:
            jobs = {executor.submit(source.fetch, index, output / split, row): (split, row) for split, row in pending}
            pending = []
            for future, (split, row) in jobs.items():
                try:
                    path, content, verified = future.result()
                    signature = verified["raw_sha256"]
                    if signature in raw:
                        raise source.ExcludedMedia("Duplicate raw movie bytes")
                except source.ExcludedMedia as exc:
                    rejected[split].append({"id": row["id"], "reason": str(exc)})
                    rows[split].remove(row)
                    try:
                        alternate = source.reserve(pools[split], used)
                    except ValueError:
                        if split != "valid" or not valid_all:
                            raise
                        publish_shard(output, split, row["shard"], config, rows, ready)
                    else:
                        replacement = {**alternate, "shard": row["shard"]}
                        rows[split].append(replacement)
                        pending.append((split, replacement))
                    publish_plan(output, split, config, rows, rejected)
                    continue
                except (OSError, ValueError) as exc:
                    key = row["id"]
                    attempts[key] = attempts.get(key, 0) + 1
                    if attempts[key] <= 2:
                        pending.append((split, row))
                    print(f"Range retry for {split}/{key}: {exc}", flush=True)
                    continue
                raw.add(signature)
                if not path.is_file() or source.sha_file(path) != signature:
                    source.write_atomic(path, content)
                if source.sha_file(path) != signature:
                    raise ValueError(f"Saved raw bytes differ for {row['id']}")
                ready[split][row["id"]] = verified
                publish_shard(output, split, row["shard"], config, rows, ready)
    for split in PARTITIONS:
        if len(ready[split]) != len(rows[split]):
            raise ValueError(f"Missing verified {split} clips; rerun to resume only missing members")
        complete = sorted(ready[split].values(), key=lambda row: row["id"])
        save_json(output / split / "cohort.json", {**config[split], "rows": complete,
                                                   "rejected_members": rejected[split]})
        print(f"{split} cohort ready: {len(complete)} verified sources", flush=True)


def exclude_previous_screen(root, used, raw, earlier):
    for split in PARTITIONS:
        path = root / split / "cohort.json"
        records = read(path)["rows"]
        groups = {row["id"].split("/")[0] for row in records}
        hashes = {row["raw_sha256"] for row in records}
        if len(groups) != len(records) or len(hashes) != len(records) or groups & used or hashes & raw:
            raise ValueError("The earlier trigger screen must be disjoint from the author development and all heldouts")
        used.update(groups)
        raw.update(hashes)
        earlier[f"first_trigger_{split}"] = {"conversations": len(groups), "cohort_sha256": source.sha_file(path)}


def prepare(cache, output, targets, workers, previous_screen=None, valid_all=False):
    old = cache / "cmma-review-development"
    index = source.archive_index(old)
    inputs = source.annotations(cache, old, index)
    used, raw, held, count, earlier = publication_exclusions(cache)
    if previous_screen is not None:
        exclude_previous_screen(previous_screen, used, raw, earlier)
    seed = SEED if previous_screen is None else EXPANSION_SEED
    pools, rows, config, rejected = make_plans(output, inputs, index, targets, used, held, count, earlier, seed, valid_all)
    for split in PARTITIONS:
        publish_plan(output, split, config, rows, rejected)
    print("Trigger selections frozen", {split: len(rows[split]) for split in PARTITIONS}, flush=True)
    fetch_shards(output, index, rows, config, pools, used, raw, rejected, workers, valid_all)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--valid", type=int, default=160)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--exclude-trigger-root", type=Path)
    parser.add_argument("--valid-all", action="store_true")
    args = parser.parse_args()
    prepare(args.cache, args.output, {"train": args.train, "valid": args.valid}, args.workers,
            args.exclude_trigger_root, args.valid_all)
