"""Prepare a fixed, enriched CMMA development sample for positive-to-neutral reviews."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_cmma_trigger_development as shards
from scripts.benchmark_chsims_teacher import save_json


SOURCE = shards.source
SPLITS = shards.PARTITIONS
LABELS = ("positive", "neutral")
SEED = "cmma-positive-neutral-development-20261129-v1"
EARLIER = ("cmma-review-development-expanded", "cmma-trigger-development", "cmma-trigger-development-extra")


def exclusions(cache):
    held, raw, receipts, held_count = SOURCE.exclude(cache)
    ids, by_phase, seen = set(), {split: set() for split in SPLITS}, {}
    for cohort in EARLIER:
        for split in SPLITS:
            path = cache / cohort / split / "cohort.json"
            data = shards.read(path)
            if data["author_split"] != SOURCE.AUTHOR_SPLIT[split]:
                raise ValueError("Earlier CMMA development is associated with the wrong author partition")
            videos = {row["id"] for row in data["rows"]}
            sources = {identifier.split("/")[0] for identifier in videos}
            hashes = {row["raw_sha256"] for row in data["rows"]}
            if sources & held or ids & videos or hashes & raw or len(hashes) != len(data["rows"]):
                raise ValueError("Previously verified CMMA development overlaps held-out or duplicate media")
            by_phase[split].update(sources)
            ids.update(videos)
            raw.update(hashes)
            seen[f"{cohort}/{split}"] = {"count": len(videos), "cohort_sha256": SOURCE.sha_file(path)}
    if by_phase["train"] & by_phase["valid"]:
        raise ValueError("Previous development must preserve the official conversation split")
    return held, raw, receipts, held_count, ids, by_phase, seen


def stage(cache, output, quota):
    template = cache / "cmma-review-development"
    index = SOURCE.archive_index(template)
    data = SOURCE.annotations(cache, template, index)
    held, raw, receipt, held_count, prior_ids, prior_sources, prior_files = exclusions(cache)
    pools, config, selected, rejected = {}, {}, {}, {}
    used = held.copy()
    for split in SPLITS:
        opposite = "valid" if split == "train" else "train"
        found = SOURCE.candidates(split, data[split], index, held | prior_sources[opposite], SEED)
        available = {label: sorted((row for row in found[label] if row["id"] not in prior_ids),
                                   key=lambda row: (row["id"].split("/")[0] in prior_sources[split],
                                                    row["selection_hash"], row["id"])) for label in LABELS}
        pools[split] = {label: iter(v) for label, v in available.items()}
        phase = SOURCE.AUTHOR_SPLIT[split]
        config[split] = {"source": f"CMMA official {phase}", "author_split": phase,
                         "purpose": "positive-to-neutral review development probe", "selection": SEED,
                         "labels_sha256": SOURCE.ANNOTATION_SHA[split],
                         "labels_source": "CMMA/train/text/train.csv" if split == "train" else SOURCE.DEV_SOURCE,
                         "class_quota": dict.fromkeys(LABELS, quota[split]), "label_enriched": True,
                         "label_used_for_selection": True, "within_stratum_rank": "new conversation, then fixed SHA256",
                         "one_clip_per_conversation_in_this_batch": True, "reuse_within_author_partition_allowed": True,
                         "author_duration_seconds": [SOURCE.MIN_SECONDS, SOURCE.MAX_SECONDS],
                         "excluded_heldout_cmma_conversations": held_count, "excluded_cmma_cohort_sha256": receipt,
                         "excluded_prior_utterances": len(prior_ids), "excluded_prior_development": prior_files,
                         "excluded_prepared_chsims_utterances": 4403, "shard_size": shards.SHARD_SIZE}
        path = output / split / "selection.json"
        if path.is_file():
            saved = shards.read(path)
            if any(saved.get(key) != val for key, val in config[split].items()):
                raise ValueError(f"The frozen {split} enrichment protocol changed on resume")
            rows = saved["rows"]
            possibilities = {row["id"]: row for group in available.values() for row in group}
            groups = {row["id"].split("/")[0] for row in rows}
            if (len(groups) != len(rows) or groups & used or
                    any(possibilities.get(row["id"]) != {k: v for k, v in row.items() if k != "shard"} for row in rows) or
                    any(sum(row["truth"]["full"] == label for row in rows) != quota[split] for label in LABELS)):
                raise ValueError(f"The resumed {split} selection no longer meets its original source and label protocol")
            selected[split], rejected[split] = rows, saved["rejected_members"]
            used.update(groups)
            used.update(row["id"].split("/")[0] for row in rejected[split])
    for split in SPLITS:
        if split in selected:
            continue
        values = {label: [SOURCE.reserve(pools[split][label], used) for _ in range(quota[split])] for label in LABELS}
        schedule = [values[label][i] for i in range(quota[split]) for label in LABELS]
        selected[split] = [{**row, "shard": j // shards.SHARD_SIZE} for j, row in enumerate(schedule)]
        rejected[split] = []
    return index, raw, used, prior_sources, config, pools, selected, rejected


def prepare(cache, output, quota, workers):
    index, raw, used, historical, config, pools, rows, rejected = stage(cache, output, quota)
    for split in SPLITS:
        shards.publish_plan(output, split, config, rows, rejected)
    print("Frozen positive-neutral selections", {split: len(group) for split, group in rows.items()}, flush=True)
    # Each resumed item preserves its shard; downloads alternate the official partitions.
    ordered = {split: sorted(group, key=lambda row: (row["shard"], row["selection_hash"])) for split, group in rows.items()}
    pending = [(split, ordered[split][i]) for i in range(max(map(len, ordered.values())))
               for split in SPLITS if i < len(ordered[split])]
    ready = {split: {} for split in SPLITS}
    retries = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while pending:
            submitted = {executor.submit(SOURCE.fetch, index, output / split, row): (split, row) for split, row in pending}
            pending = []
            for future, (split, row) in submitted.items():
                try:
                    path, content, verified = future.result()
                    digest = verified["raw_sha256"]
                    if digest in raw:
                        raise SOURCE.ExcludedMedia("Raw bytes occurred in another prepared source")
                except SOURCE.ExcludedMedia as exc:
                    replacement = SOURCE.reserve(pools[split][row["truth"]["full"]], used)
                    revised = {**replacement, "shard": row["shard"]}
                    rejected[split].append({"id": row["id"], "reason": str(exc)})
                    rows[split].remove(row)
                    rows[split].append(revised)
                    pending.append((split, revised))
                    shards.publish_plan(output, split, config, rows, rejected)
                    continue
                except (OSError, ValueError) as exc:
                    key = row["id"]
                    retries[key] = retries.get(key, 0) + 1
                    if retries[key] <= 2:
                        pending.append((split, row))
                    print(f"Range retry for {split}/{key}: {exc}", flush=True)
                    continue
                raw.add(digest)
                if not path.is_file() or SOURCE.sha_file(path) != digest:
                    SOURCE.write_atomic(path, content)
                if SOURCE.sha_file(path) != digest:
                    raise ValueError(f"Incorrect verified bytes for {row['id']}")
                ready[split][row["id"]] = verified
                shards.publish_shard(output, split, row["shard"], config, rows, ready)
    for split in SPLITS:
        if len(ready[split]) != len(rows[split]):
            raise ValueError(f"Rerun the same command to verify the remaining {split} shards")
        final = sorted(ready[split].values(), key=lambda row: row["id"])
        reused = sum(row["id"].split("/")[0] in historical[split] for row in final)
        save_json(output / split / "cohort.json", {**config[split], "rows": final, "rejected_members": rejected[split],
                                                   "conversations_already_seen_in_same_author_partition": reused})
        print(f"{split} cohort ready: {len(final)} clips, {reused} previously used development conversations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-per-class", type=int, default=75)
    parser.add_argument("--valid-per-class", type=int, default=60)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare(args.cache, args.output, {"train": args.train_per_class, "valid": args.valid_per_class}, args.workers)
