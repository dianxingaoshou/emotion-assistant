"""Freeze and fetch a source-disjoint CMMA author-train and author-dev subset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile, ZipInfo
import zlib

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_chsims_teacher import save_json
from scripts.chsims_teacher_data import LABELS, sha_file, write_atomic
from scripts.prepare_cmma_teacher_audit import LENGTH, URL, ArchiveIndex, read_member, seconds


SEED = "cmma-evidence-development-20261128-v1"
EXPANSION_SEED = "cmma-evidence-dev-expanded-20261128-v1"
DEV_SOURCE = "https://raw.githubusercontent.com/annoymity2022/Chinese-Dataset/4a19d5ac438a4d1fdd13fe8918a9885cc08400bc/text/dev.csv"
ANNOTATION_SHA = {"train": "338253aa9670d284d5002a18283379f4cd17243832b9480d1b38368023b82950",
                  "valid": "8a973614275de6be817e412294192e61b3c44b71c6fcb38d819262f344f74c71"}
OLDER = ("cmma-timeline", "cmma-source-review", "cmma-all-unseen", "cmma-untouched")
PER_CLASS = {"train": 32, "valid": 20}
AUTHOR_SPLIT = {"train": "train", "valid": "dev"}
MIN_SECONDS, MAX_SECONDS = 1.8, 8.


class ExcludedMedia(ValueError):
    """The verified official member cannot be used as a two-track example."""


def exclude(cache):
    sources, hashes, receipts = set(), set(), {}
    for name in OLDER:
        path = cache / name / "cohort.json"
        rows = json.loads(path.read_text("utf8"))["rows"]
        receipts[name] = sha_file(path)
        sources.update(row["id"].split("/")[0] for row in rows)
        hashes.update(row["raw_sha256"] for row in rows)
    held_out_sources = len(sources)
    prepared = cache / "full/media"
    count = 0
    for path in prepared.glob("*/*.npz"):
        with np.load(path, allow_pickle=False) as item:
            info = json.loads(item["info"].item())
            hashes.add(info["source_sha256"])
        sources.add(path.parent.name)
        count += 1
    if count != 4403:
        raise ValueError(f"Expected all 4,403 prepared CH-SIMS clips for byte exclusion, found {count}")
    return sources, hashes, receipts, held_out_sources


def archive_index(output):
    path = output / "archive-index.json"
    properties = ("header_offset", "compress_size", "compress_type", "file_size", "CRC")
    if path.is_file():
        checkpoint = json.loads(path.read_text("utf8"))
        if checkpoint["url"] != URL or checkpoint["length"] != LENGTH:
            raise ValueError("The cached member index must describe the pinned official range archive")
        index = {}
        for name, fields in checkpoint["members"].items():
            entry = ZipInfo(name)
            for key in properties:
                setattr(entry, key, fields[key])
            index[name] = entry
        return index
    with ZipFile(ArchiveIndex()) as archive:
        index = {entry.filename: entry for entry in archive.infolist()
                 if entry.filename == "CMMA/train/text/train.csv" or
                 (entry.filename.startswith(("CMMA/train/video/", "CMMA/dev/video/")) and entry.filename.endswith(".mp4"))}
    save_json(path, {"url": URL, "length": LENGTH, "members": {name: {key: getattr(entry, key) for key in properties}
                                                             for name, entry in index.items()}})
    return index


def annotations(cache, output, index):
    data = {}
    for split in PER_CLASS:
        path = output / f"author-{AUTHOR_SPLIT[split]}.csv"
        if path.is_file():
            payload = path.read_bytes()
        elif split == "train":
            payload = read_member(index["CMMA/train/text/train.csv"])
        else:
            payload = (cache / "cmma-untouched/author-dev.csv").read_bytes()
        if hashlib.sha256(payload).hexdigest() != ANNOTATION_SHA[split]:
            raise ValueError(f"The official {split} annotation file changed")
        if not path.is_file():
            write_atomic(path, payload)
        data[split] = payload
    return data


def candidates(split, payload, index, excluded, seed=SEED):
    phase = AUTHOR_SPLIT[split]
    table = csv.DictReader(io.StringIO(payload.decode("gb18030")))
    key = next(field for field in table.fieldnames if field.casefold() in ("conversationid", "coversationid"))
    pools = {label: [] for label in LABELS}
    for row in table:
        if row["Sentiment"] not in pools:
            continue
        source, clip = (row[key] or "").strip(), (row["UtteranceID"] or "").strip()
        if not re.fullmatch(r"C_\d+", source) or not re.fullmatch(rf"{source}_U_\d+", clip):
            continue
        member = f"CMMA/{phase}/video/{source}/{clip}.mp4"
        try:
            duration = seconds(row["EndTime"] or "") - seconds(row["StartTime"] or "")
        except ValueError:
            continue
        if source in excluded or member not in index or not MIN_SECONDS <= duration <= MAX_SECONDS:
            continue
        order = hashlib.sha256(f"{seed}|{split}|{clip}".encode("ascii")).hexdigest()
        label = row["Sentiment"]
        pools[label].append({"id": f"{source}/{clip}", "member": member, "truth": {"full": label},
                             "author_duration_s": round(duration, 3), "selection_hash": order})
    return {label: sorted(rows, key=lambda row: row["selection_hash"]) for label, rows in pools.items()}


def reserve(pool, used):
    for row in pool:
        source = row["id"].split("/")[0]
        if source not in used:
            used.add(source)
            return row
    raise ValueError("Not enough unused official conversations for the frozen selection")


def audio_video(payload):
    try:
        with av.open(io.BytesIO(payload)) as media:
            if not media.streams.audio or not media.streams.video:
                raise ExcludedMedia("Original clip lacks an audio or video stream")
            audio, video = media.streams.audio[0], media.streams.video[0]
            observed = set()
            for packet in media.demux(audio, video):
                if packet.stream.index in observed:
                    continue
                if any(packet.decode()):
                    observed.add(packet.stream.index)
                if observed == {audio.index, video.index}:
                    return {"decoded_audio_frame": True, "decoded_video_frame": True,
                            "audio_stream_index": audio.index, "video_stream_index": video.index,
                            "sample_rate": audio.codec_context.sample_rate, "width": video.codec_context.width,
                            "height": video.codec_context.height}
    except av.error.FFmpegError as exc:
        raise ExcludedMedia(f"Invalid audio/video decoding: {exc}") from exc
    raise ExcludedMedia("No usable frame decoded on both streams")


def fetch(index, directory, row):
    member = index[row["member"]]
    path = directory / "raw" / f"{row['id']}.mp4"
    content = path.read_bytes() if path.is_file() else None
    if content is None or len(content) != member.file_size or zlib.crc32(content) != member.CRC:
        content = read_member(member)
    streams = audio_video(content)
    return path, content, {**row, "raw_sha256": hashlib.sha256(content).hexdigest(),
                           "official_member_crc32": f"{member.CRC:08x}", "streams": streams}


def prepare(cache, output, workers):
    with ThreadPoolExecutor(max_workers=2) as pool:
        excluded = pool.submit(exclude, cache)
        index = archive_index(output)
        data = annotations(cache, output, index)
        used, hashes, excluded_receipts, heldout = excluded.result()
    available = {split: candidates(split, payload, index, used) for split, payload in data.items()}
    pools = {split: {label: iter(candidates_) for label, candidates_ in group.items()} for split, group in available.items()}
    config = {split: {"source": f"CMMA official {AUTHOR_SPLIT[split]}", "author_split": AUTHOR_SPLIT[split],
                     "purpose": "development", "selection": SEED, "labels_sha256": ANNOTATION_SHA[split],
                     "labels_source": {"train": "CMMA/train/text/train.csv", "valid": DEV_SOURCE}[split],
                     "classes_requested": dict.fromkeys(LABELS, PER_CLASS[split]),
                     "author_duration_seconds": [MIN_SECONDS, MAX_SECONDS], "one_clip_per_conversation": True,
                     "excluded_heldout_cmma_conversations": heldout, "excluded_cmma_cohort_sha256": excluded_receipts,
                     "excluded_prepared_chsims_utterances": 4403}
              for split in PER_CLASS}
    rows, rejected = {}, {split: [] for split in PER_CLASS}
    for split, count in PER_CLASS.items():
        path = output / split / "selection.json"
        if not path.is_file():
            continue
        checkpoint = json.loads(path.read_text("utf8"))
        if any(checkpoint.get(key) != value for key, value in config[split].items()):
            raise ValueError(f"The resumed {split} selection must use the same official inputs")
        available_rows = {row["id"]: row for group in available[split].values() for row in group}
        rows[split] = checkpoint["rows"]
        rejected[split] = checkpoint.get("rejected_members", [])
        if (any(available_rows.get(row["id"]) != row for row in rows[split]) or
                any(sum(row["truth"]["full"] == label for row in rows[split]) != count for label in LABELS)):
            raise ValueError(f"The resumed {split} selection has an invalid member or class count")
        selected_sources = {row["id"].split("/")[0] for row in rows[split]}
        if len(selected_sources) != len(rows[split]) or selected_sources & used:
            raise ValueError(f"The resumed {split} selection overlaps reserved sources")
        used.update(selected_sources)
        used.update(row["id"].split("/")[0] for row in rejected[split])
    for split, count in PER_CLASS.items():
        if split not in rows:
            rows[split] = [reserve(pools[split][label], used) for label in LABELS for _ in range(count)]
        else:
            rows[split] = sorted(rows[split], key=lambda row: (LABELS.index(row["truth"]["full"]), row["selection_hash"]))

    def plan(split):
        save_json(output / split / "selection.json", {**config[split], "rows": sorted(rows[split], key=lambda r: r["id"]),
                                                      "rejected_members": rejected[split]})

    for split in PER_CLASS:
        plan(split)
    print("Selections frozen", {split: len(selected) for split, selected in rows.items()}, flush=True)
    ready = {split: {} for split in PER_CLASS}
    pending = [(split, rows[split][class_index * count + position])
               for position in range(max(PER_CLASS.values())) for class_index in range(len(LABELS))
               for split, count in PER_CLASS.items() if position < count]
    download(output, workers, index, rows, config, ready, pending, pools, used, hashes, rejected, plan)


def download(output, workers, index, rows, config, ready, pending, pools, used, hashes, rejected, plan):
    retries = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending:
            work = {pool.submit(fetch, index, output / split, row): (split, row) for split, row in pending}
            pending = []
            failures = []
            for future, (split, row) in work.items():
                try:
                    path, content, verified = future.result()
                    digest = verified["raw_sha256"]
                    if digest in hashes:
                        raise ExcludedMedia("Duplicate raw media in the development or excluded clips")
                except ExcludedMedia as exc:
                    failures.append((split, row, str(exc)))
                    continue
                except (OSError, ValueError) as exc:
                    retries[row["id"]] = retries.get(row["id"], 0) + 1
                    if retries[row["id"]] <= 2:
                        pending.append((split, row))
                    print(f"Range failure for {split}/{row['id']}: {exc}", flush=True)
                    continue
                hashes.add(digest)
                if not path.is_file() or sha_file(path) != digest:
                    write_atomic(path, content)
                if sha_file(path) != digest:
                    raise ValueError(f"The saved raw file does not match the verified member {row['id']}")
                ready[split][row["id"]] = verified
                count = len(ready[split])
                if count == 1 or count % 8 == 0:
                    print(f"{split} verified raw {count}/{len(rows[split])}", flush=True)
                if count == len(rows[split]):
                    save_json(output / split / "cohort.json", {**config[split], "rows": sorted(ready[split].values(), key=lambda r: r["id"]),
                                                               "rejected_members": rejected[split]})
                    print(f"{split} cohort ready: {count} conversations", flush=True)
            for split, row, reason in sorted(failures, key=lambda x: (x[0], x[1]["selection_hash"])):
                rejected[split].append({"id": row["id"], "reason": reason})
                alternate = reserve(pools[split][row["truth"]["full"]], used)
                rows[split].remove(row)
                rows[split].append(alternate)
                pending.append((split, alternate))
                plan(split)
    for split in rows:
        path = output / split / "cohort.json"
        if len(ready[split]) != len(rows[split]) or not path.is_file():
            raise ValueError(f"The final {split} cohort was not fully verified")


def expand_validation(cache, original, output, workers):
    index = archive_index(original)
    payload = annotations(cache, original, index)["valid"]
    used, hashes, _, _ = exclude(cache)
    original_manifests = {split: original / split / "cohort.json" for split in PER_CLASS}
    train, validation = (json.loads(original_manifests[split].read_text("utf8")) for split in PER_CLASS)
    original_rows = validation["rows"]
    for subset in (train, validation):
        sources = {row["id"].split("/")[0] for row in subset["rows"]}
        media = {row["raw_sha256"] for row in subset["rows"]}
        if used & sources or hashes & media or len(sources) != len(subset["rows"]) or len(media) != len(sources):
            raise ValueError("The pilot cohorts must remain source and media disjoint")
        used.update(sources)
        hashes.update(media)
    if any(sum(row["truth"]["full"] == label for row in original_rows) != PER_CLASS["valid"] for label in LABELS):
        raise ValueError("The expanded validation must retain the original balanced cohort")
    available = candidates("valid", payload, index, used, EXPANSION_SEED)
    original_selection = json.loads((original / "valid/selection.json").read_text("utf8"))["rows"]
    if [row["id"] for row in original_selection] != [row["id"] for row in original_rows]:
        raise ValueError("The original validation selection must match the verified data")
    parameters = {**{key: val for key, val in validation.items() if key not in ("rows", "rejected_members")},
                  "selection": EXPANSION_SEED, "pilot_count_retained": len(original_rows),
                  "original_manifest_sha256": {key: sha_file(path) for key, path in original_manifests.items()}}
    path = output / "valid/selection.json"
    rejected = []
    if path.is_file():
        saved = json.loads(path.read_text("utf8"))
        if any(saved.get(key) != value for key, value in parameters.items() if key != "classes_requested"):
            raise ValueError("The resumed expansion must use its original sources and selection seed")
        old_keys = {row["id"] for row in original_selection}
        expanded = [row for row in saved["rows"] if row["id"] not in old_keys]
        rejected = saved.get("rejected_members", [])
        count = len(saved["rows"]) // len(LABELS)
        by_id = {row["id"]: row for group in available.values() for row in group}
        sources = {row["id"].split("/")[0] for row in expanded}
        if (len(sources) != len(expanded) or sources & used or not 60 <= count <= 80
                or any(by_id.get(row["id"]) != row for row in expanded)
                or sum(len(subset) for subset in (expanded, original_selection)) != len(saved["rows"])
                or any(sum(row["truth"]["full"] == label for row in expanded) != count - PER_CLASS["valid"]
                       for label in LABELS)):
            raise ValueError("The resumed expansion is not balanced or contains an invalid source")
        used.update(sources)
        used.update(row["id"].split("/")[0] for row in rejected)
    else:
        for count in range(80, 59, -1):
            current = used.copy()
            streams = {label: iter(cases) for label, cases in available.items()}
            try:
                expanded = [reserve(streams[label], current) for _ in range(count - PER_CLASS["valid"]) for label in LABELS]
            except ValueError:
                continue
            used = current
            break
        else:
            raise ValueError("Fewer than 180 balanced CMMA author-dev conversations are eligible")
    parameters["classes_requested"] = dict.fromkeys(LABELS, count)
    all_rows = {"valid": original_selection + expanded}
    rejections = {"valid": rejected}

    def plan(split):
        save_json(path, {**parameters, "rows": sorted(all_rows[split], key=lambda row: row["id"]),
                         "rejected_members": rejections[split]})

    plan("valid")
    ready = {"valid": {row["id"]: row for row in original_rows}}
    for row in original_rows:
        name = f"{row['id']}.mp4"
        old = original / "valid/raw" / name
        new = output / "valid/raw" / name
        if sha_file(old) != row["raw_sha256"]:
            raise ValueError(f"The original validation video changed for {row['id']}")
        if not new.is_file():
            new.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(old, new)
            except OSError:
                write_atomic(new, old.read_bytes())
        if sha_file(new) != row["raw_sha256"]:
            raise ValueError(f"The expansion must retain the verified pilot bytes for {row['id']}")
    print(f"Expanded validation frozen: {len(all_rows['valid'])} sources, retained {len(original_rows)} raw files", flush=True)
    pools = {"valid": {label: iter(group) for label, group in available.items()}}
    download(output, workers, index, all_rows, {"valid": parameters}, ready,
             [("valid", row) for row in expanded], pools, used, hashes, rejections, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--expand-valid-from", type=Path)
    args = parser.parse_args()
    if args.expand_valid_from is not None:
        expand_validation(args.cache, args.expand_valid_from, args.output, args.workers)
    else:
        prepare(args.cache, args.output, args.workers)


if __name__ == "__main__":
    main()
