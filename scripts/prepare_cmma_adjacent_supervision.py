"""Recover true time-ordered utterance labels from CMMA development conversations."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unicodedata
from zlib import crc32

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.chsims_teacher_data import LABELS, sha_file
from scripts.prepare_cmma_teacher_audit import read_member, seconds


TRAIN_VALID = {"train": "train", "valid": "dev"}
DEV_FOLDER = "cmma-segment-supervision"
HARD_TYPES = {"neutral->negative", "neutral->neutral", "neutral->positive"}
CONTROL_COUNT = {"train": 40, "valid": 30}
EVALUATION_FOLDERS = ("cmma-timeline", "cmma-source-review", "cmma-all-unseen", "cmma-untouched", "cmma-temporal-fresh-test")
SOURCE = r"C_\d+"
PROTOCOL = "cmma_author_timestamped_separate_utterances_v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_clips(runtime):
    first = runtime / "cmma-desktop-visual-development/development.json"
    extra = runtime / "cmma-temporal-development/temporal-development.json"
    prior, extra_doc = read_json(first), read_json(extra)
    splits = {}
    for phase, author in TRAIN_VALID.items():
        records = {}
        for r in prior["cohorts"][f"cmma_{phase}"]["rows"]:
            records[r["id"]] = {"dataset": r["dataset"], "author": author, "label": LABELS[r["truth"]]}
        data = extra_doc["splits"][phase]
        for key, label in zip(data["ids"], data["truth"], strict=True):
            if key in records:
                raise ValueError(f"Additional development repeats {key}")
            records[key] = {"dataset": f"cmma-temporal-development/{phase}", "author": "train", "label": LABELS[label]}
        splits[phase] = records
    sources = {k: {uid.split("/", 1)[0] for uid in rows} for k, rows in splits.items()}
    if sources["train"] & sources["valid"]:
        raise ValueError("Author conversations cross the registered train and validation sources")
    return splits, [first, extra]


def original_annotations(annotation, allowed):
    by_conversation = defaultdict(list)
    with annotation.open(encoding="gb18030", newline="") as text:
        for row in csv.DictReader(text):
            source = row["ConversationID"]
            if source not in allowed:
                continue
            utterance = row["UtteranceID"]
            valid_id = bool(re.fullmatch(SOURCE, source) and re.fullmatch(rf"{source}_U_\d+", utterance))
            speaker = unicodedata.normalize("NFKC", row["Speaker"] or "").strip()
            try:
                t0, t1 = seconds(row["StartTime"]), seconds(row["EndTime"])
            except (ValueError, AttributeError):
                t0, t1 = None, None
            by_conversation[source].append({"id": f"{source}/{utterance}", "speaker": speaker or None,
                "label": row["Sentiment"], "emotion": row["Emotion"], "start": t0, "end": t1,
                "order": int(utterance.rsplit("_", 1)[1]) if valid_id else None})
    for source, rows in by_conversation.items():
        numbered = [r["order"] for r in rows if r["order"] is not None]
        if sorted(set(numbered)) != numbered:
            raise ValueError(f"Duplicated utterances in author annotations: {source}")
    return by_conversation


def registered_cache(runtime, split, author, row, registered, members):
    key = row["id"]
    if key in registered and registered[key]["author"] != author:
        raise ValueError(f"Author split changed for {key}")
    name = registered[key]["dataset"] if key in registered else f"{DEV_FOLDER}/{split}"
    member = f"CMMA/{author}/video/{key}.mp4"
    folder = runtime / name
    has_raw = (folder / "raw" / (key + ".mp4")).is_file()
    has_media = (folder / "media" / (key + ".npz")).is_file()
    has_repr = (folder / "representations" / (key + ".npz")).is_file()
    return {**row, "dataset": name, "member": member, "registered": key in registered, "raw_cached": has_raw,
            "media_cached": has_media, "representations_cached": has_repr, "archived": member in members}


def adjacent_pairs(runtime, split, author, rows, registered, members):
    output = []
    scoped = {r["id"]: r for r in rows}
    for key in set(scoped) & set(registered):
        if registered[key]["label"] != scoped[key]["label"]:
            raise ValueError(f"Registered label differs from author {key}")
    for left, right in zip(rows, rows[1:]):
        if left["order"] is None or right["order"] is None or right["order"] - left["order"] != 1:
            continue
        if not any(r["id"] in registered for r in (left, right)):
            continue
        if not all(r["label"] in LABELS and r["start"] is not None and r["end"] is not None
                   and .55 <= r["end"] - r["start"] <= 20. for r in (left, right)):
            continue
        gap = round(right["start"] - left["end"], 3)
        if not 0. <= gap <= .8 or not left["speaker"] or not right["speaker"]:
            continue
        first, second = [registered_cache(runtime, split, author, r, registered, members) for r in (left, right)]
        if not ((first["archived"] or first["raw_cached"]) and (second["archived"] or second["raw_cached"])):
            continue
        output.append({"split": split, "author_split": author, "source": first["id"].split("/", 1)[0],
                       "id": [first["id"], second["id"]], "labels": [first["label"], second["label"]],
                       "label_pair": f"{first['label']}->{second['label']}",
                       "same_speaker": first["speaker"] == second["speaker"], "gap_s": gap,
                       "windows": [first, second]})
    return output


def build(runtime):
    registered, trust = split_clips(runtime)
    cmma = runtime / "cmma-review-development"
    author_files = {a: cmma / f"author-{a}.csv" for a in ("train", "dev")}
    index_file = cmma / "archive-index.json"
    members = read_json(index_file)["members"]
    rows, audit = {}, {}
    for split, registry in registered.items():
        output = []
        for author, annotation in author_files.items():
            allowed = {uid.split("/", 1)[0] for uid, row in registry.items() if row["author"] == author}
            conversations = original_annotations(annotation, allowed)
            known = {r["id"] for sequence in conversations.values() for r in sequence}
            if any(uid not in known for uid, row in registry.items() if row["author"] == author):
                raise ValueError("The author's CSV does not cover the registered development identifiers")
            for source in sorted(allowed):
                output.extend(adjacent_pairs(runtime, split, author, conversations[source], registry, members))
        rows[split] = output
        stats = {}
        for name, subset in (("same_speaker", [r for r in output if r["same_speaker"]]),
                             ("different_speaker", [r for r in output if not r["same_speaker"]])):
            caches = {"available_archive_or_disk": subset,
                      "both_raw_cached": [r for r in subset if all(w["raw_cached"] for w in r["windows"])],
                      "both_feature_cached": [r for r in subset if all(w["media_cached"] and w["representations_cached"]
                                                                       for w in r["windows"])]}
            stats[name] = {status: dict(sorted(Counter(r["label_pair"] for r in group).items())) for status, group in caches.items()}
        audit[split] = {"registered_clips": len(registry), "registered_sources": len({k.split("/", 1)[0] for k in registry}),
                        "pair_counts": stats}
    return {"protocol": PROTOCOL,
            "target_scope": "author human sentiment per utterance; no labels for midpoints or synthetic pair-global sentiment",
            "pair_time_s": {"minimum_utterance_length": .55, "maximum_utterance_length": 20., "allowed_gap": [0., .8]},
            "inputs": {str(p.relative_to(runtime)): sha_file(p) for p in (*trust, *author_files.values(), index_file)},
            "split_overlap_sources": 0, "audit": audit, "splits": rows}


def planned(document):
    chosen = {}
    for split, rows in document["splits"].items():
        typed = [r for r in rows if r["same_speaker"] and r["label_pair"] in HARD_TYPES]
        controls, consumed = [], {r["source"] for r in typed if r["label_pair"] != "neutral->neutral"}
        control_rows = sorted((r for r in typed if r["label_pair"] == "neutral->neutral"),
                              key=lambda r: sha256(f"{PROTOCOL}|{split}|{r['id']}".encode("utf-8")).digest())
        for row in control_rows:
            if row["source"] in consumed:
                continue
            controls.append(row)
            consumed.add(row["source"])
            if len(controls) == CONTROL_COUNT[split]:
                break
        if len(controls) != CONTROL_COUNT[split]:
            raise ValueError(f"Insufficient distinct neutral control sources in {split}")
        chosen[split] = [r for r in typed if r["label_pair"] != "neutral->neutral"] + controls
    return {**document, "selection": "all registered neutral-to-polar pairs plus hash-selected source-matched neutral controls",
            "selected": chosen}


def raw_file(runtime, window):
    return runtime / window["dataset"] / "raw" / (window["id"] + ".mp4")


def new_windows(document):
    result = {}
    for split in document["selected"].values():
        for row in split:
            for window in row["windows"]:
                if not window["registered"]:
                    result[window["id"]] = window
    return list(result.values())


def fetch(runtime, document):
    from scripts.chsims_teacher_data import write_atomic

    archive = read_json(runtime / "cmma-review-development/archive-index.json")["members"]
    windows = new_windows(document)

    def get_one(window):
        entry = SimpleNamespace(filename=window["member"], **archive[window["member"]])
        target = raw_file(runtime, window)
        if target.is_file() and target.stat().st_size == entry.file_size and crc32(target.read_bytes()) == entry.CRC:
            return
        write_atomic(target, read_member(entry))

    with ThreadPoolExecutor(max_workers=10) as pool:
        for count, _ in enumerate(pool.map(get_one, windows), start=1):
            if count % 12 == 0 or count == len(windows):
                print(f"Verified original CMMA utterances {count}/{len(windows)}", flush=True)


def encode(runtime, document):
    from scripts import chsims_teacher_data as pipeline
    from scripts.benchmark_chsims_teacher import prepared
    from scripts.chsims_omni_teacher import OmniTeacher
    import numpy as np
    import torch

    pipeline.ROOT, pipeline.CACHE = runtime.parents[1], runtime
    windows = new_windows(document)
    extractor = pipeline.make_preparer(runtime, device="cuda")
    for count, window in enumerate(windows, start=1):
        folder = runtime / window["dataset"]
        extractor(raw_file(runtime, window), folder / "media" / (window["id"] + ".npz"))
        if count % 12 == 0 or count == len(windows):
            print(f"Preprocessed new CMMA utterances {count}/{len(windows)}", flush=True)
    del extractor
    gc.collect()
    torch.cuda.empty_cache()
    teacher = OmniTeacher(runtime / "omni-3b")
    for start in range(0, len(windows), 6):
        batches = []
        for window in windows[start:start + 6]:
            key = window["id"]
            folder = runtime / window["dataset"]
            text, _, frames, _ = prepared(folder, key)
            media_digest = sha_file(folder / "media" / (key + ".npz"))
            representation_path = folder / "representations" / (key + ".npz")
            receipt_path = folder / "teacher" / (key + ".json")
            if representation_path.is_file() and receipt_path.is_file():
                previous = read_json(receipt_path)
                if (previous["media_sha256"] == media_digest
                        and previous["representations_sha256"] == sha_file(representation_path)
                        and previous["model"] == teacher.identity):
                    continue
            if len(frames):
                batches.append((key, folder, text, frames, media_digest))
        if batches:
            _, vision = teacher.score("visual", [{"video": frames} for _, _, _, frames, _ in batches], capture=True)
            text_batch = [i for i, (_, _, info, _, _) in enumerate(batches) if info["text"]]
            text_vectors = {}
            if text_batch:
                _, encodings = teacher.score("text", [{"text": batches[i][2]["text"]} for i in text_batch], capture=True)
                text_vectors = dict(zip(text_batch, encodings, strict=True))
            for i, ((key, folder, _, _, media_hash), visual) in enumerate(zip(batches, vision, strict=True)):
                vector = {f"visual_{name}": feature for name, feature in visual.items()}
                vector.update({f"text_{name}": feature for name, feature in text_vectors.get(i, {}).items()})
                buffer = BytesIO()
                np.savez(buffer, **vector)
                payload = buffer.getvalue()
                pipeline.write_atomic(folder / "representations" / (key + ".npz"), payload)
                record = {"media_sha256": media_hash, "representations_sha256": sha256(payload).hexdigest(), "model": teacher.identity}
                pipeline.write_atomic(folder / "teacher" / (key + ".json"),
                                      (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
        done = min(start + 6, len(windows))
        if done % 12 == 0 or done == len(windows):
            print(f"Encoded new CMMA utterances {done}/{len(windows)}", flush=True)


def evaluation_separation(runtime, pairs, pair_hashes):
    import numpy as np

    used_hashes = set.union(*pair_hashes.values())
    sources = {r["source"] for split in pairs.values() for r in split}
    cmma_folders = {}
    for folder in EVALUATION_FOLDERS:
        manifest = runtime / folder / "cohort.json"
        entries = read_json(manifest)["rows"]
        if sources & {r["id"].split("/")[0] for r in entries} or used_hashes & {r["raw_sha256"] for r in entries}:
            raise ValueError(f"Development annotations overlap the frozen evaluation manifest in {folder}")
        cmma_folders[folder] = {"manifest_sha256": sha_file(manifest), "clips": len(entries)}
    chsims = 0
    for path in (runtime / "full/media").glob("*/*.npz"):
        with np.load(path, allow_pickle=False) as media:
            if json.loads(media["info"].item())["source_sha256"] in used_hashes:
                raise ValueError(f"Development movie bytes already appear in CH-SIMS: {path}")
        chsims += 1
    if chsims == 0:
        raise ValueError("No CH-SIMS raw receipts were checked")
    return {"cross_split_same_source": 0, "cross_split_same_raw_bytes": 0, "cmma_eval": cmma_folders,
            "chsims_all_splits_raw_hashes": chsims, "shared_cmma_eval_source_or_raw": 0, "shared_chsims_raw": 0}


def export(runtime, planning, output):
    from scripts.benchmark_chsims_teacher import save_json
    import numpy as np

    chosen = read_json(planning)
    rows, rejected, hashes = {}, {}, {}
    for split, selected in chosen["selected"].items():
        accepted, failures = [], []
        for pair in selected:
            first, second = pair["windows"]
            info = {"source": pair["source"], "early_id": first["id"], "late_id": second["id"],
                    "early_dataset": first["dataset"], "late_dataset": second["dataset"],
                    "early_class": first["label"], "late_class": second["label"],
                    "gap_ms": round(1000 * pair["gap_s"]), "author_split": pair["author_split"]}
            for half, window in (("early", first), ("late", second)):
                key = window["id"]
                dataset = runtime / window["dataset"]
                media, vector = (dataset / name / (key + ".npz") for name in ("media", "representations"))
                if not media.is_file() or not vector.is_file():
                    failures.append({**info, "missing": half})
                    break
                receipt = read_json(dataset / "teacher" / (key + ".json"))
                if receipt["media_sha256"] != sha_file(media) or receipt["representations_sha256"] != sha_file(vector):
                    raise ValueError(f"Encoding is no longer valid for {key}")
                origin = sha_file(raw_file(runtime, window))
                with np.load(media, allow_pickle=False) as data, np.load(vector, allow_pickle=False) as embeddings:
                    if json.loads(data["info"].item())["source_sha256"] != origin:
                        raise ValueError(f"Raw file no longer matches features for {key}")
                    if "visual_frames" not in embeddings or len(data["pcm"]) == 0:
                        failures.append({**info, "unavailable": half})
                        break
                info.update({f"{half}_raw_sha256": origin, f"{half}_media_sha256": receipt["media_sha256"],
                             f"{half}_representations_sha256": receipt["representations_sha256"],
                             f"{half}_emotion": window["emotion"], f"{half}_span_s": [window["start"], window["end"]]})
            else:
                accepted.append(info)
        name = "validation" if split == "valid" else split
        rows[name], rejected[name] = accepted, failures
        hashes[name] = {r[k] for r in accepted for k in ("early_raw_sha256", "late_raw_sha256")}
    if hashes["train"] & hashes["validation"]:
        raise ValueError("Raw media overlaps across the temporal training and validation splits")
    if {r["source"] for r in rows["train"]} & {r["source"] for r in rows["validation"]}:
        raise ValueError("A conversation appears in both temporal development splits")
    stats = {k: dict(Counter(f"{r['early_class']}->{r['late_class']}" for r in v)) for k, v in rows.items()}
    save_json(output, {"protocol": PROTOCOL, "inputs": chosen["inputs"], "planning_sha256": sha_file(planning),
                       "selection": chosen["selection"], "scope": chosen["target_scope"], "rows": rows,
                       "train": rows["train"], "validation": rows["validation"], "excluded": rejected, "counts": stats,
                       "separation": evaluation_separation(runtime, rows, hashes)})
    print(stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--action", choices=("plan", "fetch", "encode", "export"), default="plan")
    args = cli.parse_args()
    if args.action == "plan":
        document = planned(build(args.runtime))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(document["audit"], ensure_ascii=False), flush=True)
    elif args.action == "export":
        export(args.runtime, args.output, args.output.with_name("pairs-export.json"))
    else:
        document = read_json(args.output)
        (fetch if args.action == "fetch" else encode)(args.runtime, document)
