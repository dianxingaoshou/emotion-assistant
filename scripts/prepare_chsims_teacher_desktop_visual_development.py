"""Assemble frozen teacher, basic desktop and visual-window development evidence."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emotion_assistant.foundation_fusion import ASSET, LABELS, bundled_head, cue_scores, predict_with_head
from scripts import chsims_teacher_cmma_window_vision as vision
from scripts import evaluate_chsims_teacher_cmma_window_vision as audit
from scripts.chsims_teacher_timeline import text_quality


FROZEN = audit.FROZEN
PARENT = vision.parent
MODALITIES = ("text", "audio", "visual")
DESKTOP_CUES = ("audio", "visual")
EXPECTED = {"cmma_train": 786, "cmma_valid": 652, "chsims_valid": 645}


def serial_array(values):
    value = np.asarray(values)
    return np.where(np.isfinite(value), value, None).tolist()


def desktop_complete(media_path, head=None):
    if head is None:
        head = bundled_head()
    with np.load(media_path, allow_pickle=False) as entry:
        info = json.loads(entry["info"].item())
    text, audio, visual = (info[name] for name in MODALITIES)
    prediction = predict_with_head(head, text, audio=audio, visual=visual, variant="base")
    if (prediction["status"] not in ("ok", "insufficient_evidence")
            or prediction["foundation_used"] or prediction["audio_embedding_used"]):
        raise ValueError(f"Expected the recording's basic, no-large-model desktop prediction: {media_path}")
    scores = prediction["scores"]
    used = prediction["used_modalities"]
    visible = ("text" in used, audio is not None, visual is not None)
    cues = tuple((cue.get("quality"), cue.get("coverage")) if cue else (None, None) for cue in (audio, visual))
    experts = tuple(cue_scores(cue) for cue in (audio, visual))
    return {"probability": [scores.get(label) for label in LABELS], "label": prediction["label"] or "abstain",
            "used_modalities": used, "available": list(visible),
            "quality": [text_quality(text, info["duration_s"]) if text else None, *[pair[0] for pair in cues]],
            "coverage": [None, *[pair[1] for pair in cues]], "raw_sha256": info["source_sha256"],
            "cues": [serial_array(values) if values is not None else [None] * len(LABELS) for values, _ in experts],
            "cue_quality": [float(quality) for _, quality in experts],
            "cue_valid": [bool(values is not None and quality > 0.) for values, quality in experts]}


def physical_modalities(blocks, released, previous, experts):
    item, active = PARENT.inference_input(blocks, released, experts, previous[1])
    return item, active


def dense_modalities(item, active, n):
    modal = np.full((n, len(MODALITIES), len(LABELS)), np.nan)
    quality = np.full((n, item["quality"].shape[1]), np.nan)
    mask = np.zeros(n, dtype=bool)
    modal[active], quality[active], mask[active] = item["modal"], item["quality"], item["eligible"]
    return modal, quality, mask


def predictions(groups, config):
    """Replay the already frozen gates using the original source-held folds for train."""
    values = {key: item["prior"].copy() for key, item in groups.items()}
    stages = ((vision.U, config["rule"], vision.action), (vision.P, config["positive_rule"], vision.positive_action))
    for target, policy, update in stages:
        if policy is None:
            continue
        probes = None
        if "classifier" in policy:
            hp = {key: val for key, val in policy.items() if key != "classifier"}
            for candidate, result in vision.candidates(groups, True, target=target):
                if {key: val for key, val in candidate.items() if key != "classifier"} == hp:
                    probes = result
                    break
            if probes is None:
                raise ValueError("Could not reproduce the original four-fold visual teacher scores")
        for name, item in groups.items():
            probability = None
            if probes is not None:
                probability = (probes[name] if name == "cmma_train" else vision.segment.probe_probability(
                    vision.design(item, True, target), policy["classifier"]))
            values[name], _ = update(values[name], item["view"], item["visual"], policy, probability)
    return values


def current_cohort(dataset, report, blocks, released, vision_model, experts, windows):
    """Build test-shaped features from one already validated cohort and prepared inputs."""
    if report["models"]["baseline"]["classifier_sha256"] != FROZEN.sha_file(ASSET):
        raise ValueError("Expected the same basic desktop model as the registered controls")
    ids = [row["id"] for row in report["rows"]]
    config, predecessor = vision_model
    physical, active = physical_modalities(blocks, released, predecessor, experts)
    view = vision.whole_view(physical, predecessor[0])
    reference = released.copy()
    reference[active] = view["baseline"]
    candidate, selected = vision.infer_complete(blocks, released, vision_model, experts, ids, windows)
    if not np.array_equal(active, selected):
        raise ValueError("Teacher and mode evidence disagree on full-input eligibility")
    modal, quality, eligible = dense_modalities(physical, active, len(ids))
    whole = np.full((len(ids), view["whole"].shape[1]), np.nan)
    whole[active] = view["whole"]
    records = [windows.get(identifier) for identifier in ids]
    desktop = [desktop_complete(dataset / "media" / f"{identifier}.npz") for identifier in ids]
    result = {"ids": np.asarray(ids), "sources": FROZEN.group_ids(report["rows"]), "prior": candidate[vision.ARM],
              "reference": reference, "base": np.array([row["probability"] for row in desktop], dtype=float),
              "base_labels": np.array([row["label"] for row in desktop]), "base_records": desktop,
              "base_quality": np.asarray([row["quality"] for row in desktop], dtype=float),
              "base_coverage": np.asarray([row["coverage"] for row in desktop], dtype=float),
              "base_cues": np.asarray([row["cues"] for row in desktop], dtype=float),
              "base_cue_quality": np.asarray([row["cue_quality"] for row in desktop], dtype=float),
              "base_cue_valid": np.asarray([row["cue_valid"] for row in desktop], dtype=bool),
              "modal": modal, "modal_available": np.isfinite(modal).all(axis=2), "quality": quality,
              "eligible": eligible, "visual": vision.visual_properties(records, whole), "window_records": records}
    if report["rows"] and "truth" in report["rows"][0]:
        result["truth"] = FROZEN.numbers(report["rows"], "full")
    return result


def foundation_history(cache):
    path = cache.parent.parent / "chsims-foundation"
    fit = FROZEN.read_json(path / "fit.json")
    if fit["model_sha256"] != FROZEN.sha_file(ASSET):
        raise ValueError("The basic desktop asset is not the one documented in the foundation fit")
    records = [json.loads(line) for line in (path / "rows.jsonl").read_text("utf8").splitlines()]
    groups = {str(row["id"]).split("/", 1)[0] for row in records if row["split"] in ("train", "valid")}
    return groups, FROZEN.sha_file(path / "fit.json"), FROZEN.sha_file(path / "rows.jsonl")


def assemble(cache, visual_dir, confirmation, evidence, output):
    model_file = visual_dir / vision.MODEL
    stack = audit.load_stack(cache, model_file, {audit.PARENT: confirmation, audit.REPLAY.EVIDENCE: evidence})
    _, (config, previous), protected, frozen = stack
    scan_file = visual_dir / vision.SCREEN
    receipt_file = visual_dir / "development-visual-evidence.json"
    scan, receipt = map(FROZEN.read_json, (scan_file, receipt_file))
    if (FROZEN.sha_file(scan_file) != config["screen_sha256"] or FROZEN.sha_file(receipt_file) != config["windows_sha256"]
            or scan["label_free"] is not True or receipt["frozen_policy_sha256"] is not None):
        raise ValueError("Use the original development-only screen and visual receipt")
    if tuple(PARENT.intensity.MODALITIES) != MODALITIES:
        raise ValueError("Teacher modality order differs from text/audio/visual")
    source = cache.parent / "cmma-positive-trigger-development" / audit.prior.segment.SCREEN
    source_doc = FROZEN.read_json(source)
    manifests, _, _ = audit.prior.development_lineage(
        cache, source, {"scan_sha256": config["source_screen_sha256"], "audits": source_doc["audits"]})
    groups = vision.read_development(cache, scan, receipt)
    current = predictions(groups, config)
    legacy, fit_hash, rows_hash = foundation_history(cache)
    visual = {part["path"]: {r["id"]: r for r in part["rows"]} for part in receipt["datasets"]}
    records = {group: [] for group in EXPECTED}
    for name, disk in scan["datasets"].items():
        split = disk["partition"]
        dataset = cache.parent / name
        official = split == "chsims_valid"
        report_file = dataset / ("evaluation-valid.json" if official else "report.json")
        report = FROZEN.read_json(report_file)
        if report["models"]["baseline"]["classifier_sha256"] != FROZEN.sha_file(ASSET):
            raise ValueError(f"Basic desktop weight identity differs in {name}")
        ids = [row["id"] for row in disk["rows"]]
        if official:
            archive = confirmation.parent / PARENT.CH_DEV
            if FROZEN.sha_file(archive) != previous[0]["chsims_development_sha256"]:
                raise ValueError("The held-source CH-SIMS teacher archive changed")
            with np.load(archive, allow_pickle=False) as cache_:
                supported = cache_["valid/eligible"]
                eligible_rows = [row for row, use in zip(report["rows"], supported, strict=True) if use]
                if ids != [row["id"] for row in eligible_rows]:
                    raise ValueError("CH-SIMS development order differs from the held-source archive")
                modal, quality = (cache_[f"valid/{key}"][supported] for key in ("modalities", "quality"))
            active = np.ones(len(ids), dtype=bool)
        else:
            if ids != [row["id"] for row in report["rows"]]:
                raise ValueError("CMMA development order differs from the signed source screen")
            features = audit.prior.feature_report(report_file, len(ids))
            blocks = PARENT.robust.original_blocks(dataset, features)
            base, _ = PARENT.robust.robust_predict(blocks, PARENT.intensity.FULL, frozen)
            released = PARENT.supported.infer(blocks, base["teacher"], protected)
            physical, selected = physical_modalities(blocks, released, previous, protected["experts"])
            modal, quality, active = dense_modalities(physical, selected, len(ids))
        start = len(records[split])
        part = groups[split]
        for position, id_ in enumerate(ids):
            i = start + position
            source_id = id_.split("/", 1)[0]
            if source_id != part["sources"][i]:
                raise ValueError(f"Original development source order changed for {name}/{id_}")
            window = visual.get(name, {}).get(id_)
            row = {"id": id_, "source": source_id, "dataset": name, "truth": int(part["truth"][i]),
                   "eligible": bool(active[position]), "prior": serial_array(part["prior"][i]),
                   "teacher": serial_array(current[split][i]), "modal": serial_array(modal[position]),
                   "modal_available": np.isfinite(modal[position]).all(axis=1).tolist(),
                   "teacher_quality": serial_array(quality[position]), "desktop": desktop_complete(dataset / "media" / f"{id_}.npz"),
                   "visual": window, "desktop_foundation_source_seen": bool(official and source_id in legacy)}
            if window is not None and window["raw_sha256"] != row["desktop"]["raw_sha256"]:
                raise ValueError(f"Desktop and window evidence use different video bytes for {name}/{id_}")
            records[split].append(row)
        print(f"Development assembly {name}: {len(ids)} clips, {int(active.sum())} complete", flush=True)
    source_sets = {key: {row["source"] for row in rows} for key, rows in records.items()}
    media = [row["desktop"]["raw_sha256"] for rows in records.values() for row in rows]
    if (any(len(records[key]) != size for key, size in EXPECTED.items()) or len(set(media)) != len(media)
            or source_sets["cmma_train"] & (source_sets["cmma_valid"] | source_sets["chsims_valid"])):
        raise ValueError("Development partitions overlap or no longer match the locked cohorts")
    data = {"version": "desktop-visual-development-v2", "labels": list(LABELS), "modalities": list(MODALITIES),
            "desktop_cue_axes": list(DESKTOP_CUES),
            "protocol": {"cmma_train": "visual heads scored out of source fold", "cmma_valid": "held author-conversation validation",
                         "chsims_valid": "saved CH-SIMS source-held whole inputs; legacy desktop source overlap flagged"},
            "desktop_variant": "desktop_base_v1", "desktop_model_sha256": FROZEN.sha_file(ASSET),
            "desktop_foundation_fit_sha256": fit_hash, "desktop_foundation_manifest_sha256": rows_hash,
            "visual_policy_sha256": FROZEN.sha_file(model_file), "screen_sha256": FROZEN.sha_file(scan_file),
            "visual_receipt_sha256": FROZEN.sha_file(receipt_file), "cmma_development_manifests": manifests,
            "cohorts": {key: {"n": len(rows), "sources": len(source_sets[key]), "rows": rows} for key, rows in records.items()}}
    FROZEN.save_json(output, data)


def load_development(path):
    document = FROZEN.read_json(path)
    groups = {}
    for key, cohort in document["cohorts"].items():
        rows = cohort["rows"]
        desktop = [row["desktop"] for row in rows]
        reference = np.asarray([row["prior"] for row in rows], dtype=float)
        modal = np.asarray([row["modal"] for row in rows], dtype=float)
        whole = np.column_stack((reference, modal[:, :, 0] - modal[:, :, 1], modal[:, :, 1]))
        windows = [row["visual"] for row in rows]
        groups[key] = {"truth": np.array([row["truth"] for row in rows]), "ids": np.array([row["id"] for row in rows]),
                       "sources": np.array([row["source"] for row in rows]),
                       "prior": np.asarray([row["teacher"] for row in rows], dtype=float), "reference": reference,
                       "base": np.asarray([row["probability"] for row in desktop], dtype=float),
                       "base_labels": np.array([row["label"] for row in desktop]), "base_records": desktop,
                       "base_quality": np.asarray([row["quality"] for row in desktop], dtype=float),
                       "base_coverage": np.asarray([row["coverage"] for row in desktop], dtype=float),
                       "base_cues": np.asarray([row["cues"] for row in desktop], dtype=float),
                       "base_cue_quality": np.asarray([row["cue_quality"] for row in desktop], dtype=float),
                       "base_cue_valid": np.asarray([row["cue_valid"] for row in desktop], dtype=bool),
                       "base_seen_source": np.array([row["desktop_foundation_source_seen"] for row in rows]),
                       "modal": modal, "modal_available": np.asarray([row["modal_available"] for row in rows], dtype=bool),
                       "quality": np.asarray([row["teacher_quality"] for row in rows], dtype=float),
                       "eligible": np.asarray([row["eligible"] for row in rows], dtype=bool),
                       "visual": vision.visual_properties(windows, whole), "window_records": windows}
    return groups


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "visual-dir", "confirmation", "evidence", "output"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        assemble(args.cache, args.visual_dir, args.confirmation, args.evidence, args.output)
