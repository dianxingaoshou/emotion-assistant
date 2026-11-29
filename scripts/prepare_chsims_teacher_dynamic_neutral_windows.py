"""Prepare matching physical complete-input window evidence for both polarity branches."""

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_chsims_teacher_cmma_window_vision as audit
from scripts import prepare_chsims_teacher_cmma_window_vision as decode
from scripts import prepare_chsims_teacher_desktop_visual_development as development


FROZEN = audit.FROZEN
NEUTRAL = FROZEN.LABELS.index("neutral")
PROTOCOL = "physical_complete_then_teacher_polarity_only"
DEV_JOBS = "development-visual-jobs.json"


def scope(teacher, eligible):
    """Give both learners the same corresponding windows regardless of desktop evidence."""
    teacher = np.asarray(teacher, dtype=float)
    return np.asarray(eligible, dtype=bool) & np.isfinite(teacher).all(axis=1) & (teacher.argmax(1) != NEUTRAL)


def development_jobs(path):
    document = FROZEN.read_json(path)
    sources = {}
    cohorts = {}
    for key, cohort in document["cohorts"].items():
        rows = cohort["rows"]
        if len(rows) != development.EXPECTED[key]:
            raise ValueError(f"Unexpected registered development size in {key}")
        eligible = scope([row["teacher"] for row in rows], [row["eligible"] for row in rows])
        selected = [row for row, use in zip(rows, eligible, strict=True) if use]
        cohorts[key] = {"n": len(rows), "selected": len(selected), "cached_in_original_development": sum(
            row["visual"] is not None for row in selected)}
        for row in selected:
            sources.setdefault(row["dataset"], []).append(row["id"])
    return {"protocol": PROTOCOL, "selection_uses_labels": False, "source_development_sha256": FROZEN.sha_file(path),
            "source_visual_policy_sha256": document["visual_policy_sha256"], "cohorts": cohorts,
            "datasets": [{"path": source, "ids": ids} for source, ids in sources.items()]}


def development_windows(groups, dev_path, supplemental_path):
    expected = development_jobs(dev_path)
    job_path = supplemental_path.with_name(DEV_JOBS)
    jobs, receipt = (FROZEN.read_json(path) for path in (job_path, supplemental_path))
    dev = FROZEN.read_json(dev_path)
    old_receipt = dev_path.parent.parent / "cmma-window-vision" / "development-visual-evidence.json"
    if FROZEN.sha_file(old_receipt) != dev["visual_receipt_sha256"]:
        raise ValueError("The original visual development receipt changed")
    old_identity = FROZEN.read_json(old_receipt)["model_identity"]
    if (jobs != expected or receipt["jobs_sha256"] != FROZEN.sha_file(job_path)
            or receipt["frozen_policy_sha256"] is not None or receipt["protocol"] != decode.PROTOCOL
            or receipt["model_identity"] != old_identity):
        raise ValueError("The supplemental receipt must be generated from the source-identical development-only jobs")
    validated = merge_windows(jobs, receipt)
    runtime = dev_path.parent.parent
    lookup = {source: audit.check_visual_windows(runtime / source, None, list(rows.values()))
              for source, rows in validated.items()}
    for key, group in groups.items():
        rows = dev["cohorts"][key]["rows"]
        if list(group["ids"]) != [row["id"] for row in rows]:
            raise ValueError(f"Development row order changed in {key}")
        records = []
        selected = scope(group["prior"], group["eligible"])
        for i, row in enumerate(rows):
            added = lookup.get(row["dataset"], {}).get(row["id"])
            if (added is not None) != bool(selected[i]):
                raise ValueError(f"Supplemental coverage disagrees with the common window plan at {row['id']}")
            previous = group["window_records"][i]
            if added and (added["raw_sha256"] != row["desktop"]["raw_sha256"] or (previous and previous != added)):
                raise ValueError(f"Visual evidence changed when expanding the request for {row['id']}")
            records.append(added or previous)
        group["window_records"] = records
        reference, modal = group["reference"], group["modal"]
        whole = np.column_stack((reference, modal[:, :, 0] - modal[:, :, 1], modal[:, :, 1]))
        group["visual"] = development.vision.visual_properties(records, whole)
    return groups


def merge_windows(jobs, receipt, fallback=None):
    """Validate ordered window coverage and merge with the prior visual receipt's records."""
    requested = {part["path"]: part["ids"] for part in jobs["datasets"]}
    received = {part["path"]: part["rows"] for part in receipt["datasets"]}
    if (len(requested) != len(jobs["datasets"]) or len(received) != len(receipt["datasets"])
            or set(requested) != set(received)
            or any([row["id"] for row in received[name]] != ids or len(ids) != len(set(ids))
                   for name, ids in requested.items())):
        raise ValueError("The window receipt must match all requested clip IDs and order")
    combined = {}
    if fallback is not None:
        if fallback["model_identity"] != receipt["model_identity"] or fallback["protocol"] != receipt["protocol"]:
            raise ValueError("Two visual receipts used different frame observers or encoders")
        combined = {part["path"]: {row["id"]: row for row in part["rows"]} for part in fallback["datasets"]}
    for path, camera in received.items():
        current = combined.setdefault(path, {})
        for row in camera:
            identifier = row["id"]
            if identifier in current and current[identifier] != row:
                raise ValueError(f"Duplicate receipts differ for {path}/{identifier}")
            current[identifier] = row
    return combined


def heldout_jobs(cache, args):
    new_hash = FROZEN.sha_file(args.new_policy)
    policy = FROZEN.read_json(args.new_policy)
    if not isinstance(policy, dict):
        raise ValueError("Held-out window generation requires an explicit frozen model")
    source_jobs, source_receipt = map(FROZEN.read_json, (args.previous_jobs, args.previous_receipt))
    original_hash = FROZEN.sha_file(args.previous_model)
    if (source_jobs["selection_uses_labels"] is not False
            or source_jobs["frozen_policy_sha256"] != original_hash
            or source_receipt["frozen_policy_sha256"] != original_hash
            or source_receipt["jobs_sha256"] != FROZEN.sha_file(args.previous_jobs)
            or source_receipt["protocol"] != decode.PROTOCOL):
        raise ValueError("Frozen visual anchor jobs and observations do not match")
    inherited = merge_windows(source_jobs, source_receipt)
    models = {audit.PARENT: args.confirmation, audit.REPLAY.EVIDENCE: args.evidence}
    stack = audit.load_stack(cache, args.previous_model, models)
    _, vision_model, protected, _ = stack
    if source_receipt["model_identity"] != vision_model[0]["window_model_identity"]:
        raise ValueError("The previous visual model requires its original extraction identity")
    jobs, cohorts = [], {}
    for group, dataset, _, report_path, count in audit.prior.cohort_paths(cache):
        report = audit.prior.feature_report(report_path, count)
        path, ids, stamp, _, blocks, released = audit.source_output(cache, group, dataset, report_path, count, report, stack)
        previous = inherited.get(path, {})
        if list(previous) != ids or source_jobs["cohorts"][group] != stamp:
            raise ValueError(f"The frozen visual predecessor's input lineage differs in {group}")
        checked = audit.check_visual_windows(dataset, None, list(previous.values()))
        members = [row["id"] for row in report["rows"]]
        predicted, active = audit.visual.infer_complete(blocks, released, vision_model, protected["experts"], members, checked)
        full = np.zeros(len(members), dtype=bool)
        full[active] = True
        keep = scope(predicted[audit.visual.ARM], full)
        chosen = [member for member, use in zip(members, keep, strict=True) if use]
        additional = [member for member in chosen if member not in previous]
        cohorts[group] = {**stamp, "selected": len(chosen), "cached_in_previous_heldout": len(chosen) - len(additional),
                          "supplemental_requested": len(additional)}
        if additional:
            jobs.append({"path": path, "ids": additional})
    return {"protocol": PROTOCOL, "selection_uses_labels": False, "frozen_policy_sha256": new_hash,
            "source_visual_policy_sha256": original_hash, "source_visual_receipt_sha256": FROZEN.sha_file(args.previous_receipt),
            "cohorts": cohorts, "datasets": jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    dev = commands.add_parser("development")
    dev.add_argument("--development", type=Path, required=True)
    dev.add_argument("--jobs", type=Path, required=True)
    hold = commands.add_parser("heldout")
    for key in ("cache", "jobs", "new-policy", "previous-model", "previous-jobs", "previous-receipt", "confirmation", "evidence"):
        hold.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        jobs = development_jobs(args.development) if args.action == "development" else heldout_jobs(args.cache, args)
        FROZEN.save_json(args.jobs, jobs)
        print({key: item["selected"] for key, item in jobs["cohorts"].items()}, flush=True)


if __name__ == "__main__":
    main()
