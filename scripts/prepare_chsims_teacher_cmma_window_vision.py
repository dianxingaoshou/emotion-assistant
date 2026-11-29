"""Encode only the subtitle-masked frames inside two halves of each original clip."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_chsims_teacher import save_json
from scripts.chsims_omni_model_comparison import predict
from scripts.chsims_teacher_data import FRAME_PERIOD, LABELS, sha_file
from scripts.encode_chsims_timeline_visual import VisionTower
from scripts.prepare_chsims_teacher_timeline import DIRECTORY


PROTOCOL = "two_native_caption_masked_visual_halves"
DEV_ROOTS = {"cmma-review-development-expanded", "cmma-trigger-development", "cmma-trigger-development-extra",
             "cmma-positive-trigger-development"}
HELDOUT_ROOTS = {"full", "cmma-timeline", "cmma-source-review", "cmma-all-unseen", "cmma-untouched"}


def read_json(path):
    return json.loads(path.read_text("utf8"))


def valid_jobs(runtime, document, frozen_digest):
    if frozen_digest is not None and document.get("frozen_policy_sha256") != frozen_digest:
        raise ValueError("Held-out extraction requires an authorized job list from the frozen policy")
    seen = set()
    for job in document["datasets"]:
        name, ids = job["path"], job["ids"]
        relative = Path(name)
        target = (runtime / relative).resolve()
        if (name in seen or not target.is_relative_to(runtime) or relative.is_absolute()
                or ".." in relative.parts or name != relative.as_posix()):
            raise ValueError(f"Noncanonical or repeated extraction dataset: {name}")
        parts = relative.parts
        if frozen_digest is not None:
            if name not in HELDOUT_ROOTS:
                raise ValueError(f"Held-out jobs include an unregistered evaluation dataset: {name}")
            routes = ("evaluation-test.json",) if name == "full" else ("report.json",)
        elif name == "full":
            routes = ("evaluation-train.json", "evaluation-valid.json")
        elif len(parts) == 2 and parts[0] in DEV_ROOTS and parts[1] in ("train", "valid"):
            routes = ("report.json",)
        else:
            raise ValueError(f"Development extraction requires an author training or validation partition: {name}")
        allowed = {row["id"] for route in routes for row in read_json(target / route)["rows"]}
        if len(set(ids)) != len(ids) or not set(ids).issubset(allowed):
            raise ValueError(f"Extraction IDs must match their registered partition exactly: {name}")
        if any(len(id_.split("/")) != 2 or any(not part or part in (".", "..") or "\\" in part or ":" in part
                                             for part in id_.split("/")) for id_ in ids):
            raise ValueError(f"Invalid clip path in {name}")
        seen.add(name)
        yield name, target, ids


def visual_quality(frame):
    """Measure visible content and spatial detail without using face scores."""
    luminance = frame[::2, ::2].mean(axis=2)
    illuminated = luminance > 8.
    if illuminated.mean() < .05:
        return None
    content = luminance[illuminated]
    spread = np.diff(np.percentile(content, (5., 95.))).item()
    x_neighbors = illuminated[:, 1:] & illuminated[:, :-1]
    y_neighbors = illuminated[1:] & illuminated[:-1]
    edges = np.concatenate((np.abs(np.diff(luminance, axis=1))[x_neighbors],
                            np.abs(np.diff(luminance, axis=0))[y_neighbors]))
    detail = float(edges.mean()) if len(edges) else 0.
    return float(np.sqrt(min(1., spread / 72.) * min(1., detail / 12.)))


def load_frame_windows(path, identifier, media_hash):
    with np.load(path, allow_pickle=False) as source:
        info = json.loads(source["info"].item())
        frames = source["video"]
    duration = float(info["duration_s"])
    times = np.asarray(info["frame_times"], dtype=float)
    if (not np.isfinite(duration) or duration <= 0 or frames.shape != (len(times), 224, 224, 3)
            or frames.dtype != np.uint8 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or np.any(times < 0) or np.any(times > duration)):
        raise ValueError(f"Invalid prepared video timeline for {identifier}")
    quality = [visual_quality(frame) for frame in frames]
    records, videos = [], []
    for start, end in ((0., duration / 2), (duration / 2, duration)):
        present = (times >= start) & (times < end)
        usable = np.asarray([score is not None for score in quality], dtype=bool) & present
        active = times[usable]
        covered = np.minimum(np.diff(np.r_[active, end]), FRAME_PERIOD).sum()
        records.append({"start": start, "end": end, "duration": end - start, "frame_count": int(present.sum()),
                        "usable_frames": len(active), "coverage": float(covered / (end - start)),
                        "quality": float(np.mean([quality[index] for index in np.flatnonzero(usable)])) if len(active) else 0.,
                        "frame_times": active.tolist(), "scores": None})
        videos.append(frames[usable] if len(active) else None)
    row = {"id": identifier, "media_sha256": media_hash, "raw_sha256": info["source_sha256"], "duration": duration,
           "masking_implementation_sha256": info["identity"]["source_code"], "windows": records}
    return row, videos


def checked_head(path, encoder):
    config = read_json(path)
    prior = config["timeline"]["vision"]
    if any(encoder.identity[key] != prior[key] for key in ("model", "revision", "weights", "code")):
        raise ValueError("The window head is calibrated on a different visual encoder")
    head = config["specialists"]["window_visual"]
    if head["features"] != ["visual_frames"] or set(head["scales"]) != {"visual_frames"}:
        raise ValueError("The frozen window specialist must use only visual tower embeddings")
    return head


def process_dataset(path, ids, encoder, head, identity, cache, size):
    rows, started = [], perf_counter()
    for start in range(0, len(ids), size):
        needs_scores, clips, pending = [], [], []
        for identifier in ids[start:start + size]:
            source = path / "media" / f"{identifier}.npz"
            stamp = sha_file(source)
            memo = cache / f"{stamp}.json"
            preserved = read_json(memo) if memo.is_file() else {}
            if (preserved.get("identity") == identity and preserved["row"]["id"] == identifier
                    and preserved["row"]["media_sha256"] == stamp):
                rows.append(preserved["row"])
                continue
            row, windows = load_frame_windows(source, identifier, stamp)
            rows.append(row)
            pending.append((memo, row))
            for target, frames in zip(row["windows"], windows, strict=True):
                if frames is not None:
                    clips.append(frames)
                    needs_scores.append(target)
        if clips:
            posterior = predict(head, {"visual_frames": encoder.encode(clips)}, None)
            if not np.isfinite(posterior).all() or not np.allclose(posterior.sum(1), 1.):
                raise ValueError("The calibrated visual specialist returned invalid probabilities")
            for target, probability in zip(needs_scores, posterior, strict=True):
                target["scores"] = dict(zip(LABELS, probability.tolist(), strict=True))
        for memo, row in pending:
            save_json(memo, {"identity": identity, "row": row})
    scored = sum(window["scores"] is not None for row in rows for window in row["windows"])
    print(f"{path.name}: {len(rows)} clips, {scored}/{2 * len(rows)} scored visual windows in {perf_counter() - started:.1f}s",
          flush=True)
    return rows


def extract(runtime, jobs_path, output, frozen_policy, specialist, batch):
    frozen = sha_file(frozen_policy) if frozen_policy is not None else None
    data = jobs_path.read_bytes()
    jobs = list(valid_jobs(runtime, json.loads(data), frozen))
    encoder = VisionTower(runtime / "omni-3b")
    head = checked_head(specialist, encoder)
    identity = {"protocol": PROTOCOL, "implementation_sha256": sha_file(Path(__file__)), "encoder": encoder.identity,
                "visual_specialist_sha256": sha_file(specialist), "frame_sampling_seconds": FRAME_PERIOD,
                "input": "original prepared caption-masked RGB frames only"}
    cache = output.parent / "vision-cache"
    datasets = [{"path": name, "rows": process_dataset(path, ids, encoder, head, identity, cache, batch)}
                for name, path, ids in jobs]
    save_json(output, {"protocol": PROTOCOL, "model_identity": identity, "jobs_sha256": hashlib.sha256(data).hexdigest(),
                       "frozen_policy_sha256": frozen, "datasets": datasets})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-policy", type=Path)
    parser.add_argument("--specialist", type=Path)
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    runtime = args.runtime.resolve()
    specialist = args.specialist or runtime / "full" / DIRECTORY / "timeline-fusion.json"
    with threadpool_limits(limits=4, user_api="blas"):
        extract(runtime, args.jobs, args.output, args.frozen_policy, specialist, args.batch_size)


if __name__ == "__main__":
    main()
