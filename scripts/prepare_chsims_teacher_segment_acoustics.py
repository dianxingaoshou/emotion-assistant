"""Extract acoustic posteriors from each original, waveform-only clip half."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emotion_assistant.foundation_fusion import cue_scores
from emotion_assistant.models import ModelHub, VERSIONS, _canonical
from scripts import evaluate_chsims_teacher_cmma_window_vision as audit
from scripts import prepare_chsims_teacher_cmma_window_vision as registry
from scripts.chsims_omni_model_comparison import predict
from scripts.prepare_chsims_teacher_timeline import DIRECTORY, RATE, speech_quality, speech_rows


FROZEN = audit.FROZEN
LABELS = tuple(FROZEN.LABELS)
PROTOCOL = "two_native_waveform_acoustic_halves_v1"
MIN_VOICE_S = .35
AUDIO_WEIGHTS = ("config.yaml", "configuration.json", "model.pt", "tokens.txt")
SCORE_NAMES = ("cue_scores", "emotion2vec_scores")


def plan_development(path):
    original = FROZEN.read_json(path)
    datasets, counts = {}, {}
    for key, cohort in original["cohorts"].items():
        selected = [row for row in cohort["rows"] if row["eligible"]]
        counts[key] = {"n": cohort["n"], "actual_complete": len(selected)}
        for row in selected:
            datasets.setdefault(row["dataset"], []).append(row["id"])
    return {"protocol": PROTOCOL, "selection_uses_labels": False, "source_development_sha256": FROZEN.sha_file(path),
            "cohorts": counts, "datasets": [{"path": path, "ids": ids} for path, ids in datasets.items()]}


def plan_heldout(cache, frozen_policy):
    config = FROZEN.read_json(frozen_policy)
    if not isinstance(config, dict) or not config:
        raise ValueError("A frozen model is required before requesting held-out waveform features")
    datasets, counts = [], {}
    for key, dataset, _, report_path, count in audit.prior.cohort_paths(cache):
        report = audit.prior.feature_report(report_path, count)
        blocks = FROZEN.robust.original_blocks(dataset, report)
        actual = FROZEN.robust.observed_mask(blocks) == FROZEN.robust.WHOLE["complete"]
        ids = [row["id"] for row, complete in zip(report["rows"], actual, strict=True) if complete]
        if ids:
            datasets.append({"path": dataset.relative_to(cache.parent).as_posix(), "ids": ids})
        counts[key] = {"n": count, "actual_complete": len(ids), "source_feature_report_sha256": FROZEN.sha_file(report_path),
                       "test_ids_sha256": report["selected_ids_sha256"]}
    return {"protocol": PROTOCOL, "selection_uses_labels": False, "frozen_policy_sha256": FROZEN.sha_file(frozen_policy),
            "cohorts": counts, "datasets": datasets}


def initialize(model_dir, specialist, device):
    from importlib.metadata import version
    import torch
    from emotion_assistant.capture import SileroVAD
    from emotion_assistant.paths import configure_environment

    configure_environment()
    torch.set_num_threads(2)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Use the isolated CUDA experiment environment")
    hub = ModelHub(model_dir, enable_asr=False)
    status = hub.load_audio_emotion()["audio"]
    if not status["ready"]:
        raise RuntimeError(f"The fixed acoustic model could not load: {status['reason']}")
    model = hub._audio_model
    model.model.to(device).eval()
    model.kwargs["device"] = device
    asset = FROZEN.read_json(specialist)["specialists"]["window_audio"]
    if asset["features"] != ["audio_speech"] or set(asset["scales"]) != {"audio_speech"}:
        raise ValueError("The window specialist must be based exclusively on its acoustic embedding")
    vad_path = model_dir / "vad/silero_vad.onnx"
    identity = {"protocol": PROTOCOL, "implementation_sha256": FROZEN.sha_file(Path(__file__)), "input": "original mono 16k PCM only",
                "weights": {name: FROZEN.sha_file(model_dir / "emotion2vec_plus_seed" / name) for name in AUDIO_WEIGHTS},
                "manufacturer": VERSIONS["audio"], "vad_sha256": FROZEN.sha_file(vad_path), "device": device,
                "torch": str(torch.__version__), "funasr": version("funasr"), "minimum_voiced_s": MIN_VOICE_S,
                "window_audio_specialist_sha256": FROZEN.sha_file(specialist)}
    return model, SileroVAD(vad_path), asset, identity


def audio_indices(duration, count):
    midpoint = round(duration / 2 * RATE)
    last = round(duration * RATE)
    return ((0, min(midpoint, count)), (min(midpoint, count), min(last, count)))


def from_pcm(pcm, start, end, lo, hi, vad):
    duration = end - start
    voice, snr = speech_quality(speech_rows(pcm, (start, end), vad)) if hi > lo else (0., 0.)
    voice = min(duration, max(0., voice))
    samples = pcm[lo:hi]
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if len(samples) else 0.
    clipping = float(np.mean(np.abs(samples) >= .995)) if len(samples) else 0.
    quality = min(1., voice / 1.25) * min(1., rms / .015) * max(0., 1. - clipping / .05) * (.4 + .6 * snr)
    status = ("no_waveform_samples" if not len(samples) else "insufficient_voiced_audio" if voice < MIN_VOICE_S else
              "noninformative_waveform" if rms < .002 or clipping >= .05 else "scored")
    result = {"start": start, "end": end, "duration": duration, "samples_start": lo, "samples_stop": hi,
              "voiced": voice, "coverage": voice / duration, "snr": snr, "rms": rms, "clipping": clipping, "quality": quality,
              "available": status == "scored", "status": status, "cue_scores": None, "emotion2vec_scores": None}
    return result, np.ascontiguousarray(samples) if result["available"] else None


def observations(path, identifier, fingerprint, vad):
    with np.load(path, allow_pickle=False) as item:
        info = json.loads(item["info"].item())
        pcm = item["pcm"]
    duration = float(info["duration_s"])
    if pcm.ndim != 1 or pcm.dtype != np.float32 or not np.isfinite(pcm).all() or not np.isfinite(duration) or duration <= 0:
        raise ValueError(f"The original audio timeline is invalid in {identifier}")
    spans = ((0., duration / 2), (duration / 2, duration))
    evidence = [from_pcm(pcm, *span, *samples, vad) for span, samples in zip(spans, audio_indices(duration, len(pcm)), strict=True)]
    return {"id": identifier, "media_sha256": fingerprint, "raw_sha256": info["source_sha256"], "duration": duration,
            "total_audio_samples": len(pcm), "windows": [window for window, _ in evidence]}, [audio for _, audio in evidence]


def score_windows(model, asset, windows, audio):
    if not windows:
        return
    evidence = model.generate(input=audio, fs=RATE, granularity="utterance", extract_embedding=True,
                              cache={}, batch_size=len(audio))
    if len(evidence) != len(windows):
        raise ValueError("Audio model output count does not match the generated waveform windows")
    vectors = np.stack([item["feats"] for item in evidence]).astype(float)
    if vectors.shape != (len(windows), 768) or not np.isfinite(vectors).all():
        raise ValueError("The acoustic encoder did not return valid frozen representations")
    encoded = predict(asset, {"audio_speech": vectors}, None)
    if not np.isfinite(encoded).all() or not np.allclose(encoded.sum(1), 1.):
        raise ValueError("The calibrated window acoustic posterior is invalid")
    for item, result, posterior in zip(evidence, windows, encoded, strict=True):
        values = np.asarray(item["scores"], dtype=float)
        if values.shape != (len(item["labels"]),) or not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.):
            raise ValueError("The native acoustic model probability vector is invalid")
        projected = _canonical(dict(zip(item["labels"], values.tolist(), strict=True)))
        score, mass = cue_scores({"scores": projected, "quality": result["quality"], "coverage": result["coverage"]})
        result["native_uncertain_mass"] = projected["uncertain"]
        result["cue_quality"] = mass
        if score is not None:
            result["cue_scores"] = dict(zip(LABELS, score.tolist(), strict=True))
        result["emotion2vec_scores"] = dict(zip(LABELS, posterior.tolist(), strict=True))


def process_dataset(dataset, ids, stack, cache, batch_size):
    model, vad, asset, identity = stack
    rows, started = [], perf_counter()
    for offset in range(0, len(ids), batch_size):
        pending, windows, waveforms = [], [], []
        for identifier in ids[offset:offset + batch_size]:
            path = dataset / "media" / f"{identifier}.npz"
            digest = FROZEN.sha_file(path)
            memo = cache / f"{digest}.json"
            previous = FROZEN.read_json(memo) if memo.is_file() else {}
            if (previous.get("identity") == identity and previous["row"]["id"] == identifier
                    and previous["row"]["media_sha256"] == digest):
                rows.append(previous["row"])
                continue
            row, current = observations(path, identifier, digest, vad)
            pending.append((memo, row))
            rows.append(row)
            for record, samples in zip(row["windows"], current, strict=True):
                if samples is not None:
                    windows.append(record)
                    waveforms.append(samples)
        score_windows(model, asset, windows, waveforms)
        for memo, row in pending:
            FROZEN.save_json(memo, {"identity": identity, "row": row})
        count = min(offset + batch_size, len(ids))
        if count % 128 < batch_size or count == len(ids):
            print(f"{dataset.name} {count}/{len(ids)} clips in {perf_counter() - started:.1f}s", flush=True)
    scores = {name: sum(window[name] is not None for row in rows for window in row["windows"]) for name in SCORE_NAMES}
    print(f"{dataset.name} acoustic coverage {scores}", flush=True)
    return rows


def extract(runtime, jobs_path, output, frozen_policy, model_dir, specialist, device, batch_size):
    digest = FROZEN.sha_file(frozen_policy) if frozen_policy else None
    doc = FROZEN.read_json(jobs_path)
    if doc["protocol"] != PROTOCOL or doc["selection_uses_labels"] is not False:
        raise ValueError("Acoustic extraction consumes a label-free scope and matching two-half protocol")
    jobs = list(registry.valid_jobs(runtime, doc, digest))
    stack = initialize(model_dir, specialist, device)
    cache = output.parent / "acoustic-cache"
    datasets = [{"path": source, "rows": process_dataset(dataset, ids, stack, cache, batch_size)}
                for source, dataset, ids in jobs]
    FROZEN.save_json(output, {"protocol": PROTOCOL, "model_identity": stack[-1], "jobs_sha256": FROZEN.sha_file(jobs_path),
                              "frozen_policy_sha256": digest, "datasets": datasets})


def verify_receipt(jobs_path, receipt_path, policy_path=None, identity=None):
    jobs, receipt = map(FROZEN.read_json, (jobs_path, receipt_path))
    digest = FROZEN.sha_file(policy_path) if policy_path else None
    if (jobs.get("selection_uses_labels") is not False or jobs["protocol"] != PROTOCOL or receipt["protocol"] != PROTOCOL
            or receipt["jobs_sha256"] != FROZEN.sha_file(jobs_path) or receipt["frozen_policy_sha256"] != digest
            or jobs.get("frozen_policy_sha256") != digest or (identity is not None and receipt["model_identity"] != identity)):
        raise ValueError("Acoustic receipts must match the authorized jobs, frozen model and extraction identity")
    requested = {part["path"]: part["ids"] for part in jobs["datasets"]}
    returned = {part["path"]: part["rows"] for part in receipt["datasets"]}
    if (set(requested) != set(returned) or len(requested) != len(jobs["datasets"]) or len(returned) != len(receipt["datasets"])
            or any([row["id"] for row in rows] != requested[path] or len(set(requested[path])) != len(rows)
                   for path, rows in returned.items())):
        raise ValueError("Requested acoustic rows are not preserved in both membership and order")
    return {path: {row["id"]: row for row in rows} for path, rows in returned.items()}


def verify_physical(dataset, windows, visual_windows=None):
    visual_windows = visual_windows or {}
    for key, record in windows.items():
        path = dataset / "media" / f"{key}.npz"
        with np.load(path, allow_pickle=False) as source:
            info, total = json.loads(source["info"].item()), len(source["pcm"])
        duration = info["duration_s"]
        if (record["media_sha256"] != FROZEN.sha_file(path) or record["raw_sha256"] != info["source_sha256"]
                or record["duration"] != duration or record["total_audio_samples"] != total or len(record["windows"]) != 2):
            raise ValueError(f"Acoustic inputs are not the registered clip in {dataset.name}/{key}")
        spans = ((0., duration / 2), (duration / 2, duration))
        for j, (row, (start, end), (lo, hi)) in enumerate(zip(record["windows"], spans, audio_indices(duration, total), strict=True)):
            if ((row["start"], row["end"], row["duration"]) != (start, end, end - start)
                    or (row["samples_start"], row["samples_stop"]) != (lo, hi)
                    or not 0 <= row["voiced"] <= min(end - start, (hi - lo) / RATE) + 1. / RATE
                    or not np.isclose(row["coverage"], row["voiced"] / (end - start))
                    or not 0 <= row["quality"] <= 1. or row["available"] != (row["emotion2vec_scores"] is not None)
                    or (row["available"] and row["voiced"] < MIN_VOICE_S)):
                raise ValueError(f"Acoustic observations use an inconsistent timeframe in {dataset.name}/{key}")
            if key in visual_windows:
                video = visual_windows[key]
                frame = video["windows"][j]
                if (video["raw_sha256"] != record["raw_sha256"] or video["media_sha256"] != record["media_sha256"]
                        or (start, end) != (frame["start"], frame["end"])):
                    raise ValueError(f"Acoustic and visual half windows diverge in {dataset.name}/{key}")
            for name in SCORE_NAMES:
                posterior = row[name]
                if posterior is not None and (set(posterior) != set(LABELS) or
                        not all(0. <= p <= 1. for p in posterior.values()) or not np.isclose(sum(posterior.values()), 1.)):
                    raise ValueError(f"Invalid acoustic class probabilities ({name}) in {dataset.name}/{key}")


def attach_development(groups, dev_path, jobs_path, receipt_path):
    dev = FROZEN.read_json(dev_path)
    if FROZEN.read_json(jobs_path) != plan_development(dev_path):
        raise ValueError("Development jobs do not match the current full-input scope")
    data = verify_receipt(jobs_path, receipt_path)
    for name, group in groups.items():
        rows = dev["cohorts"][name]["rows"]
        if list(group["ids"]) != [row["id"] for row in rows]:
            raise ValueError("The acoustic receipt cannot join a different ordering of development clips")
        attached = [data.get(row["dataset"], {}).get(row["id"]) for row in rows]
        for row, window, visual in zip(rows, attached, group["window_records"], strict=True):
            if (window is not None) != row["eligible"] or (window and window["raw_sha256"] != row["desktop"]["raw_sha256"]):
                raise ValueError(f"Acoustic scope differs from original media for {row['id']}")
            if window and visual and (visual["media_sha256"] != window["media_sha256"] or
                    [(w["start"], w["end"]) for w in visual["windows"]] != [(w["start"], w["end"]) for w in window["windows"]]):
                raise ValueError(f"Acoustic and visual windows use different source timeframes for {row['id']}")
        group["acoustic_window_records"] = attached
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    dev = sub.add_parser("plan-development")
    dev.add_argument("--development", type=Path, required=True)
    dev.add_argument("--jobs", type=Path, required=True)
    held = sub.add_parser("plan-heldout")
    for key in ("cache", "frozen-policy", "jobs"):
        held.add_argument(f"--{key}", type=Path, required=True)
    run = sub.add_parser("extract")
    for key in ("runtime", "jobs", "output"):
        run.add_argument(f"--{key}", type=Path, required=True)
    run.add_argument("--frozen-policy", type=Path)
    run.add_argument("--models", type=Path)
    run.add_argument("--specialist", type=Path)
    run.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        if args.action != "extract":
            document = (plan_development(args.development) if args.action == "plan-development" else
                        plan_heldout(args.cache, args.frozen_policy))
            FROZEN.save_json(args.jobs, document)
            print({name: row["actual_complete"] for name, row in document["cohorts"].items()}, flush=True)
        else:
            if args.batch < 1:
                parser.error("--batch must be positive")
            runtime = args.runtime.resolve()
            extract(runtime, args.jobs, args.output, args.frozen_policy, args.models or runtime.parents[1] / "models",
                    args.specialist or runtime / "full" / DIRECTORY / "timeline-fusion.json", args.device, args.batch)


if __name__ == "__main__":
    main()
