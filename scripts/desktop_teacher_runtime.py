"""Extract one local clip and run the frozen desktop research teacher."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BUNDLED_REVIEW_POLICY = ROOT / "research" / "teacher" / "qwen-review-guard-v1.json"


def configure(runtime):
    """Keep the CUDA interpreter authoritative while sharing the decoder dependencies."""
    state = Path(os.environ.get("EMOTION_ASSISTANT_STATE_ROOT", runtime.parents[1])).resolve()
    base = state / ".venv/Lib/site-packages"
    if base.is_dir():
        sys.path.append(str(base))
    from emotion_assistant import paths

    paths.MODELS = state / "models"
    paths.DATA = state / "data"
    paths.configure_environment()
    return paths.MODELS


UNSUPPORTED = ("text_gap", "audio_gap", "visual_gap", "audio_visual_gap",
               "synchronous_gap", "audio_only_with_gap")
LOCAL_POLICIES = {
    "missing-evidence/fusion-heads.json": "628afc297f1cf58a47a849e24726a8f69737a65e42e31f877b6ddc2d691fe89f",
    "teacher-timeline/supported-review.json": "a795d50f187c75978440a137f87840757bc7e2a3eb3244da94c2c401766c049c",
    "teacher-timeline/timeline-fusion.json": "4a48f6de62f605ff592dedf43358d9a10e72b966f4ef3fbeb439821e3c814cd2",
    "teacher-refinement/heads.json": "8ae3bfe3199bd2c25348ebd69a602324cd66d45162d0544581bdda2af0f6d4db",
    "teacher-timeline/acoustic-overlap-review.json": "2044dd4260d820f4ea3d5bd1c204976dd7dfc148930c3647ad1662fcb387c2d0",
}


def frozen_path(cache, relative):
    from scripts.chsims_teacher_data import sha_file

    path = cache / relative
    if sha_file(path) != LOCAL_POLICIES[relative]:
        raise ValueError(f"Runtime policy does not match GitHub teacher: {relative}")
    return path


def _records(info, speech, selected, views, embedding):
    from emotion_assistant.foundation_fusion import predict_foundation_clip

    spoken = info["text"] if "text" in selected else ""
    for view in ("text", "audio", "visual"):
        channels = selected.intersection(views[view])
        result = predict_foundation_clip(
            spoken if "text" in channels else "",
            audio=info["audio"] if "audio" in channels else None,
            visual=info["visual"] if "video" in channels else None,
            embedding=embedding if "text" in channels else None,
            audio_embedding=speech if "audio" in channels and speech.size else None,
        )
        if result["status"] not in ("ok", "insufficient_evidence"):
            raise RuntimeError(f"Invalid desktop evidence for {view}: {result['status']}")
        yield view, result


def _blocks(frozen, info, speech, native, face, baseline):
    import numpy as np
    from scripts.calibrate_chsims_teacher import log_ratios

    sizes = {}
    for mode in frozen["heads"].values():
        for head in mode["heads"].values():
            for field, (center, _) in head["scales"].items():
                sizes[field] = len(center)
    blocks = {field: np.full((1, size), np.nan, dtype=np.float32) for field, size in sizes.items()}

    def set_row(field, value):
        if value is not None:
            blocks[field][0] = value

    for view, result in baseline.items():
        set_row(f"{view}_desk", log_ratios(result))
    for view in ("audio", "visual"):
        observed = info[view]
        if observed is not None:
            set_row(f"{view}_expert_scores", log_ratios(observed))
            set_row(f"{view}_expert_quality", (observed["quality"], observed["coverage"], observed["scores"]["uncertain"]))
    if speech.size:
        set_row("audio_speech", speech)
    for field, value in native.items():
        set_row(field, value)
    for field, value in face.items():
        set_row(f"visual_face_{field}", value)
    return blocks


def _native(runtime, models, info, pcm, video, selected):
    import torch
    from emotion_assistant.models import ModelHub
    from scripts.chsims_face_teacher import face_crops
    from scripts.chsims_omni_teacher import OmniTeacher
    from scripts.chsims_teacher_data import VIEWS, evidence_for

    evidence = evidence_for("full", info["text"], pcm, video)
    evidence = {key: value for key, value in evidence.items() if key in selected}
    if not evidence:
        return {}, {}
    teacher = OmniTeacher(runtime / "omni-3b")
    features, face = {}, {}
    try:
        for view in ("text", "audio", "visual"):
            visible = {key: value for key, value in evidence.items() if key in VIEWS[view]}
            if visible:
                _, vectors = teacher.score(view, [visible], capture=True)
                features.update({f"{view}_{field}": value for field, value in vectors[0].items()})
        if "video" in evidence:
            hub = ModelHub(models, enable_asr=False)
            status = hub.load_visual()
            if not all(item["ready"] for item in status.values()):
                raise RuntimeError(f"Frozen face extraction unavailable: {status}")
            crops, _ = face_crops(video, hub.analyze_frame)
            if len(crops):
                _, vectors = teacher.score("visual", [{"video": crops}], capture=True)
                face = {key: vectors[0][key] for key in ("context", "frames")}
        return features, face
    finally:
        del teacher
        gc.collect()
        torch.cuda.empty_cache()


def _visual_windows(runtime, path, key, specialist):
    import torch
    from scripts import prepare_chsims_teacher_cmma_window_vision as extract
    from scripts.chsims_teacher_data import LABELS, sha_file

    row, windows = extract.load_frame_windows(path, key, sha_file(path))
    clips, destinations = [], []
    for window, output in zip(windows, row["windows"], strict=True):
        if window is not None:
            clips.append(window)
            destinations.append(output)
    if clips:
        encoder = extract.VisionTower(runtime / "omni-3b")
        try:
            head = extract.checked_head(specialist, encoder)
            scores = extract.predict(head, {"visual_frames": encoder.encode(clips)}, None)
            for target, values in zip(destinations, scores, strict=True):
                target["scores"] = dict(zip(LABELS, values.tolist(), strict=True))
        finally:
            del encoder
            gc.collect()
            torch.cuda.empty_cache()
    return row


def _acoustic_windows(models, path, key, specialist):
    from scripts import prepare_chsims_teacher_segment_acoustics as extract
    from scripts.chsims_teacher_data import sha_file

    audio, vad, head, _ = extract.initialize(models, specialist, "cuda")
    row, windows = extract.observations(path, key, sha_file(path), vad)
    selected = [(record, waveform) for record, waveform in zip(row["windows"], windows, strict=True)
                if waveform is not None]
    if selected:
        observations, waves = zip(*selected, strict=True)
        extract.score_windows(audio, head, observations, waves)
    return row


def _complete(runtime, models, scratch, media, blocks, base, raw_features, *, review_cues=None):
    import numpy as np
    from emotion_assistant.foundation_fusion import ASSET
    from scripts import chsims_teacher_cmma_window_vision as visual
    from scripts import chsims_teacher_source_signal as signal
    from scripts import chsims_teacher_supported_review as supported
    from scripts import predict_chsims_teacher as release
    from scripts import prepare_chsims_teacher_desktop_visual_development as prepare
    from scripts.prepare_chsims_teacher_dynamic_neutral_windows import scope
    from scripts.chsims_teacher_data import sha_file

    cached = runtime / "full"
    key = "clip"
    specialist = frozen_path(cached, "teacher-timeline/timeline-fusion.json")
    fusion_path = cached / "missing-evidence/fusion-heads.json"
    frozen = release.ASSETS
    model = visual.load_model(frozen / "cmma-window-vision/visual-confirmation.json",
                              frozen / "cmma-review-development-expanded/calibration/cmma-confirmation.json",
                              frozen / "complete-evidence-review/complete-evidence.npz", fusion_path)
    policy = release.source.read_json(frozen_path(cached, "teacher-timeline/supported-review.json"))["review"]
    previous = supported.infer(blocks, base, policy)
    view, present = visual.inspect(blocks, previous, model[1], policy["experts"])
    if not len(present):
        return previous
    targets_original = visual.needed(view, model[0]).any()
    originals, windows = {}, {}
    if targets_original:
        windows[key] = _visual_windows(runtime, media, key, specialist)
        originals[key] = windows[key]
    prior, _ = visual.infer_complete(blocks, previous, model, policy["experts"], [key], originals)
    if not targets_original and scope(prior[visual.ARM], [True]).any():
        windows[key] = _visual_windows(runtime, media, key, specialist)
    report = {"rows": [{"id": key}], "models": {"baseline": {"classifier_sha256": sha_file(ASSET)}}}
    stream = prepare.current_cohort(scratch, report, blocks, previous, model, policy["experts"], windows)
    if review_cues is not None:
        from emotion_assistant.teacher_model_review import signal as review_signal

        for name, scores in zip(prepare.MODALITIES, stream["modal"][0], strict=True):
            cue = review_signal(name, name, "冻结教师分路头", scores.tolist())
            if cue is not None:
                review_cues.append(cue)
    stream["acoustic_window_records"] = [_acoustic_windows(models, media, key, specialist)]
    return release.complete(stream, raw_features, release.bundled_policies())


def _score(media, runtime, scratch, models, transcript, condition, review_mode="baseline"):
    import numpy as np
    from emotion_assistant.chinese_affect import HAN
    from emotion_assistant.file_tracks import media_info
    from emotion_assistant.foundation_embeddings import embed_texts
    from scripts import chsims_teacher_robustness as robust
    from scripts import chsims_teacher_source_signal as signal
    from scripts import predict_chsims_teacher as release
    from scripts.benchmark_chsims_teacher import prepared
    from scripts.chsims_teacher_data import LABELS, VIEWS, make_preparer

    if condition in UNSUPPORTED:
        raise ValueError(f"Condition {condition} requires separately retained and re-encoded evidence")
    mask = robust.WHOLE[condition]
    if mask == 0:
        return {"condition": condition, "label": "abstain", "scores": None, "evidence": []}
    media_path = scratch / "media/clip.npz"
    # The video track still contributes the shared clock when its pixels are masked.
    media_tracks = media_info(media, want_video=True)
    include_visual = bool(mask & robust.CHANNEL["visual"]) and "video" in media_tracks[0]
    prepare = make_preparer(runtime, device="cuda", transcribe=bool(mask & robust.CHANNEL["text"]) and transcript is None,
                            include_visual=include_visual)
    prepare(media, media_path, media_tracks=media_tracks)
    del prepare
    gc.collect()
    info, pcm, video, speech = prepared(scratch, "clip")
    if transcript is not None:
        info["text"] = transcript
    selected = {name for name, bit in robust.CHANNEL.items() if bit & mask}
    if "visual" in selected:
        selected.remove("visual")
        selected.add("video")
    if "text" not in selected:
        info["text"] = ""
    if "audio" not in selected:
        info["audio"], speech = None, np.empty(0, np.float32)
    if "video" not in selected:
        info["visual"] = None
    # Use the same actual input fields for the source-signal and desktop paths.
    with np.load(media_path, allow_pickle=False) as stored:
        original_info = json.loads(stored["info"].item())
    if info != original_info:
        np.savez_compressed(media_path, info=json.dumps(info), pcm=pcm, video=video, speech=speech)
    features, face = _native(runtime, models, info, pcm, video, selected)
    embedding = embed_texts([info["text"]])[0] if HAN.search(info["text"]) else None
    baseline = dict(_records(info, speech, selected, VIEWS, embedding))
    fusion = release.source.read_json(frozen_path(runtime / "full", "missing-evidence/fusion-heads.json"))
    blocks = _blocks(fusion, info, speech, features, face, baseline)
    predictions, actual = robust.robust_predict(blocks, mask, fusion)
    result = predictions["teacher"]
    review_cues = [] if review_mode != "baseline" else None
    observed_condition = next(name for name, bits in robust.WHOLE.items() if bits == int(actual[0]))
    if observed_condition == "complete":
        vectors = scratch / "representations/clip.npz"
        vectors.parent.mkdir(parents=True)
        np.savez(vectors, **features)
        raw_features = signal.load_features(["clip"], scratch)
        options = {"review_cues": review_cues} if review_cues is not None else {}
        result = _complete(runtime, models, scratch, media_path, blocks, result, raw_features, **options)
    elif observed_condition == "no_visual":
        result = _no_visual(runtime, models, media, info, pcm, speech, blocks, baseline, embedding,
                             result, auto_transcript=transcript is None, review_cues=review_cues)
    else:
        result = _masked(runtime, blocks, int(actual[0]), actual, result, pcm)
    scores = result[0]
    release._validate_probabilities(result)
    evidence = [name for name, bit in robust.CHANNEL.items() if int(actual[0]) & bit]
    output = {"condition": observed_condition, "requested_condition": condition,
              "label": LABELS[int(scores.argmax())] if np.isfinite(scores).all() else "abstain",
              "scores": dict(zip(LABELS, scores.tolist(), strict=True)) if np.isfinite(scores).all() else None,
              "evidence": evidence}
    if review_cues is not None and output["scores"] is not None:
        _apply_review(output, runtime, models, info, pcm, video, blocks, embedding, baseline, review_cues, review_mode)
    return output


def _apply_review(output, runtime, models, info, pcm, video, blocks, embedding, baseline, cues, mode):
    from emotion_assistant.teacher_model_review import label_for, review, select
    from scripts.teacher_model_evidence import ReviewMedia, WindowScorer, packet_for, specialist_signals

    initial = output["label"]
    summary = {"mode": mode, "baseline_label": initial, "applied": False}
    try:
        specialist = frozen_path(runtime / "full", "teacher-timeline/timeline-fusion.json")
        modalities = output["evidence"]
        media = ReviewMedia(info, pcm, video, modalities)
        aligned = output["condition"] == "complete" and {cue["modality"] for cue in cues} == set(modalities)
        evidence = cues if aligned else specialist_signals(specialist, modalities, info, blocks, embedding, baseline, cues)
        packet = packet_for(output, media, evidence)
        scorer = WindowScorer(runtime, models, specialist)
        result = review(packet, mode, lambda window: scorer.observe(media, window))
        response = result["first"] if mode == "evidence" else result["final"]
        policy_file = runtime / "qwen-model-review" / "policy.json"
        if not policy_file.is_file():
            policy_file = BUNDLED_REVIEW_POLICY
        policy = json.loads(policy_file.read_text("utf-8")) if policy_file.is_file() else None
        if policy and policy.get("version") == 2 and not aligned:
            policy = None
        selected = select(packet, result, mode, policy)
        summary.update(status=result["status"], calls=result["calls"], seconds=result["seconds"],
                       candidate=response["proposal"] if response else None, window=result["window"],
                       recheck_model=(result["observation"] or {}).get("model"), aligned_review_evidence=aligned)
        if response:
            returned = [result["observation"]] if result["observation"] else []
            by_id = {cue["id"]: cue for cue in [*packet["signals"], *returned]}
            summary.update(support=[], counter=[], disagreement=[])
            reference = initial if response["proposal"] == "keep" else response["proposal"]
            for field in ("support", "counter"):
                for key in response[field]:
                    cue = by_id[key]
                    label = label_for(cue["score"])
                    display = "disagreement" if field == "support" and label != reference else field
                    summary[display].append({"modality": cue["modality"], "model": cue["model"],
                                             "label": label, "span": cue.get("span")})
        if selected is not None:
            output["label"], output["scores"] = selected
            summary["applied"] = True
    except Exception as exc:
        # This optional reviewer must preserve the already computed teacher result.
        summary.update(status="unavailable", error_type=type(exc).__name__)
    output["model_review"] = summary


def _mini_blocks(blocks, runtime, pcm):
    import numpy as np
    from scripts.chsims_minicpmo_audio import MiniCPMAudio

    mini = {key: value for key, value in blocks.items() if key not in ("audio_context", "audio_acoustic")}
    features = (MiniCPMAudio(runtime / "minicpm-o-4_5").encode([pcm])[0] if len(pcm) >= 400 else
                dict.fromkeys(("mini_middle", "mini_native"), np.full(2048, np.nan, dtype=np.float32)))
    mini["audio_context"] = np.asarray([features["mini_middle"]])
    mini.update({f"audio_{key}": np.asarray([value]) for key, value in features.items()})
    return mini


def _masked(runtime, blocks, requested, actual, base, pcm):
    """Apply the same pre-timeline masked refinement used by the released teacher."""
    from scripts import chsims_teacher_refinement as refine
    from scripts.evaluate_chsims_teacher_timeline import guarded_reference
    from scripts.predict_chsims_teacher import source

    cache = runtime / "full"
    old = source.read_json(frozen_path(cache, "teacher-refinement/heads.json"))
    code = str(actual[0])
    if code not in old["corrections"] or old["corrections"][code]["proposal"] == "previous":
        return base
    mini = _mini_blocks(blocks, runtime, pcm if int(actual[0]) & 2 else pcm[:0])
    heads = {method: {mask: entry[method] for mask, entry in old["heads"].items()}
             for method in ("qwen", "mini_hybrid")}
    qwen = refine.new_predict(cache, blocks, requested, heads["qwen"], base)
    native = refine.new_predict(cache, mini, requested, heads["mini_hybrid"], None)
    return guarded_reference(qwen, native, base, actual, old)


def _retained_audio(media, models, info, pcm, specialist, vad, *, auto_transcript):
    import numpy as np
    from emotion_assistant.chinese_affect import HAN
    from emotion_assistant.foundation_embeddings import TEXT_DIM, embed_texts
    from emotion_assistant.models import ModelHub
    from scripts.chsims_teacher_data import sha_file
    from scripts.chsims_teacher_neutral_consensus_review import retained_text_audio
    from scripts.chsims_teacher_timeline import predict, text_quality
    from scripts.prepare_chsims_teacher_gaps import random_position, timed_gap
    from scripts.prepare_chsims_teacher_timeline import evidence_window, remaining_spans

    class TimelineHub(ModelHub):
        def _load_funasr(self, folder, required):
            model = super()._load_funasr(folder, required)
            model.model.to("cuda")
            model.kwargs["device"] = "cuda"
            return model

    class MutedTranscription:
        def __init__(self, hub):
            self.audio_representation = hub.audio_representation

        def transcribe_audio(self, *_args, **_kwargs):
            return {"reason": "manual_transcript_has_no_window_timestamps", "valid": False}

    hub = TimelineHub(models, enable_asr=auto_transcript)
    ready = hub.load_audio_emotion()
    if auto_transcript:
        ready.update(hub.load_asr())
    if not all(item["ready"] for item in ready.values()):
        raise RuntimeError(f"Retained audio resources unavailable: {ready}")
    observer = hub if auto_transcript else MutedTranscription(hub)
    # Public raw archives encode the clip identifier in the last two path components.
    # Other uploads use their content digest, which remains stable across copies.
    key = (f"{media.parent.name}/{media.stem}" if media.parent.parent.name.lower() == "raw"
           else sha_file(media))
    duration = info["duration_s"]
    gap = timed_gap(duration, random_position(key, "timed"))
    windows = [evidence_window(pcm, (), (), span, observer, vad, 0.)
               for span in remaining_spans(duration, gap)]
    texts = [record["text"] for record, _ in windows if HAN.search(record["text"])]
    vectors = iter(embed_texts(texts)) if texts else iter(())
    time, lengths = [], []
    scores = {"window_text": [], "window_audio": []}
    for record, speech in windows:
        voiced = record["voiced"]
        coverage = min(1., record["asr_seconds"] / max(.05, voiced))
        time.append([text_quality(record["text"], voiced, coverage), voiced, record["snr"]])
        lengths.append([record["end"] - record["start"], 0.])
        text = next(vectors)[None] if HAN.search(record["text"]) else np.full((1, TEXT_DIM), np.nan)
        scores["window_text"].append(predict(specialist["window_text"], {"text_embedding": text}, None)[0])
        scores["window_audio"].append(predict(specialist["window_audio"], {"audio_speech": speech[None]}, None)[0])
    return retained_text_audio({name: np.asarray([value]) for name, value in scores.items()},
                               {"quality": np.asarray([time]), "duration": np.asarray([lengths])})


def _no_visual(runtime, models, media, info, pcm, speech, blocks, baseline, embedding, base, *,
               auto_transcript, review_cues=None):
    import numpy as np
    from emotion_assistant.capture import SileroVAD
    from emotion_assistant.foundation_fusion import predict_foundation_clip
    from scripts import chsims_teacher_acoustic_overlap_review as overlap
    from scripts import chsims_teacher_context_evidence as context
    from scripts import chsims_teacher_directional as directional
    from scripts import chsims_teacher_directional_pair as pair
    from scripts import chsims_teacher_dynamic_conflict as dynamic
    from scripts import chsims_teacher_minicpm_review as mini_review
    from scripts import chsims_teacher_neutral_guard as guard
    from scripts import chsims_teacher_refinement as refine
    from scripts import chsims_teacher_source_calibration as calibration
    from scripts import chsims_teacher_timeline as timeline
    from scripts.chsims_omni_model_comparison import AUDIO_MINI, predict
    from scripts.chsims_teacher_data import LABELS
    from scripts.prepare_chsims_teacher_timeline import speech_quality, speech_rows

    cache, condition, mask = runtime / "full", "no_visual", 3
    path = frozen_path(cache, "teacher-timeline/timeline-fusion.json")
    checkpoint, old = json.loads(path.read_text("utf-8")), json.loads(
        frozen_path(cache, "teacher-refinement/heads.json").read_text("utf-8"))
    correction = guard.load(cache, path)
    frozen_path(cache, "teacher-timeline/acoustic-overlap-review.json")
    approved = overlap.load(cache, correction["splits"])
    observed = blocks if embedding is None else {**blocks, "text_embedding": embedding[None]}
    if embedding is None:
        from emotion_assistant.foundation_embeddings import TEXT_DIM
        observed = {**blocks, "text_embedding": np.full((1, TEXT_DIM), np.nan)}
    specialist = checkpoint["specialists"]
    provenance = {"reference": base, **{key: predict(specialist[key], observed, None) for key in ("text", "audio")}}
    vad = SileroVAD(models / "vad/silero_vad.onnx")
    voiced, snr = speech_quality(speech_rows(pcm, (0., info["duration_s"]), vad))
    desktop = predict_foundation_clip(info["text"], audio=info["audio"], embedding=embedding,
                                      audio_embedding=speech if speech.size else None)
    time = {"clean": np.asarray([[timeline.text_quality(info["text"], voiced), voiced, snr]]),
            "desktop": np.asarray([[desktop["scores"].get(label, np.nan) for label in LABELS]])}
    batch = directional.describe_evidence(provenance, time, condition, checkpoint["protected"][condition], time["desktop"])
    if not batch["active"][0]:
        return base
    previous = pair.predict(batch, correction["preceding"]["policies"][condition])
    mini = _mini_blocks(blocks, runtime, pcm)
    heads = {number: item["mini_hybrid"] for number, item in old["heads"].items()}
    hybrid = refine.new_predict(cache, mini, mask, heads, None)
    audio = correction["audio_review"]
    voice = predict(audio["voice"], {name: mini[name] for name in AUDIO_MINI}, None)
    if review_cues is not None:
        from emotion_assistant.teacher_model_review import signal

        review_cues.append(signal("mini", "audio", "MiniCPM-o 4.5", voice[0].tolist(),
                                  quality=(info.get("audio") or {}).get("quality", 1.)))
    checked = mini_review.design(batch, voice, hybrid, previous, mini_review.voice_quality(time, condition))
    checked.update(context.cues(provenance, time, condition))
    checked.update(calibration.acoustic_inputs([{"baseline": baseline}], provenance["audio"]))
    checked["quality"] = dynamic.quality_input(checked)
    result = guard.infer(checked, audio["policies"][condition])
    checked["retained"] = _retained_audio(media, models, info, pcm, specialist, vad, auto_transcript=auto_transcript)
    return overlap.infer(checked, result, approved)


def infer_media(media, runtime, output, *, transcript=None, condition="complete", review_mode="baseline"):
    model_dir = configure(runtime)
    from scripts.chsims_teacher_segment_supervision import ARM
    from scripts.benchmark_chsims_teacher import save_json
    from threadpoolctl import threadpool_limits

    started = perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ordered-teacher-", dir=output.parent) as tmp:
        with threadpool_limits(limits=4, user_api="blas"):
            result = _score(media, runtime, Path(tmp), model_dir, transcript, condition, review_mode)
    result.update(model=ARM, used_modalities=result["evidence"],
                  timing={"total_s": round(perf_counter() - started, 3)})
    save_json(output, result)
    return result


def main():
    from emotion_assistant.teacher_model_review import MODES

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("media", "runtime", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--condition", default="complete")
    parser.add_argument("--review-mode", choices=MODES, default="baseline")
    options = parser.parse_args()
    transcript = options.transcript.read_text("utf-8-sig").strip() if options.transcript else None
    infer_media(options.media, options.runtime.resolve(), options.output, transcript=transcript,
                condition=options.condition, review_mode=options.review_mode)


if __name__ == "__main__":
    main()
