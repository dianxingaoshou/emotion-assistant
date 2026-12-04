"""Construct review evidence from the same masked media used by the teacher."""

from functools import cached_property
import json

import numpy as np

from emotion_assistant.teacher_model_review import probabilities, signal


RATE = 16_000


class ReviewMedia:
    def __init__(self, info, pcm, frames, modalities, gaps=None):
        self.duration = float(info["duration_s"])
        self.text = info["text"].strip()[:1800] if "text" in modalities else ""
        self.audio = pcm if "audio" in modalities else pcm[:0]
        self.frames = frames if "visual" in modalities else frames[:0]
        self.times = np.asarray(info["frame_times"] if "visual" in modalities else ())
        self.gaps = gaps or {}
        if (not np.isfinite(self.duration) or self.duration < 0 or len(self.times) != len(self.frames)
                or not np.isfinite(self.times).all()):
            raise ValueError("Invalid review media clock")

    def slice(self, modality, start, end):
        if modality == "audio":
            return self.audio[round(start * RATE):round(end * RATE)]
        return self.frames[(self.times >= start) & (self.times < end)]

    def windows(self):
        windows = []
        for modality, data in (("audio", self.audio), ("visual", self.frames)):
            if not len(data):
                continue
            end = min(self.duration, len(data) / RATE) if modality == "audio" else self.duration
            gap = self.gaps.get(modality)
            edges = sorted({0., end / 2, end, *(min(end, max(0., edge)) for edge in gap or ())})
            for index, (left, right) in enumerate(zip(edges, edges[1:])):
                if gap and left < gap[1] and right > gap[0]:
                    continue
                chunk = self.slice(modality, left, right)
                usable = (len(chunk) >= RATE * .35 and np.max(np.abs(chunk)) >= .002
                          if modality == "audio" else len(chunk) >= 2)
                if usable:
                    windows.append({"id": f"{modality}-{index}", "modality": modality,
                                    "start": left, "end": right})
        return windows


def packet_for(result, media, signals):
    return {"condition": result["condition"], "label": result["label"],
            "baseline": probabilities(result["scores"]), "utterance": media.text,
            "signals": [cue for cue in signals if cue is not None], "windows": media.windows()}


class WindowScorer:
    """Use already trained heads on a single authorized segment per request."""

    def __init__(self, runtime, models, specialist_path):
        self.runtime = runtime
        self.models = models
        self.specialist_path = specialist_path

    @cached_property
    def audio(self):
        from emotion_assistant.capture import SileroVAD
        from scripts.chsims_minicpmo_audio import MiniCPMAudio
        from scripts.chsims_teacher_neutral_guard import load

        policy = load(self.runtime / "full", self.specialist_path)
        return (MiniCPMAudio(self.runtime / "minicpm-o-4_5"),
                policy["audio_review"]["voice"], SileroVAD(self.models / "vad/silero_vad.onnx"))

    @cached_property
    def visual(self):
        from scripts.prepare_chsims_teacher_cmma_window_vision import VisionTower, checked_head

        model = VisionTower(self.runtime / "omni-3b")
        return model, checked_head(self.specialist_path, model)

    def observe(self, media, window):
        from scripts.chsims_omni_model_comparison import AUDIO_MINI, predict

        modality = window["modality"]
        part = media.slice(modality, window["start"], window["end"])
        if modality == "audio":
            from scripts.prepare_chsims_teacher_timeline import speech_quality, speech_rows

            model, head, vad = self.audio
            voiced, _ = speech_quality(speech_rows(part, (0., len(part) / RATE), vad))
            if voiced < .18:
                return None
            features = model.encode([part])[0]
            blocks = {name: features[name.removeprefix("audio_")][None] for name in AUDIO_MINI}
            quality = voiced / (len(part) / RATE)
            source = "MiniCPM-o 4.5"
        else:
            from scripts.prepare_chsims_teacher_cmma_window_vision import visual_quality

            evaluated = [(frame, visual_quality(frame)) for frame in part]
            usable = [(frame, score) for frame, score in evaluated if score is not None and score > 0.]
            frames = [frame for frame, _ in usable]
            if len(frames) < 2:
                return None
            model, head = self.visual
            blocks = {"visual_frames": model.encode([np.stack(frames)])}
            quality = sum(score for _, score in usable) / len(part)
            source = "Qwen2.5-Omni-3B"
        scores = predict(head, blocks, None)[0].tolist()
        return signal("window-" + window["id"], modality, source, scores, quality=quality, window=window)


def specialist_signals(specialist_path, modalities, info, blocks, embedding, baseline, extra):
    from emotion_assistant.foundation_embeddings import TEXT_DIM
    from scripts.chsims_omni_model_comparison import predict

    specialists = json.loads(specialist_path.read_text("utf-8"))["specialists"]
    text_vector = embedding[None] if embedding is not None else np.full((1, TEXT_DIM), np.nan)
    observed = {**blocks, "text_embedding": text_vector}
    cues = []
    for modality, key, model in (
        ("text", "text", "Omni 与语义向量文字头"),
        ("audio", "audio", "Omni 与桌面声学头"),
        ("visual", "window_visual", "Qwen2.5-Omni-3B"),
    ):
        if modality in modalities:
            quality = (info.get(modality) or {}).get("quality", 1.) if modality != "text" else 1.
            scores = predict(specialists[key], observed, None)[0].tolist()
            cues.append(signal(modality, modality, model, scores, quality=quality))
    if "text" in modalities and baseline["text"].get("foundation_used"):
        cues.append(signal("embedding", "text", "Qwen3-Embedding-0.6B", baseline["text"]["scores"]))
    return [*cues, *extra]
