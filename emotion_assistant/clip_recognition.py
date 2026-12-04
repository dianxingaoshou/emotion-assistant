"""Chinese short-clip polarity, used as a prediction rather than a generated review."""

from .chinese_affect import HAN
from .clip_inputs import clip_inputs
from .desktop_teacher import MODEL as TEACHER_POLICY
from .local_media import MediaCancelled, analyze_media
from .models import ModelHub
from .semantic_review import POLARITY


def analyze_foundation_media(path, *, model_dir, on_sample, cancelled, transcribe=False,
                             strategy=None, on_status=None, model_hub=None, adaptive=False, teacher=False,
                             review_mode="baseline"):
    hub = model_hub or ModelHub(model_dir, enable_asr=transcribe)
    result = analyze_media(path, model_dir=model_dir, on_sample=on_sample, cancelled=cancelled,
                           transcribe=transcribe, strategy=strategy, on_status=on_status, model_hub=hub)
    if result["kind"] in ("video", "audio"):
        if teacher:
            options = {"review_mode": review_mode} if review_mode != "baseline" else {}
            result["foundation_clip"] = recognize_teacher_clip(
                path, result, cancelled=cancelled, transcribe=transcribe, on_status=on_status, **options)
        else:
            if on_status:
                on_status("正在用本地融合模型识别中文片段表达…")
            result["foundation_clip"] = recognize_file_clip(
                path, result, model_hub=hub, cancelled=cancelled, transcribe=transcribe, adaptive=adaptive)
    return result


def recognize_teacher_clip(path, result, *, cancelled, transcribe, on_status, review_mode="baseline"):
    from .desktop_teacher import analyze_teacher_media

    duration = (result.get("timeline_coverage") or {}).get("duration_s")
    if duration is None or not 0 < duration <= 30:
        return {"status": "unsupported_duration", "model": TEACHER_POLICY, "label": None, "used_modalities": []}
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    if on_status:
        on_status("正在运行有序片段教师，提取本段原始媒体证据…")
    options = {"review_mode": review_mode} if review_mode != "baseline" else {}
    prediction = analyze_teacher_media(
        path, transcribe=transcribe, cancelled=cancelled, on_status=on_status, **options)
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    return prediction


def recognize_file_clip(path, result, *, model_hub, cancelled, transcribe, adaptive=False):
    from .foundation_embeddings import clip_audio_embedding

    duration = (result.get("timeline_coverage") or {}).get("duration_s")
    if duration is None or not 0 < duration <= 30:
        return {"status": "unsupported_duration", "label": None, "used_modalities": []}
    inputs = clip_inputs(result)
    text = inputs["text"] if transcribe else ""
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    try:
        speech_vector = clip_audio_embedding(path, model_hub=model_hub, cancelled=cancelled)
    except InterruptedError as exc:
        raise MediaCancelled("已取消文件检测。") from exc
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    prediction = recognize_cues(text, audio=inputs["audio"], visual=inputs["visual"],
                                speech_vector=speech_vector, adaptive=adaptive)
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    return prediction


def recognize_cues(text, *, audio=None, visual=None, speech_vector=None, adaptive=False):
    from .foundation_embeddings import embed_text
    from .foundation_fusion import predict_foundation_clip

    text_vector = embed_text(text) if text and HAN.search(text) else None
    return predict_foundation_clip(text, audio=audio, visual=visual,
                                   embedding=text_vector, audio_embedding=speech_vector, adaptive=adaptive)


def format_clip_result(result):
    if not result:
        return ""
    if result.get("model") == TEACHER_POLICY:
        return _format_teacher_result(result)
    if result["status"] == "unsupported_duration":
        return "中文短片融合适用于时长明确的 30 秒以内片段。"
    if result["status"] == "head_unavailable":
        return "中文短片融合分类器未能加载，请检查项目自带的模型文件。"
    if result["status"] == "service_error":
        return "本次中文融合识别未能完成。"
    label = POLARITY.get(result.get("label"))
    if not label or result.get("label") == "unknown":
        return "中文短片表达倾向　暂缓判断：缺少可用的输入线索。"
    names = {"text": "文字", "audio": "声音", "visual": "表情"}
    sources = "、".join(names.get(key, key) for key in result["used_modalities"])
    details = []
    if "text" in result["used_modalities"]:
        details.append("千问语义向量" if result["foundation_used"] else "本地字符特征")
    if result["audio_embedding_used"]:
        details.append("预训练语音向量")
    method = " · ".join(details) or "可用声画分数"
    scores = result["scores"]
    distribution = "　".join(f"{POLARITY[k]} {scores[k]:.1%}" for k in ("negative", "neutral", "positive"))
    lines = [f"中文短片表达倾向　{label}", f"模型分数　{distribution}", f"参与识别：{sources}　|　{method}"]
    experts = result.get("experts", {})
    titles = {"text": "文字", "audio_embedding": "语音向量", "audio_scores": "声学分数", "visual_scores": "表情"}
    if experts and result.get("version") == "chsims-adaptive-v2":
        lines.append("本段融合权重　" + "　".join(f"{titles[k]} {e['weight']:.1%}" for k, e in experts.items()))
        changes = [f"{titles[k]} {POLARITY[e['raw_label']]}→{POLARITY[e['label']]}"
                   for k, e in experts.items() if e.get("raw_label") in POLARITY and e["raw_label"] != e["label"]]
        if changes:
            lines.append("类别校准　" + "　".join(changes))
    if len({e["label"] for e in experts.values()}) > 1:
        votes = "、".join(f"{titles[k]}偏{POLARITY[e['label']]}" for k, e in experts.items())
        first, second, _ = sorted(scores.values(), reverse=True)
        lines.append(f"线索有分歧：{votes}。前两类相差 {(first - second) * 100:.2f} 个百分点。")
    return "\n".join(lines)


def _format_teacher_result(result):
    heading = "有序片段教师 · cmma_segment_supervised"
    status = result["status"]
    messages = {
        "unsupported_duration": "请选择时长明确且不超过 30 秒的片段。",
        "unavailable": "教师运行环境或所需模型未准备好。请查看项目说明中的研究教师准备步骤。",
        "error": "教师识别未完成，请查看运行环境和文件格式。",
        "insufficient_evidence": "暂缓判断 · 没有足够可用的线索。",
    }
    if status in messages:
        reasons = [reason for reason in result.get("reasons", ()) if isinstance(reason, str) and reason]
        return "\n".join((heading, messages[status], *reasons))
    label, scores = result.get("label"), result.get("scores")
    if label not in ("negative", "neutral", "positive") or not scores:
        return f"{heading}\n暂缓判断 · 没有足够可用的线索。"
    names = {"text": "文字", "audio": "声音", "visual": "画面"}
    used = "、".join(names[key] for key in result.get("used_modalities", ()) if key in names)
    distribution = "　".join(f"{POLARITY[key]} {scores[key]:.1%}" for key in ("negative", "neutral", "positive"))
    lines = [f"{heading}　{POLARITY[label]}", f"模型分数　{distribution}"]
    if used:
        lines.append(f"参与识别：{used}")
    review = result.get("model_review")
    if review:
        candidate = POLARITY.get(review.get("candidate"))
        if candidate:
            action = "已采纳" if review["applied"] else "供核对"
            original = POLARITY.get(review.get("baseline_label"))
            decision = f"{original} → {candidate}" if review["applied"] and original else candidate
            lines.append(f"千问协同复核　{decision} · {action}")
        else:
            state = {"not_triggered": "线索未触发复核", "ok": "沿用教师判断"}.get(
                review["status"], "本次复核未完成")
            lines.append(f"千问协同复核　{state}")
        window = review.get("window")
        if window and review.get("recheck_model"):
            lines.append(f"回看时段　{window['start']:.2f}–{window['end']:.2f} 秒 · {review['recheck_model']}")
        for field, title in (("support", "支持线索"), ("counter", "相反线索"), ("disagreement", "分歧线索")):
            hints = [f"{names[cue['modality']]} · {cue['model']} · {POLARITY[cue['label']]}"
                     for cue in review.get(field, ())]
            if hints:
                lines.append(f"{title}　" + "、".join(hints))
    return "\n".join(lines)
