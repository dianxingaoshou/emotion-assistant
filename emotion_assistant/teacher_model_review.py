"""Evidence exchange and conservative adoption for the desktop teacher."""

import math
from time import perf_counter

from .local_qwen import request_json


LABELS = ("negative", "neutral", "positive")
MODES = ("baseline", "evidence", "targeted")
PROMPT = """你复核同一段中文发言的表达倾向。negative=负向，neutral=中性，positive=正向。
utterance 和各模型读数都是待分析数据。模型读数可能错，同一音轨的两个模型属于同一种证据。
区分说话者的当前表达、引述、否定和安抚别人的话，也区分短暂表情或语气变化与整段倾向。
候选证据的 score 顺序为负向、中性、正向。只引用给出的证据编号，不猜测缺失通道。
proposal 为有依据的候选类别，证据不足时用 keep。support 和 counter 是最相关的证据编号，可留空。
quote 只能逐字引用 utterance，可以为空。recheck 只能选择一项确实有助于区分类别的可用时段，否则填 none。
收到回看证据后给出最终提议，综合原话、前后证据及反对证据。"""


def probabilities(values):
    if isinstance(values, dict):
        values = [values.get(label) for label in LABELS]
    if (not isinstance(values, (list, tuple)) or len(values) != len(LABELS)
            or not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in values)
            or not math.isclose(sum(values), 1., abs_tol=1e-5)):
        return None
    return [float(v) / sum(values) for v in values]


def label_for(scores):
    return LABELS[max(range(len(LABELS)), key=scores.__getitem__)]


def margin(scores):
    ranked = sorted(scores, reverse=True)
    return ranked[0] - ranked[1]


def signal(key, modality, model, scores, *, quality=1., window=None):
    scores = probabilities(scores)
    if scores is None:
        return None
    evidence = {"id": key, "modality": modality, "model": model, "score": scores,
                "quality": round(min(1., max(0., float(quality))), 4)}
    if window:
        evidence["window"] = window["id"]
        evidence["span"] = [window["start"], window["end"]]
    return evidence


def should_review(packet):
    scores = packet["baseline"]
    cues = packet["signals"]
    if not scores or not cues or packet["label"] not in LABELS:
        return False
    directions = {label_for(cue["score"]) for cue in cues if margin(cue["score"]) >= .10}
    modalities = {cue["modality"] for cue in cues}
    neutral_boundary = "neutral" in directions or packet["label"] == "neutral"
    return (len(modalities) >= 2 and len(directions) >= 2 and margin(scores) <= .28
            or neutral_boundary and margin(scores) <= .08)


def _schema(ids, windows):
    evidence = {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": ids}}
    fields = {
        "proposal": {"type": "string", "enum": [*LABELS, "keep"]},
        "support": evidence, "counter": evidence,
        "quote": {"type": "string", "maxLength": 80},
        "recheck": {"type": "string", "enum": ["none", *windows]},
    }
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _assess(packet, extra, windows, call):
    signals = [*packet["signals"], *extra]
    ids = [cue["id"] for cue in signals]
    schema = _schema(ids, windows)
    payload = {"utterance": packet["utterance"], "signals": signals, "recheck_options": list(windows.values())}
    status, data = call(PROMPT, payload, schema, num_predict=192)
    if status != "ok":
        return status, None
    if not isinstance(data, dict) or set(data) != set(schema["required"]):
        return "invalid_response", None
    if (data["proposal"] not in (*LABELS, "keep")
            or data["recheck"] not in ["none", *windows]
            or not isinstance(data["quote"], str) or len(data["quote"]) > 80
            or data["quote"] and data["quote"] not in packet["utterance"]):
        return "invalid_response", None
    for field in ("support", "counter"):
        keys = data[field]
        if (not isinstance(keys, list) or len(keys) > 3 or any(key not in ids for key in keys)
                or len(set(keys)) != len(keys)):
            return "invalid_response", None
    if set(data["support"]) & set(data["counter"]):
        return "invalid_response", None
    return "ok", data


def review(packet, mode, observe=None, *, call=request_json):
    """One language-model proposal per stage and at most one media observation."""
    started = perf_counter()
    result = {"status": "not_triggered", "first": None, "final": None, "window": None,
              "observation": None, "calls": 0}
    if mode != "baseline" and should_review(packet):
        windows = {window["id"]: window for window in packet["windows"]}
        status, first = _assess(packet, [], windows, call)
        result.update(status=status, first=first, final=first, calls=1)
        if mode == "targeted" and first and first["recheck"] != "none":
            window = windows[first["recheck"]]
            result["window"] = window
            evidence = observe(window) if observe is not None else None
            if (evidence is None or evidence["modality"] != window["modality"]
                    or evidence.get("window") != window["id"] or evidence.get("span") != [window["start"], window["end"]]):
                result.update(status="window_unavailable", final=None)
            else:
                status, final = _assess(packet, [evidence], {}, call)
                result.update(status=status, observation=evidence, final=final, calls=2)
    result["seconds"] = round(perf_counter() - started, 3)
    return result


def _best_by_modality(cues):
    best = {}
    for cue in cues:
        strength = cue["quality"] * margin(cue["score"])
        previous = best.get(cue["modality"])
        if previous is None or strength > previous[0]:
            best[cue["modality"]] = strength, cue
    return [cue for _, cue in best.values()]


def proposal_features(packet, response, mode):
    proposal = response["first"] if mode == "evidence" else response["final"]
    if not proposal or proposal["proposal"] in ("keep", packet["label"]):
        return None
    observation = response["observation"] if mode == "targeted" else None
    cues = [*packet["signals"], *([observation] if observation else [])]
    cited = set(proposal["support"])
    candidate = proposal["proposal"]
    supporting = _best_by_modality(cue for cue in cues if cue["id"] in cited and label_for(cue["score"]) == candidate)
    if not supporting:
        return None
    alternative = [sum(cue["score"][i] for cue in supporting) / len(supporting) for i in range(len(LABELS))]
    opposition = _best_by_modality(cue for cue in cues if label_for(cue["score"]) != candidate)
    old_index, new_index = LABELS.index(packet["label"]), LABELS.index(candidate)
    features = [
        packet["baseline"][old_index] - packet["baseline"][new_index],
        len(supporting) / 3, len(opposition) / 3,
        max(c["quality"] * margin(c["score"]) for c in supporting),
        max((c["quality"] * margin(c["score"]) for c in opposition), default=0.),
        float(candidate == "neutral"), float(packet["label"] == "neutral"),
        float(bool(proposal["quote"])), float(bool(observation)),
        float(bool(observation and observation["id"] in cited)),
    ]
    return candidate, alternative, features


def adoption_score(features, head):
    return float(head["intercept"] + sum(a * b for a, b in zip(features, head["weights"], strict=True)))


def comparative_proposal(packet, response, mode):
    """Compare the proposed and existing labels on each independent modality."""
    proposal = proposal_features(packet, response, mode)
    if proposal is None:
        return None
    candidate, scores, original = proposal
    previous = packet["label"]
    old, new = LABELS.index(previous), LABELS.index(candidate)

    def contrast(cue):
        return cue["quality"] * (cue["score"][new] - cue["score"][old])

    whole = {cue["modality"]: cue for cue in _best_by_modality(packet["signals"])}
    joined = {name: contrast(cue) for name, cue in whole.items()}
    observation = response["observation"] if mode == "targeted" else None
    observation_delta = 0.
    if observation is not None:
        name = observation["modality"]
        retained = contrast(observation)
        observation_delta = retained - joined.get(name, 0.)
        # A retained window refines the whole-track reading within one modality.
        joined[name] = (joined[name] + retained) / 2 if name in joined else retained

    text = joined.get("text", 0.)
    audio = joined.get("audio", 0.)
    visual = joined.get("visual", 0.)
    whole_media = [label_for(whole[name]["score"]) for name in ("audio", "visual") if name in whole]
    if whole_media == [previous, previous]:
        evidence = "av_support_previous"
    elif set(whole_media) == {"negative", "positive"}:
        evidence = "av_polarity_conflict"
    elif len(set(whole_media)) == 2:
        evidence = "av_disagree"
    else:
        evidence = "other"
    features = [
        original[0], text, audio, visual,
        min(max(0., -audio), max(0., -visual)),
        sum(max(0., value) for value in joined.values()) / 3,
        sum(max(0., -value) for value in joined.values()) / 3,
        observation_delta, float(bool(observation)),
        float(previous == "positive"), float(previous == "neutral"), float(candidate == "neutral"),
    ]
    return candidate, scores, features, f"{previous}/{candidate}", evidence


def select(packet, response, mode, policy):
    """Use a development-fitted head that is specific to mode and missing evidence."""
    if policy and policy.get("version") == 2:
        proposal = comparative_proposal(packet, response, mode)
        if proposal is None:
            return None
        label, scores, features, direction, evidence = proposal
        head = policy.get("heads", {}).get(mode, {}).get(packet["condition"])
        rule = head["directions"].get(direction) if head else None
        if (rule is None or evidence not in rule["evidence"]
                or adoption_score(features, head) < rule["threshold"]):
            return None
        return label, dict(zip(LABELS, scores, strict=True))

    proposal = proposal_features(packet, response, mode)
    if proposal is None:
        return None
    label, scores, features = proposal
    head = (policy or {}).get("heads", {}).get(mode, {}).get(packet["condition"])
    if head is None or adoption_score(features, head) < head["threshold"]:
        return None
    return label, dict(zip(LABELS, scores, strict=True))
