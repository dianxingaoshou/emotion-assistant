import numpy as np

from emotion_assistant.teacher_model_review import comparative_proposal, proposal_features, review, select, signal
from scripts.teacher_model_evidence import ReviewMedia, packet_for


def example():
    audio = np.full(64000, .05, np.float32)
    frames = np.zeros((8, 2, 2, 3), np.uint8)
    info = {"duration_s": 4., "text": "我没有生气。", "frame_times": np.arange(8) / 2}
    media = ReviewMedia(info, audio, frames, ("text", "audio"), {"audio": (1.5, 2.5)})
    cues = [
        signal("text", "text", "Embedding", [.15, .70, .15]),
        signal("voice", "audio", "Omni", [.60, .30, .10]),
    ]
    result = {"condition": "no_visual", "label": "negative", "scores": [.48, .43, .09]}
    return media, packet_for(result, media, cues)


def answer(*, label="neutral", recheck="none", evidence="text", quote="我没有生气"):
    return "ok", {"proposal": label, "support": [evidence], "counter": [],
                  "quote": quote, "recheck": recheck}


def test_only_available_subwindows_can_be_requested():
    _, packet = example()
    windows = packet["windows"]
    assert {window["modality"] for window in windows} == {"audio"}
    assert all(window["end"] <= 1.5 or window["start"] >= 2.5 for window in windows)
    response = review(packet, "targeted", lambda window: None,
                      call=lambda *a, **k: answer(recheck="visual-0"))
    assert response["status"] == "invalid_response" and response["window"] is None


def test_only_one_window_is_scored_then_returned_to_qwen():
    _, packet = example()
    called, observed = [], []
    target = packet["windows"][0]

    def call(_prompt, payload, _schema, **kwargs):
        called.append(payload)
        if len(called) == 1:
            return answer(recheck=target["id"])
        assert payload["signals"][-1]["id"] == "second_voice"
        assert payload["recheck_options"] == []
        return answer(evidence="second_voice")

    def observe(window):
        observed.append(window)
        return signal("second_voice", "audio", "MiniCPM-o", [.25, .66, .09], window=window)

    result = review(packet, "targeted", observe, call=call)
    assert observed == [target] and result["calls"] == 2
    assert result["first"]["support"] == ["text"]
    assert result["final"]["support"] == ["second_voice"]
    assert select(packet, result, "targeted", None) is None
    head = {"weights": [0.] * 10, "intercept": 1., "threshold": .5}
    assert select(packet, result, "targeted", {"heads": {"targeted": {"no_visual": head}}})[0] == "neutral"


def test_failed_review_yields_no_targeted_proposal():
    _, packet = example()
    result = review(packet, "targeted", lambda window: None,
                    call=lambda *a, **k: answer(recheck=packet["windows"][0]["id"]))
    assert result["status"] == "window_unavailable"
    assert proposal_features(packet, result, "targeted") is None
    assert proposal_features(packet, result, "evidence")[0] == "neutral"


def test_unknown_quote_and_no_evidence_do_not_produce_proposals():
    _, packet = example()
    result = review(packet, "evidence", call=lambda *a, **k: answer(quote="非常愤怒"))
    assert result["status"] == "invalid_response"
    packet["baseline"] = None
    result = review(packet, "targeted", call=lambda *a, **k: answer())
    assert result["calls"] == 0 and result["status"] == "not_triggered"


def test_same_audio_track_counts_as_single_support():
    _, packet = example()
    packet["signals"].extend(
        signal(key, "audio", key, [.18, .78, .04]) for key in ("mini_first", "mini_second")
    )
    _, final = answer()
    final["support"] = ["mini_first", "mini_second"]
    label, _, values = proposal_features(packet, {"first": final}, "evidence")
    assert label == "neutral" and values[1] == 1 / 3


def test_direction_guard_uses_independent_whole_track_disagreement():
    _, packet = example()
    packet["condition"] = "complete"
    packet["signals"] = [
        signal("text", "text", "Embedding", [.10, .80, .10]),
        signal("audio", "audio", "Omni", [.10, .20, .70]),
        signal("visual", "visual", "Omni", [.70, .20, .10]),
    ]
    _, final = answer()
    reply = {"final": final, "observation": None}
    _, _, features, direction, context = comparative_proposal(packet, reply, "targeted")
    assert direction == "negative/neutral" and context == "av_polarity_conflict"
    head = {"weights": [0.] * len(features), "intercept": 1.,
            "directions": {direction: {"threshold": .5, "evidence": [context]}}}
    policy = {"version": 2, "heads": {"targeted": {"complete": head}}}
    assert select(packet, reply, "targeted", policy)[0] == "neutral"
    packet["signals"][1] = signal("audio", "audio", "Omni", [.70, .20, .10])
    reply["observation"] = signal("audio-window", "audio", "MiniCPM-o", [.02, .97, .01])
    assert comparative_proposal(packet, reply, "targeted")[-1] == "av_support_previous"
    assert select(packet, reply, "targeted", policy) is None
    packet["condition"] = "no_visual"
    assert select(packet, reply, "targeted", policy) is None
