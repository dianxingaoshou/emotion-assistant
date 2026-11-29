"""Verify the app's live teacher bridge using timestamped frames from a known video."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emotion_assistant.desktop_teacher import MODEL, analyze_teacher_live
from emotion_assistant.file_tracks import media_info, video_frames
from emotion_assistant.live_teacher_capture import LiveTeacherBuffer
from scripts.chsims_teacher_data import waveform_from_track


def verify(media):
    tracks, origin = media_info(media, want_video=True)
    pcm = waveform_from_track(media, tracks["audio"], origin)
    end = len(pcm) / 16000
    if not 0. < end <= 9.:
        raise ValueError("Use a clip that fits the complete live utterance limit")
    buffer = LiveTeacherBuffer()
    buffer.enable(True)
    for image, _, stamp, _ in video_frames(media, tracks["video"], origin, lambda: None, {}, 60, .25):
        if stamp < end:
            buffer.add_frame(stamp, image)
    buffer.add_utterance("recorded-fixture", pcm, 0., end)
    clip = buffer.snapshot("recorded-fixture", end)
    try:
        result = analyze_teacher_live(clip)
    finally:
        buffer.enable(False)
    passed = result.get("model") == MODEL and result.get("status") == "ok" and clip.revoked.is_set()
    return {"passed": passed, "input": media.name, "hardware_opened": False,
            "capture_fixture": "native timed camera frames and PCM from a prerecorded file",
            "camera_frames": len(clip.frames), "duration_s": end, "result": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = verify(args.media)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(results["result"])
    sys.exit(0 if results["passed"] else 1)
