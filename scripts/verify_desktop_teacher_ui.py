"""Open a real video through Qt's file page and verify the deployed teacher result."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog

from emotion_assistant.controller import Controller
from emotion_assistant.paths import configure_environment
from emotion_assistant.ui import MainWindow


MODEL = "cmma_segment_supervised"


def run(args):
    configure_environment()
    app = QApplication(sys.argv[:1])
    controller = Controller(":memory:")
    window = MainWindow(controller)
    page = window.local_media_page
    result = {"file": str(args.source), "expected_model": MODEL, "expected_label": args.expected,
              "transcription_allowed": not args.without_transcript, "checks": [], "passed": False}
    start = time.monotonic()
    samples = []

    def check(condition, description):
        if not condition:
            raise AssertionError(description)
        result["checks"].append(description)

    def finish(exc=None):
        timer.stop()
        guard.stop()
        result["seconds"] = round(time.monotonic() - start, 3)
        result["qt_worker_samples"] = len(samples)
        result["max_worker_tick_gap_s"] = round(max((b-a for a, b in zip(samples, samples[1:])), default=0.), 3)
        if exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        elif args.screenshot is not None:
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            if not window.grab().save(str(args.screenshot)):
                result["error"] = "Could not save the requested screenshot"
        result["passed"] = "error" not in result
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if page._worker is not None:
            page.cancel()
            page._worker.finished.connect(app.quit)
        else:
            app.quit()

    def poll():
        if page._worker is not None:
            samples.append(time.monotonic())
            return
        try:
            check(page.result is not None, f"File inference finishes: {page.status.text()}")
            observed = page.result.get("foundation_clip") or {}
            result["clip"] = {k: observed[k] for k in ("model", "label", "condition", "status", "scores", "reasons",
                                                     "used_modalities")
                              if k in observed}
            check(observed.get("model") == MODEL, "File output identifies the published teacher")
            label = ("abstain" if observed.get("status") == "insufficient_evidence" else observed.get("label"))
            check(label == args.expected,
                  f"File output matches the archived release prediction, observed {label!r}")
            if args.expected_condition:
                check(observed.get("condition") == args.expected_condition, "File output reports the observed condition")
            if args.without_transcript:
                check("text" not in observed.get("used_modalities", []),
                      "Transcription opt-out excludes text evidence")
            if args.expected_scores:
                scores = observed.get("scores") or {}
                keys = ("negative", "neutral", "positive")
                delta = max(abs(scores.get(key, -1.) - expected)
                            for key, expected in zip(keys, args.expected_scores, strict=True))
                result["max_score_delta"] = delta
                check(delta <= args.score_tolerance, "Posterior scores match the archived release within tolerance")
            check(bool(page.clip_readout.text()), "Qt renders the recognition result")
            check(page.export_button.isEnabled(), "Qt enables result export")
            check(bool(samples), "Qt event loop stays responsive while the inference worker runs")
        except Exception as exc:
            finish(exc)
        else:
            finish()

    def load():
        try:
            window.tabs.setCurrentWidget(page)
            page.foundation.setChecked(True)
            check(page.foundation_policy.currentData() == MODEL, "File page defaults to the published teacher")
            page.transcribe.setChecked(not args.without_transcript)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(args.source), "")):
                page.choose_button.click()
            check(page._worker is not None, "Qt file selection starts background media analysis")
            samples.append(time.monotonic())
            timer.start()
        except Exception as exc:
            finish(exc)

    timer = QTimer()
    timer.setInterval(200)
    timer.timeout.connect(poll)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(lambda: finish(TimeoutError("Real desktop recognition exceeded its timeout")))
    window.show()
    QTimer.singleShot(0, load)
    guard.start(int(args.timeout * 1000))
    try:
        app.exec()
    finally:
        controller.shutdown()
        window.close()
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Real local video file")
    parser.add_argument("--expected", choices=("negative", "neutral", "positive", "abstain"), required=True)
    parser.add_argument("--expected-condition")
    parser.add_argument("--expected-scores", nargs=3, type=float, metavar=("NEGATIVE", "NEUTRAL", "POSITIVE"))
    parser.add_argument("--score-tolerance", type=float, default=.02)
    parser.add_argument("--without-transcript", action="store_true")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    args.source = args.source.resolve(strict=True)
    raise SystemExit(run(args))
