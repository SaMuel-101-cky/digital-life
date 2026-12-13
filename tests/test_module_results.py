"""Regressions for the module runner. No GPU or model weights required."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from eval.models import run_avatar_suite as suite
from eval.models.evidence import stage_metrics, write_csv, write_json


class ModuleResults(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_upload_requires_video_during_playback_and_both_tracks_at_end(self):
        for frames, first, end, finished in [
            ([], 2.2, 4, True),
            ([1.5, 4.1], 2.2, 4, True),
            ([2.5], None, 4, True),
            ([2.5], 2.2, None, False),
            ([2.5], 2.2, 4, False),
        ]:
            with self.subTest(frames=frames, first=first, end=end, finished=finished):
                row = suite.playback_metrics(1, 1.1, first, 2, end, frames, finished)
                self.assertIsNotNone(suite.playback_error(row))
                self.assertFalse(row["playback_complete"])
        row = suite.playback_metrics(1, 1.1, 2.2, 2, 4, [1.5, 2.1, 3.9, 4.2], True)
        self.assertIsNone(suite.playback_error(row))
        self.assertEqual(row["upload_to_first_audio_ms"], 1200)
        self.assertEqual(row["decoded_video_frames"], 2)

    def test_plan_counts_do_not_use_successful_samples_as_denominator(self):
        texts = self.root / "sentences.txt"
        texts.write_text("# comment\n1. Hello\n2. World\n", encoding="utf-8")
        args = SimpleNamespace(texts=texts, tts_rounds=3, emotion_runs=10, runs=2)
        for case, expected in [("01", 2), ("03", 2), ("05", 6), ("06", 6), ("07", 6),
                               ("08", 10), ("10", 10)]:
            self.assertEqual(suite.expected_trials(args, case), expected)
            self.assertIsNone(suite.completion_error(dict(requests=expected, successful=expected), expected))
            self.assertIsNotNone(suite.completion_error(dict(requests=1, successful=1), expected))
            self.assertIsNotNone(suite.completion_error({}, expected))

    def test_exit_zero_with_only_preview_or_intermediate_must_fail(self):
        def fake_command(args, case, output, folder):
            batch = folder / "batch"
            batch.mkdir()
            rows = []
            for name in ("clip_concat.mp4", "clip_woa_sig.mp4"):
                path = batch / name
                path.touch()
                rows.append(dict(run=1, status="ok", output=path, video_s=5, wall_s=10, wall_rtf=2))
            write_csv(batch / "summary.csv", rows)
            return [sys.executable, "-c", "pass"], folder

        with (patch.object(suite, "case_command", fake_command),
              patch.object(suite, "revision", return_value=None),
              patch.object(suite, "gpu_identity", return_value={"uuid": "test"}),
              patch.object(suite, "gpu_samples", return_value=nullcontext({})),
              patch.object(sys, "argv", ["suite", "--cases", "03", "--runs", "1",
                                         "--output-root", str(self.root)])):
            self.assertEqual(suite.main(), 1)
        result = json.loads(next(self.root.glob("*/suite.json")).read_bytes())["cases"][0]
        self.assertEqual(result["metrics"]["successful"], 0)
        self.assertIn("successful 0", result["error"])
        self.assertEqual(result["excel"]["R"], "失败")

    def test_timing_gap_does_not_shift_later_runs(self):
        batch = self.root / "batch"
        batch.mkdir()
        rows = []
        for i in (1, 2):
            folder = batch / f"run-{i:02d}"
            folder.mkdir()
            video = folder / "main.mp4"
            video.touch()
            rows.append(dict(run=i, status="ok", output=video, video_s=5, wall_s=10, wall_rtf=2))
        write_csv(batch / "summary.csv", rows)
        write_json(folder / "timing.json", {"stages": dict(load_s=1, generate_fps=25,
                   generated_frames=100, generate_s=4, timing_status="complete")})
        metrics, gpu = suite.offline_results(self.root, 2)
        self.assertEqual(metrics["successful"], 2)
        self.assertEqual(metrics["incomplete_timing_runs"], [1])
        self.assertEqual(metrics["generate_fps"], 25)
        self.assertIsNone(suite.excel_values(metrics, gpu, "ok")["M"])
        video.unlink()
        metrics, _ = suite.offline_results(self.root, 2)
        self.assertEqual(metrics["successful"], 1)
        self.assertIsNotNone(suite.completion_error(metrics, 2))

    def test_bad_markers_keep_valid_observations_but_invalidate_timing(self):
        log = self.root / "invalid.log"
        for bad in ("generate_end 11 10", "generate_start nan 0", "load_start corrupt",
                    "generate_start 11 0\n[CIVAL_METRIC] generate_end 10 5"):
            log.write_text("[CIVAL_METRIC] load_start 1 0\n[CIVAL_METRIC] load_end 2 0\n"
                           "[CIVAL_METRIC] generate_start 4 0\n[CIVAL_METRIC] generate_end 5 25\n"
                           "[CIVAL_METRIC] " + bad)
            metrics = stage_metrics(log)
            self.assertEqual(metrics["generate_fps"], 25)
            self.assertEqual(metrics["timing_status"], "incomplete")
            self.assertIsNone(suite.excel_values(metrics, {}, "ok")["N"])
