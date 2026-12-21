import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

class EventTests(unittest.TestCase):
    def test_request_metadata_is_recorded_without_text(self):
        from eval.cival_e2e_events import record_stage
        with tempfile.TemporaryDirectory() as folder:
            env = {"CIVAL_E2E_RUN_DIR": folder, "CIVAL_E2E_REQUEST_ID": "fallback", "CIVAL_E2E_CASE": "E2E-02"}
            previous = {key: os.environ.get(key) for key in env}
            os.environ.update(env)
            try:
                record_stage("tts_first_pcm", 1.0, 1.125, {"request_id": "actual", "session_id": "session", "text": "private"})
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
            item = json.loads((Path(folder) / "service_events.jsonl").read_text())
            self.assertEqual(item["request_id"], "actual")
            self.assertEqual(item["elapsed_ms"], 125.0)
            self.assertEqual(item["session_id"], "session")
            self.assertNotIn("text", item)

class PatchTests(unittest.TestCase):
    def make_repo(self, root):
        root.mkdir()
        for args in [("init",), ("config", "user.name", "test"), ("config", "user.email", "test@example.invalid")]:
            subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
        (root / "a.txt").write_text("before\n")
        subprocess.run(["git", "-C", str(root), "add", "a.txt"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-m", "baseline"], check=True, capture_output=True)
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()

    def test_apply_is_idempotent_and_retains_unrelated_file(self):
        from eval.apply_patches import inspect_patch, apply_patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "repo"
            head = self.make_repo(root)
            (root / "a.txt").write_text("after\n")
            diff = subprocess.check_output(["git", "-C", str(root), "diff"], text=True)
            subprocess.run(["git", "-C", str(root), "checkout", "--", "a.txt"], check=True)
            patch_file = Path(folder) / "change.patch"
            patch_file.write_text(diff)
            (root / "unrelated.txt").write_text("keep me")
            self.assertEqual(inspect_patch(root, patch_file, head), "ready")
            apply_patch(root, patch_file, head)
            self.assertEqual(inspect_patch(root, patch_file, head), "applied")
            apply_patch(root, patch_file, head)
            self.assertEqual((root / "unrelated.txt").read_text(), "keep me")

    def test_wrong_baseline_is_rejected(self):
        from eval.apply_patches import inspect_patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "repo"
            self.make_repo(root)
            with self.assertRaises(RuntimeError):
                inspect_patch(root, Path(folder) / "missing.patch", "0000000")

class RunnerTests(unittest.TestCase):
    def test_gpu_sampler_can_use_windows_powershell_when_pwsh_is_absent(self):
        from eval.e2e.run_live_e2e_case import find_sampler_shell

        with patch("eval.e2e.run_live_e2e_case.shutil.which", side_effect=[None, "powershell.exe"]):
            self.assertEqual(find_sampler_shell(), "powershell.exe")

    def test_cosyvoice_command_uses_repository_entry_and_local_paths(self):
        from eval.e2e.run_live_e2e_case import build_server_command
        command, cwd = build_server_command(Path("resources"), "wav2lip", "avatar", "cosyvoice", "http://127.0.0.1:9881", 8014, "", "")
        self.assertEqual(command[2:4], ["-m", "integrations.cosyvoice.launcher"])
        self.assertIn("--local-root", command)
        self.assertIn("resources", command)
        self.assertNotIn("app.py", command)
        self.assertNotIn("glm-5.4", command)

    def test_failed_empty_or_short_run_cannot_be_completed(self):
        from eval.e2e.run_live_e2e_client import measurement_status
        self.assertEqual(measurement_status([], [], 180, 180, 3), "failed")
        self.assertEqual(measurement_status([{}, {}, {}], [], 12, 180, 3), "failed")
        self.assertEqual(measurement_status([{}, {}, {}], [{"event": "timeout"}], 180, 180, 3), "failed")
        self.assertEqual(measurement_status([{}, {}, {}], [], 180, 180, 3), "completed")

class EvidenceTests(unittest.TestCase):
    def test_module_fps_uses_total_frames_over_paired_generation_time(self):
        from eval.models.evidence import stage_metrics
        from eval.models.run_avatar_suite import excel_values

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "inference.log"
            log.write_text("\n".join([
                "[CIVAL_METRIC] load_start 1 0",
                "[CIVAL_METRIC] load_end 4 0",
                "[CIVAL_METRIC] generate_start 10 0",
                "[CIVAL_METRIC] generate_end 11 10",
                "[CIVAL_METRIC] generate_start 20 0",
                "[CIVAL_METRIC] generate_end 22 30",
                "[CIVAL_METRIC] generate_start 23 0",
            ]), encoding="utf-8")
            record = stage_metrics(log)
        self.assertEqual(record["load_s"], 3)
        self.assertEqual(record["generated_frames"], 40)
        self.assertEqual(record["generate_windows"], 2)
        self.assertEqual(record["unpaired_markers"], 1)
        self.assertAlmostEqual(record["generate_fps"], 40 / 3)
        self.assertEqual(record["timing_status"], "incomplete")
        excel = excel_values(record, {}, "ok")
        self.assertTrue(all(excel[k] is None for k in "LMN"))
        self.assertEqual(excel["R"], "已跑通")
        self.assertIsNone(excel["J"])
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "complete.log"
            log.write_text("[CIVAL_METRIC] load_start 1 0\n[CIVAL_METRIC] load_end 2 0\n"
                           "[CIVAL_METRIC] generate_start 10 0\n[CIVAL_METRIC] generate_end 13 40\n")
            complete = stage_metrics(log)
        self.assertEqual(complete["timing_status"], "complete")
        self.assertAlmostEqual(excel_values(complete, {}, "ok")["N"], 75)

    def test_invalid_offline_output_is_a_failed_process(self):
        from eval.models.avatar_bench import require_valid_output
        with self.assertRaises(RuntimeError):
            require_valid_output(0, False, None)
        with self.assertRaises(RuntimeError):
            require_valid_output(0, True, 0)
        require_valid_output(0, True, 1.5)

    def test_failed_or_empty_gpu_sampler_cannot_validate_run(self):
        from eval.e2e.run_live_e2e_case import sampling_ok
        self.assertFalse(sampling_ok(1, {"samples": 5}))
        self.assertFalse(sampling_ok(0, {"samples": 0}))
        self.assertFalse(sampling_ok(0, {}))
        self.assertTrue(sampling_ok(0, {"samples": 5}))

class CaptureEvidenceTests(unittest.TestCase):
    def test_capture_coverage_rejects_truncated_tracks(self):
        from eval.e2e.run_live_e2e_client import media_coverage_ok
        self.assertFalse(media_coverage_ok([0, 20], 20, 0, 180))
        self.assertFalse(media_coverage_ok([0, 179], None, 0, 180))
        self.assertTrue(media_coverage_ok([0, 179], 179, 0, 180))

    def test_request_fps_is_refreshed_after_playback(self):
        from eval.e2e.run_live_e2e_client import Capture
        capture = Capture.__new__(Capture)
        capture.started = 0
        capture.video_times = [1.0]
        capture.video_events = {"r": [1.0]}
        capture.audio_first = {"r": 1.0}
        with tempfile.TemporaryDirectory() as folder:
            capture.out = Path(folder)
            metric = capture.summarize_request("r", 0.0, None)
            self.assertIsNone(metric["client_reply_fps"])
            capture.video_times = [1.0, 1.04, 1.08]
            capture.video_events = {"r": [1.0, 1.08]}
            refreshed = capture.finalize_metrics([metric])
            self.assertAlmostEqual(refreshed[0]["client_reply_fps"], 25.0)

    def test_receive_failure_is_recorded(self):
        import asyncio
        from eval.e2e.run_live_e2e_client import Capture
        class FailedTrack:
            kind = "video"
            async def recv(self):
                raise RuntimeError("decoder stopped")
        capture = Capture.__new__(Capture)
        capture.failures = []
        capture.closing = False
        asyncio.run(capture._receive(FailedTrack()))
        self.assertEqual(capture.failures[0]["event"], "receive_track_failed")
