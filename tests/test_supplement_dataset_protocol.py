import asyncio
import json
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from pathlib import Path

from eval.e2e.run_dataset_e2e_client import reply_length, trigger_input, run
from eval.e2e.run_supplement_dataset import DATASET, MODELS, dataset_plan, select_dataset, tts_service_command
from eval.e2e import e2e_suite
from eval.e2e.e2e_suite import dataset_rows


class SupplementDatasetProtocolTests(unittest.TestCase):
    def test_cancelled_session_does_not_report_partial_success_as_completed(self):
        async def simulate(folder):
            args = SimpleNamespace(out=folder, dataset=DATASET, case="E2E-19", mode="echo",
                                   avatar="flashhead_lite", tts="cosyvoice3", base_url="", reply_timeout=300)
            with patch("eval.e2e.run_dataset_e2e_client.Capture") as factory, patch("builtins.print") as output:
                capture = factory.return_value
                capture.loop = asyncio.get_running_loop()
                capture.video_times = []
                capture.connect = AsyncMock()
                capture.close = AsyncMock()
                capture.post_chat = AsyncMock(side_effect=[None, None, asyncio.CancelledError()])
                capture._wait_reply = AsyncMock(return_value=None)
                capture._wait_audio_idle = AsyncMock(return_value=True)
                capture.audio_first.__contains__.return_value = True
                capture.summarize_request.return_value = {}
                capture.finalize_metrics.side_effect = lambda rows: rows
                with self.assertRaises(asyncio.CancelledError):
                    await run(args)
                self.assertTrue(any("[2/12] PERF-SHORT-01" in c.args[0] for c in output.call_args_list))
                capture.close.assert_awaited_once()
        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(simulate(Path(folder)))
            report = json.loads((Path(folder) / "client_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["completed_reply_count"], 1)
            self.assertEqual(report["status"], "interrupted")

    def setUp(self):
        self.data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
        self.cases = {case["id"]: case for case in self.data["cases"]}

    def test_repeats_match_protocol(self):
        expected = {"short": 2, "long": 3, "interrupt": 3}
        for kind, repeats in expected.items():
            self.assertEqual(self.data["protocol"][kind + "_repeat_count"], repeats)
            for case in self.cases.values():
                if case["type"] == kind:
                    self.assertEqual(case["recommended_repeats"], repeats)
        self.assertEqual(sum(c["recommended_repeats"] for c in self.cases.values()), 12)

    def test_video_steps_and_selection(self):
        self.assertEqual(dataset_plan()["cases"], self.data["cases"])
        normal = dataset_plan(step="long")["cases"]
        self.assertEqual(sum(q["recommended_repeats"] for q in normal), 9)
        interrupt = dataset_plan(step="interrupt", rounds=2)["cases"]
        self.assertEqual([(q["id"], q["recommended_repeats"]) for q in interrupt], [("PERF-INT-01", 2)])
        self.assertEqual(dataset_plan(["PERF-SHORT-01"], 1)["cases"][0]["recommended_repeats"], 1)
        with self.assertRaises(ValueError):
            dataset_plan(["PERF-INT-01"], step="long")

    def test_video_recovery_is_per_trial(self):
        trials = [dict(dataset_case="PERF-INT-01", repeat=i, success=True,
                       recovery={"interrupt_to_first_audio_s": i, "interrupt_to_first_video_frame_s": i+1})
                  for i in (1, 2)]
        rows = list(dataset_rows(self.data, {"client_metrics": {"metrics": trials}}))
        self.assertEqual([r["recovery_audio_s"] for r in rows], [1, 2])

    def test_video_cli_uses_one_dataset_session(self):
        for case in e2e_suite.VIDEO_SUPPLEMENT_CASES:
            argv = ["suite", "--case", case, "--mode", "echo", "--dry-run",
                    "--dataset-case", "PERF-SHORT-01", "--repeats", "1"]
            with self.subTest(case=case), patch("sys.argv", argv), patch("builtins.print"), \
                    patch.object(e2e_suite, "input_paths"), patch.object(e2e_suite, "managed_services"), \
                    patch.object(e2e_suite.Path, "is_file", return_value=True), \
                    patch.object(e2e_suite.subprocess, "run") as run:
                run.return_value.returncode = 0
                self.assertEqual(e2e_suite.main(), 0)
                run.assert_called_once()
                command = run.call_args.args[0]
                self.assertIn("--dataset", command)
                self.assertNotIn("--skip-interruption", command)
                self.assertEqual(command[command.index("--reply-timeout") + 1], "300")

    def test_interrupt_uses_new_long_case(self):
        long = self.cases["PERF-LONG-01"]
        interrupt = self.cases["PERF-INT-01"]
        self.assertEqual(interrupt["trigger_text"], long["text"])
        self.assertEqual(interrupt["echo_trigger_reply"], long["echo_reference_reply"])
        self.assertEqual(trigger_input(interrupt, self.cases, "chat"), long["text"])
        self.assertEqual(trigger_input(interrupt, {}, "echo"), long["echo_reference_reply"])
        self.assertTrue(reply_length(long["echo_reference_reply"], long["expected_reply_chars"])["reply_length_in_range"])

    def test_filtered_interrupt_keeps_trigger(self):
        with tempfile.TemporaryDirectory() as folder:
            path = select_dataset(Path(folder), ["PERF-INT-01"], 1, True)
            data = json.loads(path.read_text(encoding="utf-8"))
            case = data["cases"][0]
            self.assertEqual(case["recommended_repeats"], 1)
            self.assertIn("350至500字", trigger_input(case, {}, "chat"))
            self.assertIn("20至40字", case["interrupt_text"])

    def test_cosyvoice2_uses_paired_reference_and_own_server(self):
        number, envname, slug = MODELS["E2E-08"]
        command, health_mode = tts_service_command("E2E-08", number, envname, "p1", 28999)
        self.assertEqual(slug, "cosyvoice")
        self.assertIn("integrations.cosyvoice.server", command)
        self.assertIn("zero-shot", command)
        self.assertTrue(command[command.index("--prompt-wav") + 1].endswith("p1.wav"))
        self.assertTrue(command[command.index("--prompt-text-file") + 1].endswith("p1.txt"))
        self.assertEqual(health_mode, "zero-shot")
