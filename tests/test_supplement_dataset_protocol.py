import json
import tempfile
import unittest
from pathlib import Path

from eval.e2e.run_dataset_e2e_client import reply_length, trigger_input
from eval.e2e.run_supplement_dataset import DATASET, MODELS, select_dataset, tts_service_command


class SupplementDatasetProtocolTests(unittest.TestCase):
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
