from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval.e2e.video_services import input_paths, managed_services, service_commands


class VideoInputsTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / "portrait.png").write_bytes(b"image")
        (self.root / "reference.wav").write_bytes(b"audio")
        (self.root / "reference.txt").write_text("参考文字", encoding="utf-8")
        self.config = {
            "model": "flashhead_lite", "worker_port": 9873, "tts": "cosyvoice3",
            "tts_server": "http://127.0.0.1:9891", "portrait": "portrait.png",
            "reference_audio": "reference.wav", "reference_text_file": "reference.txt",
        }

    def test_commands_route_inputs_to_correct_services(self):
        for model, port in (("flashhead_lite", 9873), ("flashhead_pro", 9874), ("ditto", 9875)):
            config = dict(self.config, model=model, worker_port=port)
            tts, video = service_commands(self.root, config, self.root / "inline.txt")
            self.assertEqual(tts[1][tts[1].index("--reference") + 1], str(self.root / "reference.wav"))
            self.assertEqual(tts[1][tts[1].index("--transcript") + 1], str(self.root / "reference.txt"))
            self.assertEqual(video[1][video[1].index("--portrait") + 1], str(self.root / "portrait.png"))
            self.assertEqual(video[2:], (port, model))

    def test_official_face_crop_is_optional_and_saved_per_run(self):
        for model in ("flashhead_lite", "flashhead_pro"):
            config = dict(self.config, model=model)
            path = self.root / "services" / "reference.txt"
            _, video = service_commands(self.root, config, path)
            self.assertNotIn("--use-face-crop", video[1])
            config["use_face_crop"] = True
            _, video = service_commands(self.root, config, path)
            self.assertIn("--use-face-crop", video[1])
            self.assertEqual(video[1][video[1].index("--face-crop-output") + 1],
                             str(path.with_name("face_crop.png")))

    def test_inline_text_and_missing_transcript(self):
        self.config["reference_text"] = "新的逐字稿"
        self.assertEqual(input_paths(self.root, self.config, self.root / "inline.txt")[2], self.root / "inline.txt")
        self.config["reference_text"] = " "
        with self.assertRaises(ValueError):
            input_paths(self.root, self.config, self.root / "inline.txt")
        del self.config["reference_text"]
        self.config["reference_text_file"] = "missing.txt"
        with self.assertRaises(ValueError):
            input_paths(self.root, self.config, self.root / "inline.txt")

    @patch("eval.e2e.video_services.wait_ready")
    @patch("eval.e2e.video_services.subprocess.Popen")
    @patch("eval.e2e.video_services.socket.socket")
    def test_services_stop_if_video_startup_fails(self, socket, popen, wait_ready):
        wait_ready.side_effect = [None, RuntimeError("video failed")]
        popen.return_value.poll.return_value = None
        self.config.pop("reference_text_file")
        self.config["reference_text"] = "测试文字"
        folder = self.root / "services"
        with self.assertRaisesRegex(RuntimeError, "video failed"):
            with managed_services(self.root, self.config, folder):
                self.fail("Startup should have failed")
        self.assertEqual((folder / "reference.txt").read_text(encoding="utf-8"), "测试文字")
        self.assertEqual(popen.return_value.terminate.call_count, 2)

    def test_dry_run_does_not_write(self):
        folder = self.root / "services"
        with redirect_stdout(io.StringIO()), managed_services(self.root, self.config, folder, dry_run=True):
            self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()
