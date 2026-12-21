import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from realtime import prepare_musetalk


class OfficialAssets(unittest.TestCase):
    def test_path_rejected(self):
        with self.assertRaises(ValueError):
            prepare_musetalk.assets("../p1")

    def test_check_and_reuse_do_not_run_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("video/yongen.mp4", "audio/yongen.wav"):
                path = root / name
                path.parent.mkdir()
                path.touch()
            with patch.object(prepare_musetalk, "DATA", root), patch.object(
                    prepare_musetalk, "AVATARS", root), patch("realtime.prepare_musetalk.subprocess.run") as run:
                with self.assertRaises(FileNotFoundError):
                    prepare_musetalk.assets("yongen", check=True)
                cache = root / "musetalk_yongen_v1"
                for name in ("coords.pkl", "mask_coords.pkl", "mask/00000000.png",
                             "full_imgs/00000000.png", "latents.pt", "voice.wav"):
                    path = cache / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                self.assertEqual(prepare_musetalk.assets("yongen"),
                                 (root / "video/yongen.mp4", cache / "voice.wav", cache.name))
                run.assert_not_called()
