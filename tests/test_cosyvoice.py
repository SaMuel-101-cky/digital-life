import io
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

LOCAL = Path(os.environ.get("DIGITAL_LIFE_LOCAL_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(LOCAL / "LiveTalking"))

class Fragmented(io.BytesIO):
    def read(self, size=-1):
        return super().read(min(size, 3))

class AudioTests(unittest.TestCase):
    @patch.dict(os.environ, {"CIVAL_E2E_RUN_DIR": "test-run"})
    @patch("eval.cival_e2e_events.record_stage")
    def test_avatar_segment_is_not_registered_twice(self, record):
        tts, _ = self.make_tts()
        info = {"request_id": "reply", "tts_segment_id": "avatar-segment"}
        tts.put_msg_txt("hello", info)
        self.assertEqual(tts.msgqueue.get_nowait(), ("hello", info))
        record.assert_not_called()

        # Backends without avatar-side tracking still need a unique ID per sentence.
        request = {"request_id": "reply"}
        for text in ("one", "two"):
            tts.put_msg_txt(text, request)
        ids = [tts.msgqueue.get_nowait()[1]["tts_segment_id"] for _ in range(2)]
        self.assertEqual(len(set(ids)), 2)
        self.assertNotIn("tts_segment_id", request)
        self.assertEqual([call.args[3]["tts_segment_id"] for call in record.call_args_list], ids)

    def test_arbitrary_boundaries_and_final_padding(self):
        from integrations.cosyvoice.adapter import pcm_frames
        frames = list(pcm_frames(Fragmented(b"\x00\x80\x00\x00\xff\x7f"), 2, lambda: True))
        self.assertEqual(len(frames), 2)
        np.testing.assert_array_equal(frames[0], [-1.0, 0.0])
        np.testing.assert_array_equal(frames[1], [32767 / 32768, 0.0])

    def test_truncated_sample_is_rejected(self):
        from integrations.cosyvoice.adapter import pcm_frames
        with self.assertRaises(ValueError):
            list(pcm_frames(io.BytesIO(b"x"), 320, lambda: True))

    def test_interrupt_during_read_discards_old_audio(self):
        from integrations.cosyvoice.adapter import pcm_frames
        active = [True]
        class Interrupt(io.BytesIO):
            def read(self, size):
                active[0] = False
                return super().read(size)
        self.assertEqual(list(pcm_frames(Interrupt(b"\0" * 640), 320, lambda: active[0])), [])

    def make_tts(self):
        from integrations.cosyvoice.adapter import CosyVoiceTTS
        frames = []
        parent = SimpleNamespace(put_audio_frame=lambda audio, meta: frames.append((audio, meta)))
        return CosyVoiceTTS(SimpleNamespace(fps=50, TTS_SERVER="http://localhost:9881"), parent), frames

    def test_adapter_uses_configured_frames_and_preserves_metadata(self):
        tts, frames = self.make_tts()
        response = io.BytesIO(b"\0" * 322)
        metadata = {"request_id": "abc", "tts": {"voice": "test"}}
        with patch("integrations.cosyvoice.adapter.urlopen", return_value=response):
            tts.txt_to_audio(("你好", metadata))
        self.assertEqual([len(a) for a, _ in frames], [160, 160, 160])
        self.assertEqual(frames[0][1]["status"], "start")
        self.assertEqual(frames[-1][1]["status"], "end")
        self.assertTrue(all(m["request_id"] == "abc" for _, m in frames))
        self.assertNotIn("status", metadata)

    def test_http_error_does_not_kill_next_request(self):
        tts, frames = self.make_tts()
        with patch("integrations.cosyvoice.adapter.urlopen", side_effect=OSError("offline")):
            tts.txt_to_audio(("first", {}))
        self.assertEqual(frames, [])
        with patch("integrations.cosyvoice.adapter.urlopen", return_value=io.BytesIO(b"\0" * 320)):
            tts.txt_to_audio(("second", {}))
        self.assertEqual(frames[-1][1]["status"], "end")

    def test_registration_patch_rejects_unknown_layout(self):
        from integrations.cosyvoice.launcher import enable_cosyvoice
        with self.assertRaises(RuntimeError):
            enable_cosyvoice("class BaseAvatar: pass")
        source = "modules = {\n            # 'cosyvoice': 'tts.cosyvoice',\n}\n"
        enabled = enable_cosyvoice(source)
        self.assertEqual(enable_cosyvoice(enabled), enabled)
        self.assertIn("            'cosyvoice': 'integrations.cosyvoice.adapter',", enabled)


    def test_broken_http_body_does_not_kill_tts_worker(self):
        from http.client import IncompleteRead
        tts, frames = self.make_tts()
        class Broken(io.BytesIO):
            def read(self, size):
                raise IncompleteRead(b"x", 10)
        with patch("integrations.cosyvoice.adapter.urlopen", return_value=Broken()):
            tts.txt_to_audio(("broken", {}))
        self.assertEqual(frames, [])

if __name__ == "__main__":
    unittest.main()
