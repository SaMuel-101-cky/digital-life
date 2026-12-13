import asyncio
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from tests import test_cosyvoice
from eval.e2e.run_live_e2e_client import Capture


class Recovery(unittest.TestCase):
    def test_segmented_reply_waits_for_every_queued_segment(self):
        async def check(mode, final_end, deadline, *, llm_finished=True):
            with TemporaryDirectory() as folder:
                cap = object.__new__(Capture)
                cap.out = Path(folder)
                cap.mode = mode
                cap.track_tts_segments = True
                now = 0.0
                cap.loop = SimpleNamespace(time=lambda: now)
                cap.audio_events = {"reply": [
                    {"status": "end", "time": 0.0, "tts_segment_id": "first"},
                    {"status": "end", "time": 0.0, "tts_segment_id": "first"},
                ]}
                cap.audio_last_loud = {}
                segments = ("first", "last") if mode == "chat" else ("first",)
                stages = [{"request_id": "reply", "event": "tts_segment_queued", "tts_segment_id": segment}
                          for segment in segments]
                stages.append({"request_id": "another-reply", "event": "tts_segment_queued", "tts_segment_id": "other"})
                if mode == "chat" and llm_finished:
                    stages.append({"request_id": "reply", "event": "llm_response_complete"})
                (cap.out / "service_events.jsonl").write_text("\n".join(map(json.dumps, stages)), encoding="utf-8")

                async def tick(delay):
                    nonlocal now
                    now += delay
                    if final_end is not None and now - delay < final_end <= now:
                        cap.audio_events["reply"].append(
                            {"status": "end", "time": now, "tts_segment_id": "last"})

                with patch("eval.e2e.run_live_e2e_client.asyncio.sleep", tick):
                    finished = await cap._wait_audio_idle("reply", deadline)
                return finished, now

        finished, now = asyncio.run(check("chat", 3.0, 6.0))
        self.assertTrue(finished)
        self.assertGreaterEqual(now, 3.8)
        self.assertFalse(asyncio.run(check("chat", None, 2.0))[0])
        self.assertFalse(asyncio.run(check("chat", 3.0, 6.0, llm_finished=False))[0])
        self.assertTrue(asyncio.run(check("echo", None, 2.0))[0])

    def test_measurement_window_and_reply_timeout_are_distinct(self):
        cap = object.__new__(Capture)
        cap.track_tts_segments = True
        cap.skip_interruption = True
        cap.reply_timeout = 60
        self.assertEqual(cap._first_media_failure("reply", 166.0, 210.0)["event"],
                         "measurement_window_ended_before_first_reply")
        self.assertEqual(cap._first_media_failure("reply", 0.0, 210.0)["event"], "first_reply_media_timeout")

    def test_exhausted_budget_and_non_busy_errors_do_not_retry(self):
        from threading import Event
        from integrations.cosyvoice.adapter import open_when_available
        for code, budget in [(409, 0), (502, 10)]:
            error = HTTPError("local", code, "unavailable", {}, io.BytesIO())
            with patch("integrations.cosyvoice.adapter.urlopen", side_effect=error) as call:
                with self.assertRaises(HTTPError):
                    open_when_available(None, Event(), budget)
                self.assertEqual(call.call_count, 1)

    def test_busy_then_audio(self):
        tts, frames = test_cosyvoice.AudioTests().make_tts()
        busy = HTTPError("local",409,"busy",{},io.BytesIO())
        with patch("integrations.cosyvoice.adapter.urlopen",side_effect=[busy, io.BytesIO(bytes(320))]):
            tts.txt_to_audio(("new", {"request_id":"new"}))
        self.assertEqual([m["status"] for _,m in frames],["start","end"])

    def test_cancel_while_busy(self):
        tts, frames = test_cosyvoice.AudioTests().make_tts()
        def busy(*a, **kw):
            tts.flush_talk()
            raise HTTPError("local",409,"busy",{},io.BytesIO())
        with patch("integrations.cosyvoice.adapter.urlopen",side_effect=busy) as call:
            tts.txt_to_audio(("old", {}))
        self.assertEqual(call.call_count,1)
        self.assertFalse(frames)

    def test_missing_video_reported(self):
        async def check():
            cap = object.__new__(Capture)
            cap.track_ready = {k:asyncio.Event() for k in ("video","audio")}
            cap.track_ready["audio"].set()
            with self.assertRaisesRegex(asyncio.TimeoutError,"video"):
                await cap.wait_media(0.01)
            cap.track_ready["video"].set()
            await cap.wait_media(1)
        asyncio.run(check())
