from pathlib import Path
from queue import Queue
from threading import Lock
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from integrations.avatar.render_service import create_renderer_server


class FrameProtocolTests(unittest.TestCase):
    def test_native_frames_and_invalid_requests(self):
        calls = []

        def frames(pcm, stream_id, sequence):
            calls.append((pcm, stream_id, sequence))
            return b"\x01\x02\x03", 1, 1, 1

        with create_renderer_server(0, "flashhead_lite", Path("portrait.png"), 8,
                                    lambda *_: None, render_frames=frames) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}/frames"
            try:
                request = Request(url, data=b"\0\0", headers={"X-Stream-Id": "abc123", "X-Stream-Sequence": "0"})
                with urlopen(request, timeout=3) as response:
                    self.assertEqual(response.read(), b"\x01\x02\x03")
                    self.assertEqual(response.headers["X-Frame-Count"], "1")
                    self.assertEqual(response.headers["X-Frame-Width"], "1")
                self.assertEqual(calls, [(b"\0\0", "abc123", 0)])
                for data, headers in ((b"x", {}), (b"xx", {"X-Stream-Id": "bad/id", "X-Stream-Sequence": "0"}),
                                      (b"xx", {"X-Stream-Id": "abc", "X-Stream-Sequence": "-1"})):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(url, data=data, headers=headers), timeout=3)
                    self.assertEqual(error.exception.code, 400)
            finally:
                server.shutdown()
                thread.join()


class SliceBufferTests(unittest.TestCase):
    def test_lite_idle_reserve_counts_both_queues(self):
        from tests import test_cosyvoice  # Adds LiveTalking to the import path.
        from integrations.liveportrait.avatar import BufferedVideoAvatar
        from unittest.mock import MagicMock
        from threading import Event

        avatar = object.__new__(BufferedVideoAvatar)
        avatar.generation = 0
        avatar.silence = object()
        avatar.init_customindex = MagicMock()
        avatar.process_frames = MagicMock()
        avatar.tts = MagicMock()
        avatar.audio_lock = Lock()
        avatar.pending = Queue()
        avatar.output = MagicMock()
        for transport_frames in (0, 1, 2, 5):
            stop = Event()
            avatar.res_frame_queue = Queue(maxsize=8)
            def depth():
                if avatar.output.get_buffer_size.call_count >= 5:
                    stop.set()
                return transport_frames
            avatar.output.get_buffer_size.reset_mock()
            avatar.output.get_buffer_size.side_effect = depth
            avatar.render_with_buffer(stop)
            self.assertEqual(avatar.res_frame_queue.qsize(), max(0, 2-transport_frames))

    def test_slices_keep_sequence_and_reset_on_new_utterance(self):
        from tests import test_cosyvoice  # Adds LiveTalking to the import path.
        import numpy as np
        from integrations.liveportrait.avatar import BufferedVideoAvatar

        avatar = object.__new__(BufferedVideoAvatar)
        avatar.flash_streaming = True
        avatar.flash_stream_id = "initial"
        avatar.flash_sequence = 0
        avatar.generation = 0
        avatar.chunk = 320
        avatar.max_chunks = 4
        avatar.pending = Queue(maxsize=8)
        avatar.audio_lock = Lock()
        avatar.chunks = []
        avatar.wait_for_end = False
        avatar.silence = __import__("avatars.base_avatar", fromlist=["AudioFrameData"]).AudioFrameData(
            np.zeros(320, dtype=np.float32), type=1)
        pcm = np.zeros(320, dtype=np.float32)
        for status in ("start", None, None, None, None, "end", "start", None, None, None, "end"):
            avatar.put_audio_frame(pcm, {"status": status} if status else {})
        slices = [avatar.pending.get_nowait()[1] for _ in range(4)]
        headers = [part[0].userdata for part in slices]
        self.assertEqual([h["_flash_sequence"] for h in headers], [0, 1, 0, 1])
        self.assertEqual(headers[0]["_flash_stream"], headers[1]["_flash_stream"])
        self.assertNotEqual(headers[1]["_flash_stream"], headers[2]["_flash_stream"])
        for turn in ("a", "a", "b"):
            for status in ("start", "end"):
                avatar.put_audio_frame(pcm, {"status":status, "_flash_turn":turn})
        heads = [avatar.pending.get_nowait()[1][0].userdata for _ in range(3)]
        self.assertEqual([h["_flash_sequence"] for h in heads], [0,1,0])
        self.assertEqual(heads[0]["_flash_stream"], heads[1]["_flash_stream"])
        self.assertNotEqual(heads[1]["_flash_stream"], heads[2]["_flash_stream"])

    def test_chat_turn_stays_internal(self):
        import json
        import sys
        from unittest.mock import MagicMock, patch
        from integrations.flashhead.chat import llm_response
        avatar = MagicMock()
        avatar.tts.interrupted_at = 0
        avatar.tts.msgqueue.qsize.return_value = 0
        avatar.quit_event.is_set.return_value = False
        turn = avatar.active_llm_turn = object()
        llm = MagicMock()
        stream = llm._llm_client.return_value.__enter__.return_value.chat.completions.create.return_value
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = "这是一段用来测试的开场白。下面是第二句话。"
        stream.__iter__.return_value = [chunk]
        with patch.dict(sys.modules, {"llm":llm, "cival_e2e_events":MagicMock()}):
            llm_response("test", avatar, {"_llm_turn":turn, "request_id":"abc"})
        segments = [call.args[1] for call in avatar.put_msg_txt.call_args_list]
        self.assertEqual(len(segments), 2)
        self.assertEqual(len({s["_flash_turn"] for s in segments}), 1)
        for s in segments:
            self.assertNotIn("tts_segment_id",s)
            json.dumps(s)
