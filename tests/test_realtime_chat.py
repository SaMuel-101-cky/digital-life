import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from realtime_chat import llm_response, segments


class StreamingTests(unittest.TestCase):
    def test_short_opening_batch_and_unpadded_tail(self):
        from threading import Event
        from realtime_playback import Packet, infer
        import numpy as np
        model = MagicMock()
        model.predict.side_effect = lambda chunks, positions, index: positions
        avatar = SimpleNamespace(batch_size=4, opt=SimpleNamespace(fps=25),
                                 asr=SimpleNamespace(stride_left_size=10),
                                 _muse=model, _inferred=0, _inference_seconds=0)
        packets = [Packet([SimpleNamespace(userdata={"status": "start" if i == 0 else ""})],
                          i, lambda x: False) for i in range(7)]
        infer(avatar, [np.zeros(320)], 0, packets, Event())
        self.assertEqual([c.args[1] for c in model.predict.call_args_list], [[0, 1], [2, 3, 4, 5], [6]])
        self.assertEqual([p.prediction for p in packets], list(range(7)))

    def test_whisper_windows_match_livetalking(self):
        import torch
        from realtime_muse import windows
        states = torch.arange(30 * 5 * 3).reshape(30, 5, 3)
        result = windows(states, 9, 10)
        for i, frame in enumerate(result):
            expected = torch.stack([states[min(j, 29)] for j in range(6 + 2*i, 16 + 2*i)])
            self.assertTrue(torch.equal(frame, expected.reshape(50, 3)))

    def test_cached_voice_resets_hop_after_warmup(self):
        from integrations.cosyvoice.server import Engine
        model = MagicMock(sample_rate=24000)
        model.model.token_hop_len = 25
        observed = []
        def synthesis(*args, **kwargs):
            observed.append(model.model.token_hop_len)
            model.model.token_hop_len = 100
            yield from ()
        model.inference_instruct2.side_effect = synthesis
        engine = Engine(model, "voice.wav", "instruct2", "", "instruction")
        engine.cache_voice()
        for text in ("warmup", "first", "second"):
            list(engine.stream(text))
        self.assertEqual(observed, [25, 25, 25])

    def test_gpu_stride_respects_frame_budget(self):
        from realtime_playback import stride_for
        self.assertEqual([stride_for(t, 4, 25) for t in (0.1, 0.24, 0.4, 2)], [1, 2, 3, 6])

    def test_stale_audio_discards_matching_video(self):
        from queue import Queue
        from realtime_playback import take_current
        output = Queue()
        old = SimpleNamespace(userdata=1)
        new = SimpleNamespace(userdata=2)
        output.put(("old", [new, old], 1))
        output.put(("new", [new, new], 2))
        self.assertEqual(take_current(output, lambda stamp: stamp < 2)[0], "new")
        self.assertIsNone(take_current(output, lambda stamp: False))

    def test_pcm_pairs_do_not_wait_for_gpu(self):
        from queue import Queue
        from threading import Event
        import numpy as np
        from realtime_playback import schedule
        stop = Event()
        asr = SimpleNamespace(queue=Queue(), stride_left_size=10, stride_right_size=10)
        avatar = SimpleNamespace(asr=asr, chunk=320, batch_size=4,
                                 tts=SimpleNamespace(stale=lambda _: False))
        for i in range(5):
            asr.queue.put(SimpleNamespace(data=np.full(320, i), userdata={}))
        jobs = MagicMock()
        def submit(*args):
            packets = args[-2]
            self.assertEqual([p.index for p in packets], [7, 8, 9])
            self.assertIsNone(packets[0].prediction)
            self.assertEqual([f.data[0] for p in packets for f in p.pair], [0, 1, 2, 3, 4, 0])
            stop.set()
            return MagicMock()
        jobs.submit.side_effect = submit
        with patch.dict("sys.modules", {"avatars.base_avatar": SimpleNamespace(AudioFrameData=SimpleNamespace)}):
            schedule(avatar, Queue(), stop, [7], jobs)
        jobs.submit.assert_called_once()

    def test_first_phrase_before_next_token(self):
        def tokens():
            yield "很高兴认识你，"
            raise AssertionError("waited for more tokens")
        self.assertEqual(next(segments(tokens())), "很高兴认识你，")

    def test_decimal_and_tail(self):
        self.assertEqual(list(segments(["价格是3.", "14元。还有", "问题吗"])),
                         ["价格是3.14元。", "还有问题吗"])

    def test_unpunctuated(self):
        self.assertEqual(list(segments(["好" * 20])), ["好" * 14, "好" * 6])

    def test_interrupted_stream_cannot_enqueue_old_tail(self):
        avatar = MagicMock()
        avatar.quit_event = None
        avatar.tts.msgqueue.qsize.return_value = 0
        avatar.tts.interrupted_at = 0
        stream = MagicMock()
        def chunks():
            for text in ["你好。", "被打断的后半句"]:
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])
                avatar.tts.interrupted_at = float("inf")
        stream.__iter__.side_effect = chunks
        api = MagicMock()
        api._llm_client.return_value.__enter__.return_value.chat.completions.create.return_value = stream
        with patch.dict("sys.modules", {"llm": api, "cival_e2e_events": MagicMock()}):
            llm_response("test", avatar)
        avatar.put_msg_txt.assert_called_once()
        self.assertEqual(avatar.put_msg_txt.call_args.args[0], "你好。")
        stream.close.assert_called_once()

    def test_cache_uses_instruction(self):
        from integrations.cosyvoice.server import Engine
        model = MagicMock()
        engine = Engine(model, "voice.wav", "instruct2", "", "instruction")
        engine.cache_voice()
        model.add_zero_shot_spk.assert_called_once_with("instruction", "voice.wav", "chat_reference")
        self.assertEqual(engine.speaker_options, {"zero_shot_spk_id": "chat_reference"})
