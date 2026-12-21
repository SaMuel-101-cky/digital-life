import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from realtime.chat import llm_response, segments


class StreamingTests(unittest.TestCase):
    def test_merged_phrases_keep_lists_and_tail(self):
        from realtime.chat import phrases
        text = "这是一个简短的自我介绍。" + "写故事、写邮件、写剧本、" * 5 + "还能编程！"
        parts = list(phrases(iter(text)))
        self.assertEqual(parts, list(phrases([text])))
        self.assertEqual("".join(parts), text)
        self.assertEqual(len(parts), 3)
        self.assertTrue(parts[1].endswith("、"))
        self.assertEqual(list(phrases(["好的。"])), ["好的。"])

    def test_adaptive_playout(self):
        from realtime.playback import Playout
        gate = Playout(900, 25)
        gate.begin(0, 0.16, "one")
        self.assertTrue(gate.waiting(0.33, True, 21, False))
        self.assertFalse(gate.waiting(0.33, True, 40, False))
        self.assertFalse(gate.waiting(0.2, True, 5, True))
        self.assertFalse(gate.waiting(0.91, False, 10, False))
        gate.observe("one")
        gate.observe(None)
        gate.begin(2, 0.3, "one")
        self.assertFalse(gate.waiting(2, True, 2, False))
        gate.observe("one")
        gate.observe(None)
        gate.observe("two")
        self.assertEqual(gate.gaps, [0.04])
        self.assertAlmostEqual(gate.reserve, 0.36)

    def test_stream_policy_and_flow_reset(self):
        from integrations.cosyvoice.server import Engine
        model = MagicMock(sample_rate=24000)
        engine = Engine(model, "voice.wav", "instruct2", "", "instruction")
        engine.configure_stream("steady", 6)
        hook = model.model.flow.decoder.register_forward_pre_hook
        self.assertEqual(hook.call_args.args[0](None, (), {"n_timesteps": 10})[1]["n_timesteps"], 6)
        for _ in range(2):
            model.model.token_hop_len = 100
            list(engine.stream("你好"))
            self.assertEqual(model.model.token_hop_len, 50)
            self.assertEqual(model.model.token_max_hop_len, 50)
        engine.configure_stream("legacy")
        hook.return_value.remove.assert_called_once()

    def test_ras_avoids_recent_repeats(self):
        import torch
        from integrations.cosyvoice.decoder import sample
        scores = torch.tensor([0., 2.])
        self.assertEqual(sample(scores, [], 1, top_k=1), 1)
        self.assertEqual(sample(scores, [1], 1, top_k=1), 0)

    def test_short_opening_batch_and_unpadded_tail(self):
        from threading import Event
        from realtime.playback import Packet, infer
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
        from realtime.muse import windows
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
        from realtime.playback import stride_for
        self.assertEqual([stride_for(t, 4, 25) for t in (0.1, 0.24, 0.4, 2)], [1, 2, 3, 6])

    def test_stale_audio_discards_matching_video(self):
        from queue import Queue
        from realtime.playback import take_current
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
        from realtime.playback import schedule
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
