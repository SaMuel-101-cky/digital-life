import unittest
from importlib.util import find_spec
from unittest.mock import patch

from realtime.interrupt_motion import InterruptMotion


class InterruptTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("cv2"), "requires LiveTalking environment")
    def test_clip_once_and_preempt(self):
        import numpy as np
        motion = InterruptMotion(25)
        idle = np.zeros((8, 8, 3), dtype=np.uint8)
        speech = idle + 50
        motion.clip = [idle + 100 for _ in range(9)]
        motion.apply(speech, None, True, 0)
        values = [motion.apply(idle, None, False, i+1)[0, 0, 0] for i in range(10)]
        self.assertEqual(values, [67, 83, 100, 100, 100, 100, 75, 50, 25, 0])
        self.assertEqual(motion.count, 1)
        motion.apply(speech, None, True, 10)
        motion.apply(idle, None, False, 11)
        self.assertIs(motion.apply(speech, None, True, 11), speech)
        self.assertIs(motion.apply(idle, None, False, 11), idle)

    def test_idle_and_normal_end_do_not_trigger(self):
        motion = InterruptMotion(25)
        frame = object()
        for speaking, cut in [(False, 1), (True, 1), (False, 1), (False, 2), (True, 3)]:
            self.assertIs(motion.apply(frame, None, speaking, cut), frame)
        self.assertEqual(motion.count, 0)

    def test_cut_once_and_settle(self):
        motion = InterruptMotion(25)
        with patch("realtime.interrupt_motion.InterruptMotion._inhale",
                   side_effect=lambda frame, box, amount: amount):
            from types import SimpleNamespace
            speech = SimpleNamespace(shape=(1,))
            idle = SimpleNamespace(shape=(2,))
            motion.apply(speech, (), True, 0)
            values = [motion.apply(idle, (), False, i+1) for i in range(14)]
            self.assertEqual(motion.count, 1)
            self.assertEqual(values[4], 1)
            self.assertEqual(values[:5], sorted(values[:5]))
            self.assertEqual(values[4:-1], sorted(values[4:-1], reverse=True))
            self.assertIs(values[-1], idle)

    def test_new_speech_uses_current_frame(self):
        from types import SimpleNamespace
        motion = InterruptMotion(25)
        motion.apply(SimpleNamespace(shape=(1,)), None, True, 0)
        for _ in range(5):
            motion.apply(SimpleNamespace(shape=(2,)), None, False, 1)
        self.assertEqual(motion.lift, 1)
        for _ in range(4):
            frame = object()
            self.assertIs(motion.apply(frame, None, True, 1), frame)
        self.assertEqual(motion.lift, 0)

    def test_disabled(self):
        motion = InterruptMotion(25, 0)
        motion.apply(object(), None, True, 0)
        motion.apply(object(), None, False, 1)
        self.assertEqual(motion.count, 0)
