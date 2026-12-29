import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from integrations.flashhead.inhale import attach, prepare


class FlashHeadInhaleTests(unittest.TestCase):
    def test_cut_at_output_not_on_natural_end_or_idle(self):
        idle = np.zeros((512, 512, 3), np.uint8)
        speech = idle + 60
        sent = []
        events = []
        avatar = SimpleNamespace(frame_list_cycle=[idle], opt=SimpleNamespace(fps=25),
                                 send_msg=events.append,
                                 output=SimpleNamespace(push_video_frame=lambda *args: sent.append(args)),
                                 speaking=False, generation=0)
        with patch("integrations.flashhead.inhale.load_inhale", return_value=[np.full((704,416,3), 120, np.uint8)]*16):
            motion = attach(avatar, "P1")
        push = avatar.output.push_video_frame
        push(idle)
        avatar.generation += 1
        push(idle)
        avatar.speaking = True
        push(speech)
        avatar.speaking = False
        push(idle)
        self.assertEqual(motion.count, 0)
        avatar.speaking = True
        push(speech)
        avatar.generation += 1
        avatar.speaking = False
        push(idle)
        self.assertEqual(motion.count, 1)
        self.assertIn("interrupt_inhale", events[0])
        self.assertTrue(sent[-1][0][230,260].any())
        self.assertFalse(sent[-1][0][0,-1].any())
        avatar.speaking = True
        push(speech, "event")
        self.assertIs(sent[-1][0], speech)
        self.assertEqual(sent[-1][1], "event")
        self.assertIsNone(motion.clip_index)

    def test_custom_never_uses_demo_face(self):
        with patch("integrations.flashhead.inhale.load_inhale") as load:
            motion, box = prepare("custom", np.zeros((512,512,3), np.uint8), 25)
            load.assert_not_called()
            self.assertFalse(motion.clip)
            self.assertEqual(len(box), 4)
