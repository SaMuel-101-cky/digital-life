import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("cv2"), "requires LiveTalking environment")
class ScaleMotionTests(unittest.TestCase):
    def test_background_stays_on_current_frame_even_during_fades(self):
        import numpy as np
        from realtime.interrupt_motion import InterruptMotion
        motion = InterruptMotion(25)
        idle = np.zeros((300, 220, 3), np.uint8)
        motion.clip = [idle+220 for _ in range(16)]
        box = (60, 48, 160, 176)
        motion.apply(idle+120, box, True, 0)
        for i in range(16):
            result = motion.apply(idle+i, box, False, 1)
            self.assertTrue((result[:48] == i).all())
            self.assertTrue((result[:176, 165:] == i).all())
            self.assertTrue((result[285:] == i).all())
            self.assertGreater(result[110, 110, 0], i)

    def test_small_pose_change_keeps_the_torso_fixed(self):
        import cv2
        import numpy as np
        from realtime.interrupt_motion import InterruptMotion
        ref = np.random.default_rng(12).integers(0, 256, (300, 220, 3), dtype=np.uint8)
        target = np.roll(ref, 4, axis=1)
        maps = InterruptMotion._align_head(ref, target, (60, 48, 160, 176))
        self.assertIsNotNone(maps)
        aligned = cv2.remap(ref, *maps, cv2.INTER_LINEAR)
        self.assertLess(cv2.absdiff(aligned, target[:len(aligned)])[50:120, 65:150].mean(), 3)
        self.assertLess(len(aligned), 220)

    def test_displacement_and_limits(self):
        import cv2
        import numpy as np
        from integrations.echomimic.scale_motion import scale_motion

        texture = np.random.default_rng(9).integers(0, 256, (128, 160, 3), dtype=np.uint8)
        shifted = np.roll(texture, 6, axis=1)
        frames = [texture, shifted]
        self.assertIs(list(scale_motion(frames, 0))[1], texture)
        self.assertIs(list(scale_motion(frames, 1))[1], shifted)
        reduced = list(scale_motion(frames, 0.5))[1]
        crop = reduced[32:96, 32:128]
        score = cv2.matchTemplate(texture, crop, cv2.TM_CCOEFF_NORMED)
        self.assertEqual(cv2.minMaxLoc(score)[3], (29, 32))
        with self.assertRaises(ValueError):
            list(scale_motion(frames, 1.5))
