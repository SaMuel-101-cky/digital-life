import unittest

from integrations.liveportrait.timing import frame_indices


class TimingTest(unittest.TestCase):
    def test_30_fps_video_maps_to_25_fps_audio_clock(self):
        self.assertEqual(list(frame_indices(30, 30, 5)), [0, 1, 2, 3, 4])
        self.assertEqual(list(frame_indices(30, 30, 25))[-1], 28)

    def test_short_video_holds_last_frame(self):
        self.assertEqual(list(frame_indices(2, 25, 4)), [0, 1, 1, 1])

    def test_empty_video_is_rejected(self):
        with self.assertRaises(ValueError):
            list(frame_indices(0, 25, 4))


if __name__ == "__main__":
    unittest.main()
