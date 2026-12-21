"""Map video frame times onto LiveTalking's 25 Hz playback clock."""

import math


def frame_indices(frame_count, source_fps, output_count):
    if frame_count < 1 or not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Invalid rendered video timing")
    for index in range(output_count):
        yield min(int(index * source_fps / 25), frame_count - 1)
