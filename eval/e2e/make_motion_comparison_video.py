"""Create a four-panel comparison from the motion experiment clips."""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    names = ["baseline", "eyes_locked", "lips_1_8", "adjusted"]
    labels = ["Baseline", "Eye lock", "Lip gain 1.8", "Eye + lip + pose"]
    videos = [cv2.VideoCapture(str(args.folder / (name + ".mp4"))) for name in names]
    if not all(v.isOpened() for v in videos):
        raise RuntimeError("Could not open all comparison clips")
    fps = videos[0].get(cv2.CAP_PROP_FPS)
    width, height, header = 320, 536, 32
    command = [args.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{width * 2}x{(height + header) * 2}",
               "-r", str(fps), "-i", "-", "-i", str(args.folder / "speech.wav"),
               "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
               "-movflags", "+faststart", str(args.output)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        while True:
            frames = [v.read() for v in videos]
            if not all(ok for ok, _ in frames):
                break
            panels = []
            for (_, frame), label in zip(frames, labels):
                panel = np.zeros((height + header, width, 3), dtype=np.uint8)
                panel[header:] = cv2.resize(frame, (width, height))
                cv2.putText(panel, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                            0.57, (235, 235, 235), 1, cv2.LINE_AA)
                panels.append(panel)
            grid = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
            process.stdin.write(grid.tobytes())
    finally:
        for video in videos:
            video.release()
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
