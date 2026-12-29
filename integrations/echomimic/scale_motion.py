"""Scale displacement in a short, fixed-camera EchoMimic take relative to its first frame.

Run with the LiveTalking environment. Coordinates are in original video pixels.
The output contains video only. Use a take whose first frame is the resting pose.
"""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def scale_motion(frames, strength, eyes=None):
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")
    anchor = frames[0]
    h, w = anchor.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    keep = np.zeros((h, w), np.float32)
    if eyes:
        left, top, right, bottom = eyes
        keep[top:bottom, left:right] = 1
        keep = cv2.GaussianBlur(keep, (0, 0), max(1, (bottom-top)/6))
    gray = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for frame in frames:
        if strength == 1 or frame is anchor:
            yield frame
            continue
        if strength == 0:
            yield anchor
            continue
        # At rest pixel p the source feature is at p + flow(p). Sample closer
        # to that location to cancel a fraction of its motion, without dissolves.
        flow = estimator.calc(gray, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        smooth = cv2.GaussianBlur(flow, (0, 0), 2.0)
        # Preserve eyelid deformation while still stabilizing head translation.
        if eyes:
            broad = cv2.GaussianBlur(flow, (0, 0), 14.0)
            smooth += (broad - smooth) * keep[..., None]
        dx, dy = cv2.split(smooth * (1 - strength))
        yield cv2.remap(frame, x + dx, y + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strength", type=float, required=True)
    parser.add_argument("--eyes", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--length", type=int, default=19)
    parser.add_argument("--ffmpeg", type=Path, default=ROOT/"local_models/envs/ffmpeg/Library/bin/ffmpeg.exe")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve() or not 0 <= args.strength <= 1:
        parser.error("Use a different output file and strength between 0 and 1")
    video = cv2.VideoCapture(str(args.source))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not 0 < fps or args.start < 0 or not 5 <= args.length <= 2 * fps:
        parser.error("Expected a readable clip and a selection of 5 frames to 2 seconds")
    frames = []
    for i in range(args.start + args.length):
        ok, frame = video.read()
        if not ok:
            parser.error("Selection exceeds input duration")
        if i == 0 or i >= args.start:
            frames.append(frame)
    video.release()
    h, w = frames[0].shape[:2]
    result = scale_motion(frames, args.strength, args.eyes)
    if args.start:
        next(result)
    subprocess.run([str(args.ffmpeg), "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-crf", "13", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(args.output)],
                   input=b"".join(frame.tobytes() for frame in result), check=True)


if __name__ == "__main__":
    main()
