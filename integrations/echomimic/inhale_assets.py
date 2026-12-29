"""Verify installed demo clips or rebuild them from local EchoMimic takes."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

import cv2
import numpy as np

from integrations.echomimic.scale_motion import scale_motion
from integrations.flashhead.inhale import PACKS
from realtime.action_lib import INHALE_NAME, load_inhale

ROOT = Path(__file__).resolve().parents[2]
# Reference encodes, not a requirement for alternate encoders or user assets.
TAKES = {
    "P1": ("p1/48.mp4", 16, "32a9fc08d18847faf6b6433a9f7c7499d972973a13ac28a86aaafa6f8417aefc"),
    "P2": ("43.mp4", 19, "763bcd7433fcc0ba324505a527ad21033ed9aaf127bc7de6834a2c77279c61a6"),
}


def process(person, frames):
    y, x = np.indices(frames[0].shape[:2], dtype=np.float32)
    if person == "P1":
        chest = np.exp(-((y-353)/76)**2 - ((x-210)/192)**4)
        scaled = scale_motion([frames[0], *frames[9:25]], 0.45, (154, 153, 276, 192))
        next(scaled)
        for i, frame in enumerate(scaled):
            lift = 1.4 * np.sin(np.pi*i/15)**2
            yield cv2.remap(frame, x, (y+lift*chest).astype(np.float32), cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    else:
        indices = (23,23,24,24,25,25,26,27,28,29,30,31,32,25,24,23,21,18,13)
        for i, idx in enumerate(indices):
            def pulse(start):
                t = min((i-start)/(8-start), (18-i)/10)
                return 0.5 - 0.5*np.cos(np.pi*max(0,t))

            chest = np.exp(-((y-378)/88)**2 - ((x-208)/200)**4) * pulse(0)
            jaw = np.exp(-((x-210)/26)**4 - ((y-257)/16)**2) * pulse(1)
            sy = y + 5.4*chest - 1.9*jaw*np.tanh((y-257)/4)
            sx = x - 0.012*(x-208)*chest
            yield cv2.remap(frames[idx], sx.astype(np.float32), sy.astype(np.float32),
                            cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def build(person, destination):
    source = ROOT / "outputs/inhale" / TAKES[person][0]
    video = cv2.VideoCapture(str(source))
    shape = PACKS[person][1]
    frames = []
    try:
        for _ in range(33 if person == "P2" else 25):
            ok, frame = video.read()
            if not ok or frame.shape != shape or abs(video.get(cv2.CAP_PROP_FPS)-25) > 0.1:
                raise ValueError(f"Missing or incompatible take: {source}")
            frames.append(frame)
    finally:
        video.release()
    destination.mkdir(parents=True, exist_ok=True)
    ffmpeg = ROOT / "local_models/envs/ffmpeg/Library/bin/ffmpeg.exe"
    subprocess.run([str(ffmpeg), "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{shape[1]}x{shape[0]}", "-r", "25", "-i", "-", "-c:v", "libx264",
                    "-crf", "13", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(destination / INHALE_NAME)],
                   input=b"".join(f.tobytes() for f in process(person, frames)), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", choices=TAKES)
    parser.add_argument("--root", type=Path, default=ROOT / "LiveTalking/data/avatars")
    args = parser.parse_args()
    failed = False
    for person in ([args.build] if args.build else TAKES):
        avatar, shape, _ = PACKS[person]
        folder = args.root / avatar
        if args.build:
            build(person, folder)
        frames = load_inhale(folder, 25, shape)
        digest = sha256((folder / INHALE_NAME).read_bytes()).hexdigest() if frames else None
        match = len(frames) == TAKES[person][1] and digest == TAKES[person][2]
        print(person, folder / INHALE_NAME, len(frames), digest, "OK" if match else "MISMATCH")
        failed |= not match
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
