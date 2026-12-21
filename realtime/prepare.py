"""Build a reusable LiveTalking motion cycle without loading both GPU stacks together."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
AVATARS = ROOT / "LiveTalking/data/avatars"


def cache_id(person, portrait, voice):
    digest = sha256(portrait.read_bytes() + voice.read_bytes()).hexdigest()[:16]
    return f"{person}_motion_v1_{digest}"


def prepare(person, portrait, voice):
    name = cache_id(person, portrait, voice)
    destination = AVATARS / name
    if destination.exists():
        return name
    import cv2
    with TemporaryDirectory(dir=AVATARS) as folder:
        source = Path(folder)
        video = source / "neutral.mp4"
        subprocess.run([ROOT / "local_models/envs/fasterliveportrait/python.exe", "-B",
                        "-m", "integrations.liveportrait.worker", "--portrait", portrait,
                        "--renderer", "torch", "--pose-weight", "0.35",
                        "--prepare-motion", voice, video], cwd=ROOT, check=True)
        frames = source / "full_imgs"
        frames.mkdir()
        cap = cv2.VideoCapture(str(video))
        count = 0
        try:
            if abs(cap.get(cv2.CAP_PROP_FPS) - 25) > 0.01:
                raise ValueError("Expected a 25 FPS motion cycle")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if not cv2.imwrite(str(frames / f"{count:08d}.png"), frame):
                    raise IOError("Failed to write motion frame")
                count += 1
        finally:
            cap.release()
        if count < 2:
            raise ValueError("Missing motion frames")
        # Publish only after all masks, coordinates and latents have been built.
        output = source / "prepared"
        subprocess.run([sys.executable, "-B", ROOT / "eval/e2e/prepare_musetalk_avatar_from_w2l_frames.py",
                        "--source-avatar", source.name, "--avatar-id", "prepared",
                        "--output-dir", output], cwd=ROOT, check=True)
        output.rename(destination)
    return name


if __name__ == "__main__":
    import argparse
    from realtime.cli import assets
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("person", choices=["p1", "p2"])
    args = parser.parse_args()
    photo, wav, _ = assets(args.person, "liveportrait")
    print(prepare(args.person, photo, wav))
