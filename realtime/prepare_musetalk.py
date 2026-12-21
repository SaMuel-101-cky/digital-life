"""Build LiveTalking assets directly from MuseTalk's bundled 25 fps clips."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "local_models/repos/avatar_animation/MuseTalk/data"
AVATARS = ROOT / "LiveTalking/data/avatars"
CLIPS = ("yongen", "sun")


def assets(name, check=False):
    if name not in CLIPS:
        raise ValueError(name)
    video = (DATA / "video" / f"{name}.mp4").resolve(strict=True)
    audio = (DATA / "audio" / f"{name}.wav").resolve(strict=True)
    avatar = f"musetalk_{name}_v1"
    target = AVATARS / avatar
    if not check and not target.exists():
        with TemporaryDirectory(dir=AVATARS) as tmp:
            folder = Path(tmp)
            images = folder / "full_imgs"
            images.mkdir()
            ffmpeg = ROOT / "local_models/envs/ffmpeg/Library/bin/ffmpeg.exe"
            subprocess.run([ffmpeg, "-v", "error", "-i", video, "-an", "-vf", "fps=25",
                            "-start_number", "0", images / "%08d.png"], check=True)
            output = folder / "cache"
            subprocess.run([sys.executable, "-B", ROOT / "eval/e2e/prepare_musetalk_avatar_from_w2l_frames.py",
                            "--source-avatar", folder.name, "--avatar-id", avatar,
                            "--output-dir", output], cwd=ROOT, check=True)
            # Limit the voice prompt to the first eight seconds, never play the source soundtrack.
            subprocess.run([ffmpeg, "-v", "error", "-i", audio, "-t", "8", "-ac", "1",
                            "-ar", "16000", "-c:a", "pcm_s16le", output / "voice.wav"], check=True)
            output.rename(target)
    for item in ("coords.pkl", "mask_coords.pkl", "latents.pt", "mask/00000000.png",
                 "full_imgs/00000000.png", "voice.wav"):
        (target / item).resolve(strict=True)
    return video, target / "voice.wav", avatar


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=CLIPS)
    print(assets(parser.parse_args().clip))
