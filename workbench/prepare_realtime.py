"""Prepare and reuse the branch's official sun animation cache."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("worktree", type=Path)
    p.add_argument("ffmpeg", type=Path)
    p.add_argument("--portrait", type=Path)
    p.add_argument("--voice", type=Path)
    p.add_argument("--avatar", default="musetalk_sun_v1")
    a = p.parse_args()
    avatars = ROOT / "LiveTalking/data/avatars"
    if Path(a.avatar).name != a.avatar or a.avatar in (".", ".."):
        p.error("Invalid avatar identifier")
    if bool(a.portrait) != bool(a.voice):
        p.error("A custom portrait requires reference audio")
    target = avatars / a.avatar
    assets = ROOT / "local_models/repos/avatar_animation/MuseTalk/data"
    with TemporaryDirectory(prefix="sun_experiment_", dir=avatars) as tmp:
        stage = Path(tmp)
        if not target.exists():
            frames = stage / "full_imgs"
            frames.mkdir()
            video = assets/"video/sun.mp4"
            if a.portrait:
                video = stage / "neutral.mp4"
                lp_python = ROOT / "local_models/envs/fasterliveportrait/python.exe"
                if not lp_python.is_file():
                    lp_python = ROOT / "local_models/envs/liveportrait/python.exe"
                subprocess.run([str(lp_python), "-B",
                                "-m", "integrations.liveportrait.worker", "--local-root", str(ROOT),
                                "--portrait", str(a.portrait), "--renderer", "torch", "--eye-lock",
                                "--pose-weight", ".35", "--prepare-motion", str(a.voice), str(video)], cwd=a.worktree, check=True)
            subprocess.run([str(a.ffmpeg), "-v", "error", "-i", str(video),
                            "-an", "-vf", "fps=25", "-start_number", "0", str(frames/"%08d.png")], check=True)
            subprocess.run([sys.executable, "-B", str(a.worktree/"eval/e2e/prepare_musetalk_avatar_from_w2l_frames.py"),
                            "--local-root", str(ROOT), "--source-avatar", stage.name,
                            "--avatar-id", target.name, "--output-dir", str(stage/"cache")], check=True)
            source_voice = a.voice or assets/"audio/sun.wav"
            subprocess.run([str(a.ffmpeg), "-v", "error", "-i", str(source_voice),
                            *(["-t", "8"] if not a.voice else []), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                            str(stage/"cache/voice.wav")], check=True)
            (stage/"cache").rename(target)
    for name in ("coords.pkl", "mask_coords.pkl", "latents.pt", "full_imgs/00000000.png",
                 "mask/00000000.png", "voice.wav"):
        (target/name).resolve(strict=True)


if __name__ == "__main__":
    main()
