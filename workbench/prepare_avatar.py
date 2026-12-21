"""Prepare a temporary avatar using LiveTalking's native generators."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("wav2lip", "musetalk"))
    parser.add_argument("portrait", type=Path)
    parser.add_argument("avatar")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    if args.model == "wav2lip":
        from avatars.wav2lip.genavatar import generate_avatar
        generate_avatar(str(args.portrait), args.avatar, img_size=256)
    else:
        from avatars.musetalk.genavatar import generate_avatar
        generate_avatar(str(args.portrait), args.avatar)


if __name__ == "__main__":
    main()
