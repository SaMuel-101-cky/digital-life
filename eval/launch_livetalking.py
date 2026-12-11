"""Launch the locally patched LiveTalking with repository modules on sys.path."""
import argparse
import os
from pathlib import Path
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--livetalking", type=Path, required=True)
    args, options = parser.parse_known_args()
    root = args.livetalking.resolve(strict=True)
    sys.path[:0] = [str(root), str(Path(__file__).resolve().parent.parent)]
    os.chdir(root)
    app = root / "app.py"
    sys.argv = [str(app), *options]
    exec(compile(app.read_text(encoding="utf-8-sig"), str(app), "exec"),
         {"__name__": "__main__", "__file__": str(app)})

if __name__ == "__main__":
    main()
