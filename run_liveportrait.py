"""Start a compatible LiveTalking checkout with the local Avatar adapter."""

import argparse
import os
from pathlib import Path
import sys


def add_backend(source):
    module_anchor = "    _avatar_modules = {\n"
    startup_anchor = "    if opt.model == 'musetalk':\n"
    if source.count(module_anchor) != 1 or source.count(startup_anchor) != 1:
        raise RuntimeError("Unsupported LiveTalking app.py layout; see README-liveportrait.md")
    source = source.replace(
        module_anchor,
        module_anchor + "        'liveportrait': 'liveportrait_avatar',\n",
    )
    return source.replace(
        startup_anchor,
        "    if opt.model == 'liveportrait':\n"
        "        model = load_model(opt)\n"
        "        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id)\n"
        "    el" + startup_anchor.lstrip(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--livetalking", type=Path, required=True)
    parser.add_argument("--portrait", type=Path, required=True)
    parser.add_argument("--worker-port", type=int, default=9871)
    args, options = parser.parse_known_args()
    root = args.livetalking.resolve(strict=True)
    app = root / "app.py"
    source = add_backend(app.read_text(encoding="utf-8-sig"))
    os.environ["LIVEPORTRAIT_IMAGE"] = str(args.portrait.resolve(strict=True))
    os.environ["LIVEPORTRAIT_WORKER_PORT"] = str(args.worker_port)
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.argv = [str(app), *options, "--model", "liveportrait", "--fps", "25"]
    exec(compile(source, str(app), "exec"), {"__name__": "__main__", "__file__": str(app)})


if __name__ == "__main__":
    main()
