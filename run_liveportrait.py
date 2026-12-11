"""Start LiveTalking with the local FasterLivePortrait/JoyVASA adapter."""
import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parent

def add_backend(source):
    module_anchor = "    _avatar_modules = {\n"
    startup_anchor = "    if opt.model == 'musetalk':\n"
    if source.count(module_anchor) != 1 or source.count(startup_anchor) != 1:
        raise RuntimeError("Unsupported LiveTalking app.py layout; see README-liveportrait.md")
    source = source.replace(module_anchor, module_anchor + "        'liveportrait': 'liveportrait_avatar',\n")
    return source.replace(
        startup_anchor,
        "    if opt.model == 'liveportrait':\n"
        "        model = load_model(opt)\n"
        "        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id)\n"
        "    el" + startup_anchor.lstrip(),
    )

def launch_arguments(root, tts, tts_server, options):
    return [str(root / "app.py"), *options, "--tts", tts, "--TTS_SERVER", tts_server,
            "--model", "liveportrait", "--fps", "25", "--max_session", "1"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--livetalking", type=Path)
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--worker-port", type=int, default=9871)
    parser.add_argument("--tts", default="edgetts")
    parser.add_argument("--tts-server", "--TTS_SERVER", dest="tts_server", default="http://127.0.0.1:9881")
    parser.add_argument("--check", action="store_true", help="Check source/registration without contacting a worker or loading weights")
    args, options = parser.parse_known_args()
    local = args.local_root.resolve()
    root = (args.livetalking or local / "LiveTalking").resolve(strict=True)
    portrait = (args.portrait or local / "test_assets/video/portrait.png").resolve(strict=True)
    app = root / "app.py"
    source = add_backend(app.read_text(encoding="utf-8-sig"))
    compile(source, str(app), "exec")
    os.environ["LIVEPORTRAIT_IMAGE"] = str(portrait)
    os.environ["LIVEPORTRAIT_WORKER_PORT"] = str(args.worker_port)
    os.chdir(root)
    sys.path.insert(0, str(root))
    if args.tts == "cosyvoice":
        from integrations.cosyvoice.launcher import install_plugin
        install_plugin(root)
    if args.check:
        if args.tts == "cosyvoice":
            from integrations.cosyvoice.adapter import CosyVoiceTTS
            import registry
            assert "cosyvoice" in registry.list_plugins("tts")["tts"]
        print(json.dumps({"model": "liveportrait", "tts": args.tts, "source_check": "ok", "weights_loaded": False}))
        return
    sys.argv = launch_arguments(root, args.tts, args.tts_server, options)
    exec(compile(source, str(app), "exec"), {"__name__": "__main__", "__file__": str(app)})

if __name__ == "__main__":
    main()
