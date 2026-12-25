"""Start LiveTalking with a local segmented video worker."""
import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORKER_PORTS = {
    "liveportrait": 9871,
    "echomimic_v2": 9872,
    "flashhead_lite": 9873,
    "flashhead_pro": 9874,
    "ditto": 9875,
}

def add_backend(source, model="liveportrait"):
    module_anchor = "    _avatar_modules = {\n"
    startup_anchor = "    if opt.model == 'musetalk':\n"
    if source.count(module_anchor) != 1 or source.count(startup_anchor) != 1:
        raise RuntimeError("Unsupported LiveTalking app.py layout; see docs/liveportrait.md")
    source = source.replace(module_anchor, module_anchor + f"        {model!r}: 'integrations.liveportrait.avatar',\n")
    return source.replace(
        startup_anchor,
        f"    if opt.model == {model!r}:\n"
        "        model = load_model(opt)\n"
        "        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id)\n"
        "    el" + startup_anchor.lstrip(),
    )

def launch_arguments(root, tts, tts_server, options, model="liveportrait"):
    return [str(root / "app.py"), *options, "--tts", tts, "--TTS_SERVER", tts_server,
            "--model", model, "--fps", "25", "--max_session", "1"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--livetalking", type=Path)
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--model", choices=tuple(DEFAULT_WORKER_PORTS), default="liveportrait")
    parser.add_argument("--worker-port", type=int)
    parser.add_argument("--tts", default="edgetts")
    parser.add_argument("--tts-server", "--TTS_SERVER", dest="tts_server", default="http://127.0.0.1:9881")
    parser.add_argument("--check", action="store_true", help="Check source/registration without contacting a worker or loading weights")
    parser.add_argument("--smooth-chat", action="store_true", help="Merge natural phrases for FlashHead streaming")
    args, options = parser.parse_known_args()
    local = args.local_root.resolve()
    root = (args.livetalking or local / "LiveTalking").resolve(strict=True)
    portrait = (args.portrait or local / "test_assets/video/portrait.png").resolve(strict=True)
    app = root / "app.py"
    source = add_backend(app.read_text(encoding="utf-8-sig"), args.model)
    compile(source, str(app), "exec")
    os.environ["AVATAR_WORKER_PORTRAIT"] = str(portrait)
    os.environ["AVATAR_WORKER_MODEL"] = args.model
    os.environ["AVATAR_WORKER_PORT"] = str(args.worker_port or DEFAULT_WORKER_PORTS[args.model])
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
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
        import integrations.liveportrait.avatar
        import registry
        assert args.model in registry.list_plugins("avatar")["avatar"]
        print(json.dumps({"model": args.model, "tts": args.tts, "source_check": "ok", "weights_loaded": False}))
        return
    sys.argv = launch_arguments(root, args.tts, args.tts_server, options, args.model)
    namespace = {"__name__": "__main__", "__file__": str(app)}
    if args.smooth_chat or (args.model == "flashhead_lite" and os.getenv("CIVAL_FLASH_PLAYBACK_BUFFER") == "1"):
        if args.model != "flashhead_lite" or args.tts != "cosyvoice":
            parser.error("--smooth-chat requires FlashHead Lite and CosyVoice")
        from integrations.flashhead.chat import llm_response
        import openai  # Load SDK before the first chat request.
        os.environ["CIVAL_FLASH_PLAYBACK_BUFFER"] = "1"
        if source.count("from llm import llm_response\n") != 1:
            raise RuntimeError("Cannot install Lite streaming chat with this LiveTalking version")
        source = source.replace("from llm import llm_response\n", "", 1)
        print("FlashHead Lite: continuous turn playback enabled", flush=True)
        namespace["llm_response"] = llm_response
    exec(compile(source, str(app), "exec"), namespace)

if __name__ == "__main__":
    main()
