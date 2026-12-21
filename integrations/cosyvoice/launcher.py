"""Guarded runtime registration against the project's pinned LiveTalking."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]


def enable_cosyvoice(source):
    old = "            # 'cosyvoice': 'tts.cosyvoice',"
    new = "            'cosyvoice': 'integrations.cosyvoice.adapter',"
    if source.count(new) == 1:
        return source
    if source.count(old) != 1:
        raise RuntimeError("Unsupported LiveTalking BaseAvatar layout; expected the pinned 2aa3ca1 baseline")
    return source.replace(old, new)


def install_plugin(root, *, realtime=False):
    path = root / "avatars" / "base_avatar.py"
    source = enable_cosyvoice(path.read_text(encoding="utf-8-sig"))
    if realtime:
        from realtime.chat import guard_playback
        source = guard_playback(source)
    sys.path.insert(0, str(root))
    import avatars
    name = "avatars.base_avatar"
    if name in sys.modules:
        raise RuntimeError("Install CosyVoice before importing LiveTalking app/BaseAvatar")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    avatars.base_avatar = module
    if realtime:
        from realtime.playback import render
        module.BaseAvatar.render = render
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--livetalking", type=Path)
    parser.add_argument("--tts-server", default="http://127.0.0.1:9881")
    parser.add_argument("--check", action="store_true", help="Check registration without loading avatar weights")
    args, options = parser.parse_known_args()
    root = (args.livetalking or args.local_root / "LiveTalking").resolve(strict=True)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    os.chdir(root)
    install_plugin(root)
    if args.check:
        from integrations.cosyvoice.adapter import CosyVoiceTTS
        import registry
        assert "cosyvoice" in registry.list_plugins("tts")["tts"]
        print("CosyVoice plugin registration OK; upstream files unchanged")
        return
    model_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    model_parser.add_argument("--model")
    if model_parser.parse_known_args(options)[0].model == "wav2lip":
        # The upstream warmup feeds precomputed tensors, skipping librosa's
        # lazy imports and JIT work until the first WebRTC render thread.
        from time import perf_counter
        import numpy as np
        from avatars.wav2lip import audio
        start = perf_counter()
        audio.melspectrogram(np.zeros(8960, dtype=np.float32))
        print(f"Wav2Lip mel warmup: {perf_counter()-start:.3f}s", flush=True)
    app = root / "app.py"
    sys.argv = [str(app), *options, "--tts", "cosyvoice", "--TTS_SERVER", args.tts_server]
    # Run the upstream __main__ path, including dotenv and multiprocessing setup.
    exec(compile(app.read_text(encoding="utf-8-sig"), str(app), "exec"),
         {"__name__": "__main__", "__file__": str(app)})


if __name__ == "__main__":
    main()
