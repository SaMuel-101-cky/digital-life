"""Local LiveTalking preview. Run with local_models/envs/livetalking/python.exe."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from dotenv import load_dotenv
from realtime import prepare_musetalk

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "LiveTalking"
PACK = ROOT / "test_assets/video/man_and_woman"


def assets(person, model, check=False, avatar_override=None):
    if model == "echomimic":
        from realtime.action_lib import MANIFEST_NAME, load_manifest_for_avatar
        avatar = avatar_override or f"echomimic_{person}_v1"
        folder = LIVE / "data/avatars" / avatar
        for name in ("latents.pt", "coords.pkl", "mask_coords.pkl", "mask/00000000.png",
                     "full_imgs/00000000.png", "voice.wav", MANIFEST_NAME):
            (folder / name).resolve(strict=True)
        manifest = load_manifest_for_avatar(folder)
        assert manifest is not None
        print(f"EchoMimic action-lib {avatar} ({len(manifest.clips)} clips, {manifest.total_frames} frames)", flush=True)
        return folder / "full_imgs/00000000.png", folder / "voice.wav", avatar
    if person in prepare_musetalk.CLIPS:
        if model != "musetalk":
            raise ValueError("Official videos require musetalk")
        video, voice, avatar = prepare_musetalk.assets(person, check=check)
        print("MuseTalk", avatar, video.name, voice.name, flush=True)
        return video, voice, avatar
    label = "man" if person == "p1" else "woman"
    photo = PACK / f"{label}.png"
    wav, = PACK.glob(f"{person.upper()}_{label}_reference_*.wav")
    cache = ROOT / "local_models/tmp/chat" / person
    cache.mkdir(parents=True, exist_ok=True)
    # Some Windows OpenCV builds cannot read the original Unicode paths.
    portrait = cache / "portrait.png"
    voice = cache / "voice.wav"
    shutil.copyfile(photo, portrait)
    shutil.copyfile(wav, voice)
    avatar = person + "_musetalk" if model == "musetalk" else "liveportrait"
    if model == "musetalk":
        folder = LIVE / "data/avatars" / avatar
        for name in ("latents.pt", "coords.pkl", "mask_coords.pkl", "mask/00000000.png"):
            (folder / name).resolve(strict=True)
        if (folder / "full_imgs/00000000.png").read_bytes() != photo.read_bytes():
            raise ValueError(f"Stale avatar: {avatar}")
    print(model, avatar, photo.name, wav.name, flush=True)
    return portrait, voice, avatar


def configure_llm():
    for name in ("eval/e2e/.env", "eval/.env"):
        load_dotenv(ROOT / name, encoding="utf-8-sig")
    key, url, model = (os.getenv("E2E_" + k) for k in ("API_KEY", "BASE_URL", "MODEL"))
    if not all((key, url, model)):
        raise SystemExit("Configure E2E_API_KEY, E2E_BASE_URL and E2E_MODEL in eval/e2e/.env")
    os.environ.update({"aliyun-apikey": key, "base-url": url})
    return model


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start(stack, env, module, port, *args):
    python = ROOT / "local_models/envs" / env / "python.exe"
    child_env = {k: v for k, v in os.environ.items() if "API_KEY" not in k and k != "aliyun-apikey"}
    proc = subprocess.Popen([python, "-B", "-m", module, "--port", str(port), *args],
                            cwd=ROOT, env=child_env)
    stack.callback(stop, proc)
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{module} exited with {proc.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["musetalk", "liveportrait", "realtime", "echomimic"])
    parser.add_argument("--events", type=Path, help="Use the same directory as E2E client --out")
    parser.add_argument("person", choices=["p1", "p2", *prepare_musetalk.CLIPS])
    parser.add_argument("--avatar", help="Override avatar ID (used with echomimic multi-action packs)")
    parser.add_argument("--optimized", action="store_true",
                        help="Use streaming scheduling and GPU batches with MuseTalk alone")
    parser.add_argument("--check", action="store_true", help="Validate assets and app without inference or API calls")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--chunk-policy", choices=("legacy", "fixed", "balanced", "steady"),
                        help="CosyVoice2 chunk size in tokens: 25/50/100, 25, 25/50, or 50")
    parser.add_argument("--flow-steps", type=int, choices=(5, 6, 8, 10))
    parser.add_argument("--buffer-ms", type=int, help="Max adaptive audio startup hold (0-2000)")
    parser.add_argument("--merge-phrases", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--token-graph", action=argparse.BooleanOptionalAction, default=None,
                        help="Capture CosyVoice2 speech token decoding on CUDA")
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=False,
                        help="Capture fixed MuseTalk batches during realtime startup")
    args = parser.parse_args()
    lp = args.model == "liveportrait"
    echomimic = args.model == "echomimic"
    official = args.person in prepare_musetalk.CLIPS
    if (official or args.optimized) and args.model not in ("musetalk", "echomimic"):
        parser.error("Official clips and --optimized require the musetalk or echomimic mode")
    realtime = args.model in ("realtime", "echomimic") or args.optimized
    if args.buffer_ms is not None and not 0 <= args.buffer_ms <= 2000:
        parser.error("--buffer-ms must be between 0 and 2000")
    if not realtime and (args.buffer_ms is not None or args.merge_phrases is not None):
        parser.error("Adaptive buffering and phrase merging require --optimized or realtime")
    policy = args.chunk_policy or ("steady" if realtime else "legacy")
    steps = args.flow_steps or (6 if realtime and policy == "steady" else 10)
    merge = args.merge_phrases if args.merge_phrases is not None else policy != "legacy"
    if realtime:
        limit = args.buffer_ms if args.buffer_ms is not None else (0 if policy == "legacy" else 900)
        os.environ["CHAT_BUFFER_MS"] = str(limit)
        print(f"CosyVoice {policy}, flow steps {steps}, merge {merge}, buffer limit {limit} ms", flush=True)
    if realtime or official:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("MKL_NUM_THREADS", "2")
    if args.events:
        args.events.mkdir(parents=True, exist_ok=True)
        os.environ.update(CIVAL_E2E_RUN_DIR=str(args.events.resolve()),
                          CIVAL_E2E_REQUEST_ID="chat", CIVAL_E2E_CASE="E2E-05" if lp else "E2E-03")
    if not args.check:
        for port in ([8010, 9881, 9871, 9873] if lp else [8010, 9881]):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
    portrait, voice, avatar = assets(args.person, args.model, check=args.check, avatar_override=args.avatar)
    app = LIVE / "app.py"
    source = app.read_text(encoding="utf-8-sig")
    bind = "web.TCPSite(runner, '0.0.0.0', opt.listenport)"
    bind_env = 'web.TCPSite(runner, os.environ.get("LIVETALKING_BIND_HOST", "0.0.0.0"), opt.listenport)'
    if source.count(bind) == 1:
        source = source.replace(bind, bind.replace("0.0.0.0", "127.0.0.1"))
    elif source.count(bind_env) == 1:
        os.environ.setdefault("LIVETALKING_BIND_HOST", "127.0.0.1")
    else:
        raise RuntimeError("Unexpected LiveTalking listener")
    if args.model == "realtime":
        from realtime.prepare import AVATARS, cache_id, prepare
        avatar = cache_id(args.person, portrait, voice)
        if not args.check:
            prepare(args.person, portrait, voice)
        for name in ("latents.pt", "coords.pkl", "mask_coords.pkl", "mask/00000000.png", "full_imgs/00000000.png"):
            (AVATARS / avatar / name).resolve(strict=True)
    if realtime:
        from realtime.chat import guard_playback
        guard_playback((LIVE / "avatars/base_avatar.py").read_text(encoding="utf-8-sig"))
        if source.count("from llm import llm_response") != 1:
            raise RuntimeError("Unexpected LiveTalking LLM import")
        source = source.replace("from llm import llm_response", "from realtime.muse import prepare_model")
        warmup = "        warm_up(opt.batch_size,model)"
        if source.count(warmup) != 1:
            raise RuntimeError("Unexpected LiveTalking MuseTalk startup")
        source = source.replace(warmup, warmup + f"\n        prepare_model(model, opt.batch_size, {args.cuda_graph})")
    if lp:
        from eval.e2e.run_hybrid_e2e import GEOMETRY
        from integrations.liveportrait.launcher import add_backend
        ffmpeg = (ROOT / "local_models/envs/ffmpeg/Library/bin/ffmpeg.exe").resolve(strict=True)
        repo = (ROOT / "local_models/repos/avatar_animation/MuseTalk").resolve(strict=True)
        box, mouth = GEOMETRY[args.person.upper()]
        worker_args = ["--portrait", portrait, "--renderer", "torch", "--eye-lock",
                       "--pose-weight", "0.35", "--fusion-url", "http://127.0.0.1:9873"]
        if args.check:
            subprocess.run([ROOT / "local_models/envs/fasterliveportrait/python.exe", "-B",
                            "-m", "integrations.liveportrait.worker", "--check", *worker_args], cwd=ROOT, check=True)
        source = add_backend(source)
        os.environ.update(AVATAR_WORKER_PORT="9871", AVATAR_WORKER_MODEL=args.model,
                          AVATAR_WORKER_PORTRAIT=str(portrait))
    code = compile(source, str(app), "exec")
    if args.check:
        return
    model = configure_llm()
    with ExitStack() as stack:
        extra = ["--cache-voice", "--fp16"] if realtime or official else []
        if realtime or args.chunk_policy or args.flow_steps:
            extra += ["--chunk-policy", policy, "--flow-steps", str(steps)]
        if args.token_graph or (args.token_graph is None and realtime and policy != "legacy"):
            extra += ["--token-graph"]
        start(stack, "cosyvoice", "integrations.cosyvoice.server", 9881, "--prompt-wav", voice, *extra)
        if lp:
            start(stack, "musetalk", "integrations.musetalk.server", 9873, "--repo", repo,
                  "--box", *map(str, box), "--mouth", *map(str, mouth),
                  "--feather", "0.2", "--ffmpeg", ffmpeg)
            start(stack, "fasterliveportrait", "integrations.liveportrait.worker", 9871, *worker_args, "--warmup")
        from integrations.cosyvoice.launcher import install_plugin
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        os.chdir(LIVE)
        install_plugin(LIVE, realtime=realtime)
        options = ["--avatar_id", avatar, "--llm_model", model, "--batch_size", str(args.batch_size),
                   "--listenport", "8010", "--transport", "webrtc"]
        sys.argv = [str(app), *options, "--tts", "cosyvoice", "--TTS_SERVER", "http://127.0.0.1:9881",
                    "--model", "liveportrait" if lp else "musetalk", "--fps", "25", "--max_session", "1"]
        namespace = {"__name__": "__main__", "__file__": str(app)}
        if realtime:
            from functools import partial
            from types import SimpleNamespace
            from llm import _llm_client
            from realtime.chat import llm_response
            client = stack.enter_context(_llm_client(SimpleNamespace()))
            namespace["llm_response"] = partial(llm_response, shared_client=client, merge=merge)
        exec(code, namespace)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
