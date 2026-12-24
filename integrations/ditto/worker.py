"""Serve Ditto-TalkingHead segmented clip inference from its Conda environment."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import wave

from integrations.avatar.render_service import serve_renderer

ROOT = Path(__file__).resolve().parents[2]
FPS = 25
SAMPLES_PER_FRAME = 16000 // FPS


@contextmanager
def sdk_portrait_path(source_path):
    """Ditto uses cv2.imread, which cannot open Unicode paths on Windows."""
    source = Path(source_path)
    if os.name != "nt" or str(source).isascii():
        yield str(source)
        return
    # Pass a relative name so a non-ASCII checkout path works too.
    with TemporaryDirectory(prefix="ditto-input-", dir=".") as folder:
        alias = Path(Path(folder).name) / ("portrait" + source.suffix)
        shutil.copyfile(source, alias)
        yield str(alias)


def resolve_paths(
    local_root: Path,
    portrait: Path | None,
    data_root: Path | None,
    cfg_pkl: Path | None,
) -> tuple[Path, Path, Path, Path, str]:
    root = local_root.resolve()
    checkout = (root / "local_models/repos/avatar_animation/ditto-talkinghead").resolve()
    portrait_path = (portrait or root / "test_assets/video/portrait.png").resolve()

    if data_root and cfg_pkl:
        resolved_root = data_root if data_root.is_absolute() else (checkout / data_root)
        resolved_cfg = cfg_pkl if cfg_pkl.is_absolute() else (checkout / cfg_pkl)
        backend = "tensorrt" if "trt" in resolved_cfg.name.lower() else "pytorch"
        return checkout, portrait_path, resolved_root.resolve(), resolved_cfg.resolve(), backend

    trt_dir = checkout / "checkpoints/ditto_trt_4090"
    trt_cfg = checkout / "checkpoints/ditto_cfg/v0.4_hubert_cfg_trt.pkl"
    if importlib.util.find_spec("tensorrt") is not None and trt_dir.is_dir() and trt_cfg.is_file():
        return checkout, portrait_path, trt_dir.resolve(), trt_cfg.resolve(), "tensorrt"

    pt_dir = checkout / "checkpoints/ditto_pytorch"
    pt_cfg = checkout / "checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"
    return checkout, portrait_path, pt_dir.resolve(), pt_cfg.resolve(), "pytorch"


def load_renderer(args: argparse.Namespace, portrait: Path, data_root: Path, cfg_pkl: Path, backend: str):
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Ditto-TalkingHead worker requires CUDA")

    from stream_pipeline_offline import StreamSDK

    sdk = StreamSDK(str(cfg_pkl), str(data_root))

    # Cache single-portrait registration so repeated TTS segments skip face/appearance extraction.
    cached_source: dict[str, dict] = {}
    original_registrar = sdk.avatar_registrar

    def cached_registrar(source_path, max_dim=1920, n_frames=-1, **crop_kwargs):
        key = json.dumps(
            {
                "source": str(Path(source_path).resolve()),
                "max_dim": max_dim,
                "crop": crop_kwargs,
            },
            sort_keys=True,
        )
        if key not in cached_source:
            with sdk_portrait_path(source_path) as sdk_path:
                cached_source[key] = original_registrar(sdk_path, max_dim=max_dim, n_frames=n_frames, **crop_kwargs)
        info = cached_source[key]
        return {
            k: (list(v) if isinstance(v, list) else v)
            for k, v in info.items()
        }

    sdk.avatar_registrar = cached_registrar

    setup_kwargs = {}
    if args.sampling_timesteps is not None:
        setup_kwargs["sampling_timesteps"] = args.sampling_timesteps
    if args.online_mode:
        setup_kwargs["online_mode"] = True

    def render(audio: Path, folder: Path) -> Path:
        with wave.open(str(audio), "rb") as stream:
            pcm = stream.readframes(stream.getnframes())
        speech = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        num_frames = max(1, (len(speech) + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME)

        output_placeholder = folder / "ditto.mp4"
        sdk.setup(str(portrait), str(output_placeholder), **setup_kwargs)
        sdk.setup_Nd(N_d=num_frames, fade_in=-1, fade_out=-1, ctrl_info={})
        if sdk.online_mode:
            chunksize = (3, 5, 2)
            padded = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), speech], 0)
            split_len = int(sum(chunksize) * 0.04 * 16000) + 80
            for i in range(0, len(padded), chunksize[1] * 640):
                audio_chunk = padded[i : i + split_len]
                if len(audio_chunk) < split_len:
                    audio_chunk = np.pad(audio_chunk, (0, split_len - len(audio_chunk)), mode="constant")
                sdk.run_chunk(audio_chunk, chunksize)
        else:
            aud_feat = sdk.wav2feat.wav2feat(speech)
            sdk.audio2motion_queue.put(aud_feat)
        sdk.close()

        # LiveTalking pairs the original TTS audio with decoded video frames, so tmp_output_path needs no remux.
        rendered = Path(sdk.tmp_output_path)
        if not rendered.is_file() or rendered.stat().st_size == 0:
            raise RuntimeError("Ditto-TalkingHead did not produce a video file")
        return rendered

    settings = {
        "backend": backend,
        "data_root": str(data_root),
        "cfg_pkl": str(cfg_pkl),
        "fps": FPS,
        "online_mode": args.online_mode,
    }
    if args.sampling_timesteps is not None:
        settings["sampling_timesteps"] = args.sampling_timesteps
    return render, settings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=ROOT)
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cfg-pkl", type=Path)
    parser.add_argument("--port", type=int, default=9875)
    parser.add_argument("--max-seconds", type=int, default=12)
    parser.add_argument("--sampling-timesteps", type=int)
    parser.add_argument("--online-mode", action="store_true")
    parser.add_argument("--warmup", action="store_true", help="Render a 1s silent clip before reporting ready")
    parser.add_argument("--check", action="store_true", help="Validate paths without loading model weights")
    args = parser.parse_args(argv)
    if args.max_seconds < 1:
        parser.error("--max-seconds must be positive")

    checkout, portrait, data_root, cfg_pkl, backend = resolve_paths(
        args.local_root, args.portrait, args.data_root, args.cfg_pkl
    )
    if not checkout.is_dir():
        parser.error(f"Missing checkout: {checkout}")
    if not portrait.is_file():
        parser.error(f"Missing portrait: {portrait}")
    if not data_root.is_dir():
        parser.error(f"Missing Ditto data_root directory: {data_root}")
    if not cfg_pkl.is_file():
        parser.error(f"Missing Ditto cfg_pkl file: {cfg_pkl}")

    if args.check:
        print(
            json.dumps(
                {
                    "model": "ditto",
                    "checkout": str(checkout),
                    "portrait": str(portrait),
                    "data_root": str(data_root),
                    "cfg_pkl": str(cfg_pkl),
                    "backend": backend,
                    "port": args.port,
                    "weights_loaded": False,
                },
                ensure_ascii=False,
            )
        )
        return 0

    os.chdir(checkout)
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))

    render, settings = load_renderer(args, portrait, data_root, cfg_pkl, backend)
    if args.warmup:
        with TemporaryDirectory() as folder:
            folder_path = Path(folder)
            warmup_wav = folder_path / "warmup.wav"
            with wave.open(str(warmup_wav), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\0" * 32000)
            if not render(warmup_wav, folder_path).stat().st_size:
                raise RuntimeError("Ditto-TalkingHead warm-up returned an empty clip")

    serve_renderer(
        args.port,
        "ditto",
        portrait,
        args.max_seconds,
        render,
        renderer=backend,
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
