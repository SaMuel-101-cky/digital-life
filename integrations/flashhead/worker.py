"""Serve SoulX-FlashHead (Lite/Pro) segmented clip inference from its Conda environment."""
from __future__ import annotations

import argparse
from collections import deque
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import wave

from integrations.avatar.render_service import serve_renderer

ROOT = Path(__file__).resolve().parents[2]
FPS = 25
SAMPLES_PER_FRAME = 16000 // FPS


def _first_existing(*candidates: Path) -> Path:
    for path in candidates:
        if path and path.exists():
            return path
    return candidates[0]


def resolve_paths(
    local_root: Path,
    portrait: Path | None,
    ckpt_dir: Path | None,
    wav2vec_dir: Path | None,
) -> tuple[Path, Path, Path, Path]:
    root = local_root.resolve()
    checkout = (root / "local_models/repos/avatar_animation/SoulX-FlashHead").resolve()
    portrait_path = (portrait or root / "test_assets/video/portrait.png").resolve()
    ckpt_path = (
        ckpt_dir.resolve()
        if ckpt_dir
        else _first_existing(
            checkout / "models/SoulX-FlashHead-1_3B",
            root / "local_models/models/avatar_animation/SoulX-FlashHead-1_3B",
        ).resolve()
    )
    wav2vec_path = (
        wav2vec_dir.resolve()
        if wav2vec_dir
        else _first_existing(
            checkout / "models/wav2vec2-base-960h",
            root / "local_models/models/avatar_animation/wav2vec2-base-960h",
        ).resolve()
    )
    return checkout, portrait_path, ckpt_path, wav2vec_path


def load_renderer(args: argparse.Namespace, portrait: Path, ckpt_dir: Path, wav2vec_dir: Path, *, inspect_pipeline=None):
    profile = getattr(args, "pro_profile", "default")
    if profile != "default":
        from integrations.flashhead.profile import prepare_acceleration
        prepare_acceleration(ROOT)
    import cv2
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SoulX-FlashHead worker requires CUDA")

    from flash_head.src.pipeline import flash_head_pipeline
    attention = getattr(args, "attention", "auto")
    if attention == "sage2":
        from importlib.metadata import version
        if not version("sageattention").startswith("2."):
            raise RuntimeError("SageAttention 2 unavailable")
        attention = "sage"
    if attention != "auto":
        from flash_head.src.modules import flash_head_model as backend
        if attention == "flash" and not backend.FLASH_ATTN_2_AVAILABLE:
            raise RuntimeError("FlashAttention 2 unavailable")
        if attention == "sage" and not backend.SAGE_ATTN_AVAILABLE:
            raise RuntimeError("SageAttention unavailable")
        backend.SAGE_ATTN_AVAILABLE = attention == "sage"
        backend.FLASH_ATTN_3_AVAILABLE = False
        backend.FLASH_ATTN_2_AVAILABLE = attention == "flash"

    if getattr(args, "cuda_graph", False):
        from flash_head.src.modules import flash_head_model as backend
        from importlib.metadata import version
        if backend.SAGE_ATTN_AVAILABLE and version("sageattention").startswith("2."):
            raise RuntimeError("SageAttention 2 produced corrupt frames with CUDA Graph on RTX 4090. Remove --cuda-graph.")

    compiled = profile == "default" and not args.no_compile and importlib.util.find_spec("triton") is not None
    if not compiled:
        flash_head_pipeline.COMPILE_MODEL = False
        flash_head_pipeline.COMPILE_VAE = False

    from flash_head.inference import (
        get_audio_embedding,
        get_base_data,
        get_infer_params,
        get_pipeline,
        run_pipeline,
    )

    pipeline = get_pipeline(
        world_size=1,
        ckpt_dir=str(ckpt_dir),
        wav2vec_dir=str(wav2vec_dir),
        model_type=args.model_type,
    )
    if getattr(args, "pro_realtime", False):
        from flash_head.inference import infer_params
        infer_params.update(height=448, width=448, sample_steps=2)
    get_base_data(
        pipeline,
        cond_image_path_or_dir=portrait.as_posix(),
        base_seed=args.seed,
        use_face_crop=args.use_face_crop,
    )
    if args.face_crop_output:
        # Save the exact conditioning image for LiveTalking's idle frames.
        image = next(iter(pipeline.cond_image_dict.values()))
        if image.size != (512, 512):
            raise RuntimeError("FlashHead fell back to the original portrait; check face detection")
        image.save(args.face_crop_output)
    fp8_layers = 0
    if profile != "default":
        from flash_head.src.modules import flash_head_model
        from integrations.flashhead.acceleration import apply_layout, enable_decoder
        if not (flash_head_model.SAGE_ATTN_AVAILABLE and flash_head_model.FUSED_RMSNORM_ROPE_AVAILABLE):
            raise RuntimeError("Pro profiles require SageAttention and fused RMSNorm/RoPE")
        flash_head_model.USE_LOSSY_ACCEL = True
        apply_layout(pipeline.vae.model)
        if profile in ("vae", "fp8"):
            enable_decoder(pipeline.vae.model)
        if profile == "fp8":
            from integrations.flashhead.fp8 import enable_fp8
            fp8_layers = enable_fp8(pipeline.model)
    compile_dit = getattr(args, "compile_dit", False)
    compile_decoder = getattr(args, "compile_decoder", False)
    if compile_decoder:
        decoder = pipeline.vae.model.decoder
        decoder.forward = torch.compile(decoder.forward, dynamic=False)
    graph = getattr(args, "cuda_graph", False)
    if compile_dit or graph:
        from integrations.flashhead.dit_runtime import configure
        configure(pipeline.model, compile_dit, graph)
    infer_params = get_infer_params()
    sample_rate = int(infer_params["sample_rate"])
    tgt_fps = int(infer_params["tgt_fps"])
    cached_audio_duration = int(infer_params["cached_audio_duration"])
    frame_num = int(infer_params["frame_num"])
    motion_frames_num = int(infer_params["motion_frames_num"])
    slice_len = frame_num - motion_frames_num
    slice_samples = slice_len * sample_rate // tgt_fps
    cached_audio_length = sample_rate * cached_audio_duration
    audio_end_idx = cached_audio_duration * tgt_fps
    audio_start_idx = audio_end_idx - frame_num
    samples_per_frame = sample_rate // tgt_fps

    def reset_stream():
        pipeline.reset_person_name()
        pipeline.generator = torch.Generator(device=pipeline.device).manual_seed(args.seed)
        return deque([0.0] * cached_audio_length, maxlen=cached_audio_length)

    def generate_slice(speech_chunk, audio_dq):
        started = perf_counter()
        audio_dq.extend(speech_chunk.tolist())
        audio_array = np.array(audio_dq, dtype=np.float32)
        with torch.inference_mode():
            embedding = get_audio_embedding(pipeline, audio_array, audio_start_idx, audio_end_idx)
            embedded = perf_counter()
            video = run_pipeline(pipeline, embedding)[motion_frames_num:]
            frames = video.to(dtype=torch.uint8).cpu().numpy()
        finished = perf_counter()
        print(f"FlashHead slice: audio={embedded-started:.3f}s "
              f"generate+copy={finished-embedded:.3f}s frames={len(frames)}", flush=True)
        return frames

    stream = {"id": None, "next": 0, "audio": None}

    def render_frames(pcm, stream_id, sequence):
        # The caller sends exactly one native slice, except for the final tail.
        speech = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if not 0 < len(speech) <= slice_samples:
            raise ValueError("Expected at most one native FlashHead slice")
        if sequence == 0:
            stream.update(id=stream_id, next=0, audio=reset_stream())
        elif stream["id"] != stream_id or sequence != stream["next"]:
            raise ValueError("FlashHead stream sequence mismatch")
        count = (len(speech) + samples_per_frame - 1) // samples_per_frame
        speech = np.pad(speech, (0, slice_samples - len(speech)))
        try:
            frames = generate_slice(speech, stream["audio"])[:count]
        except Exception:
            stream.update(id=None, next=0, audio=None)
            raise
        if len(frames) != count:
            stream.update(id=None, next=0, audio=None)
            raise ValueError("FlashHead returned too few frames")
        stream["next"] = sequence + 1
        height, width = frames.shape[1:3]
        return frames.tobytes(), width, height, count

    def render(audio: Path, folder: Path) -> Path:
        # The legacy endpoint also mutates the pipeline's motion state.
        stream.update(id=None, next=0, audio=None)
        with wave.open(str(audio), "rb") as wav:
            pcm = wav.readframes(wav.getnframes())
        speech = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        target_frames = max(1, (len(speech) + samples_per_frame - 1) // samples_per_frame)

        remainder = len(speech) % slice_samples
        if len(speech) == 0:
            speech = np.zeros(slice_samples, dtype=np.float32)
        elif remainder > 0:
            speech = np.concatenate([speech, np.zeros(slice_samples - remainder, dtype=np.float32)])
        speech_slices = speech.reshape(-1, slice_samples)

        audio_dq = reset_stream()
        generated_chunks = []

        for speech_chunk in speech_slices:
            generated_chunks.append(generate_slice(speech_chunk, audio_dq))

        frames = np.concatenate(generated_chunks, axis=0)[:target_frames]
        if frames.shape[0] != target_frames:
            raise ValueError(f"SoulX-FlashHead rendered {frames.shape[0]} of {target_frames} frames")

        height, width = frames.shape[1], frames.shape[2]
        output = folder / "flashhead.mp4"
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), float(tgt_fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError("Cannot encode SoulX-FlashHead clip with OpenCV")
        try:
            for rgb in frames:
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        return output

    settings = {
        "model_type": args.model_type,
        "height": int(infer_params["height"]),
        "width": int(infer_params["width"]),
        "fps": tgt_fps,
        "slice_len": slice_len,
        "sample_steps": int(infer_params["sample_steps"]) if "sample_steps" in infer_params else None,
        "frame_stream": 1,
        "compiled": compiled,
        "pro_profile": profile,
        "torch_fp8_layers": fp8_layers,
        "upstream_lossy": os.getenv("FLASHHEAD_LOSSY_ACCEL") == "1",
        "attention": getattr(args, "attention", "auto"),
        "compile_dit": compile_dit,
        "compile_decoder": compile_decoder,
        "cuda_graph": graph,
        "use_face_crop": args.use_face_crop,
    }
    if inspect_pipeline:
        inspect_pipeline(pipeline)
    return render, settings, render_frames


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=ROOT)
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--ckpt-dir", type=Path)
    parser.add_argument("--wav2vec-dir", type=Path)
    parser.add_argument("--model-type", choices=("lite", "pro"), default="lite")
    parser.add_argument("--port", type=int, default=None, help="Port to bind (default: 9873 for lite, 9874 for pro)")
    parser.add_argument("--max-seconds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-face-crop", action="store_true")
    parser.add_argument("--face-crop-output", type=Path)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--attention", choices=("auto", "sdpa", "flash", "sage", "sage2"), default="auto")
    parser.add_argument("--compile-dit", action="store_true")
    parser.add_argument("--pro-realtime", action="store_true")
    parser.add_argument("--lite-realtime", action="store_true")
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--compile-decoder", action="store_true", help="Compile Wan VAE decoder only, leaving motion encoding unchanged")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--pro-profile", choices=("default", "layout", "vae", "fp8"),
                        default=os.getenv("CIVAL_FLASHHEAD_PRO_PROFILE", "default"),
                        help="Optional lossy Pro acceleration, disables torch.compile")
    parser.add_argument("--warmup", action="store_true", help="Render a 1s silent clip before reporting ready")
    parser.add_argument("--check", action="store_true", help="Validate paths without loading model weights")
    args = parser.parse_args(argv)
    if args.stdio:
        if not args.pro_realtime:
            parser.error("--stdio requires --pro-realtime")
        output = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
    if args.lite_realtime and (args.model_type != "lite" or args.pro_realtime):
        parser.error("--lite-realtime requires Lite")
    if args.pro_realtime:
        args.attention = "sage2"
        args.compile_dit = args.compile_decoder = True
    if args.attention == "sage2":
        sys.path.insert(0, str(Path.home() / ".cache/soulx-pro/sage2"))
    if args.compile_dit or args.cuda_graph or args.compile_decoder:
        if args.model_type != "pro" or os.getenv("FLASHHEAD_LOSSY_ACCEL") != "1":
            parser.error("Acceleration experiments require Pro with FLASHHEAD_LOSSY_ACCEL=1")
        args.no_compile = args.warmup = True
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    if args.model_type != "pro":
        args.pro_profile = "default"
    elif args.pro_profile not in ("default", "layout", "vae", "fp8"):
        parser.error("Invalid CIVAL_FLASHHEAD_PRO_PROFILE")
    if args.pro_profile != "default":
        if args.attention not in ("auto", "sage"):
            parser.error("Local Pro profiles require SageAttention")
        args.warmup = True
    if args.face_crop_output:
        if not args.use_face_crop:
            parser.error("--face-crop-output requires --use-face-crop")
        args.face_crop_output = args.face_crop_output.resolve()
        if args.face_crop_output.exists():
            parser.error("Face crop output already exists")
    if args.max_seconds < 1:
        parser.error("--max-seconds must be positive")

    checkout, portrait, ckpt_dir, wav2vec_dir = resolve_paths(
        args.local_root, args.portrait, args.ckpt_dir, args.wav2vec_dir
    )
    model_name = "flashhead_lite" if args.model_type == "lite" else "flashhead_pro"
    port = args.port if args.port is not None else (9873 if args.model_type == "lite" else 9874)
    if not checkout.is_dir():
        parser.error(f"Missing checkout: {checkout}")
    if not portrait.is_file():
        parser.error(f"Missing portrait: {portrait}")
    if not ckpt_dir.is_dir():
        parser.error(f"Missing FlashHead checkpoint directory: {ckpt_dir}")
    if not wav2vec_dir.is_dir():
        parser.error(f"Missing wav2vec2 directory: {wav2vec_dir}")

    if args.check:
        print(
            json.dumps(
                {
                    "model": model_name,
                    "checkout": str(checkout),
                    "portrait": str(portrait),
                    "ckpt_dir": str(ckpt_dir),
                    "wav2vec_dir": str(wav2vec_dir),
                    "model_type": args.model_type,
                    "port": port,
                    "weights_loaded": False,
                },
                ensure_ascii=False,
            )
        )
        return 0

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.chdir(checkout)
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))

    render, settings, render_frames = load_renderer(args, portrait, ckpt_dir, wav2vec_dir)
    if settings["upstream_lossy"] or args.lite_realtime:
        # ThreadingHTTPServer otherwise creates a new CUDA/cuDNN context for
        # thread-local caches on every request. Keep warmup and inference together.
        from concurrent.futures import ThreadPoolExecutor
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flashhead")
        clip_fn, slice_fn = render, render_frames
        render = lambda *values: executor.submit(clip_fn, *values).result()
        render_frames = lambda *values: executor.submit(slice_fn, *values).result()
    if args.pro_realtime or args.lite_realtime:
        render_frames(bytes(settings["slice_len"] * 1280), "warmup", 0)
    elif args.warmup:
        with TemporaryDirectory() as folder:
            folder_path = Path(folder)
            warmup_wav = folder_path / "warmup.wav"
            with wave.open(str(warmup_wav), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\0" * 32000)
            if not render(warmup_wav, folder_path).stat().st_size:
                raise RuntimeError("SoulX-FlashHead warm-up returned an empty clip")

    if args.stdio:
        from integrations.flashhead.wsl_bridge import serve_pipe
        serve_pipe(sys.stdin.buffer, output, settings, render_frames)
        return 0
    serve_renderer(
        port,
        model_name,
        portrait,
        args.max_seconds,
        render,
        renderer=args.model_type,
        settings=settings,
        render_frames=render_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
