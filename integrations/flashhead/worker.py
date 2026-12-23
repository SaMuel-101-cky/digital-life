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


def load_renderer(args: argparse.Namespace, portrait: Path, ckpt_dir: Path, wav2vec_dir: Path):
    import cv2
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SoulX-FlashHead worker requires CUDA")

    from flash_head.src.pipeline import flash_head_pipeline

    compiled = not args.no_compile and importlib.util.find_spec("triton") is not None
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
    get_base_data(
        pipeline,
        cond_image_path_or_dir=portrait.as_posix(),
        base_seed=args.seed,
        use_face_crop=args.use_face_crop,
    )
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

    def render(audio: Path, folder: Path) -> Path:
        with wave.open(str(audio), "rb") as stream:
            pcm = stream.readframes(stream.getnframes())
        speech = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        target_frames = max(1, (len(speech) + samples_per_frame - 1) // samples_per_frame)

        remainder = len(speech) % slice_samples
        if len(speech) == 0:
            speech = np.zeros(slice_samples, dtype=np.float32)
        elif remainder > 0:
            speech = np.concatenate([speech, np.zeros(slice_samples - remainder, dtype=np.float32)])
        speech_slices = speech.reshape(-1, slice_samples)

        pipeline.reset_person_name()
        pipeline.generator = torch.Generator(device=pipeline.device).manual_seed(args.seed)
        audio_dq = deque([0.0] * cached_audio_length, maxlen=cached_audio_length)
        generated_chunks = []

        for speech_chunk in speech_slices:
            audio_dq.extend(speech_chunk.tolist())
            audio_array = np.array(audio_dq, dtype=np.float32)
            audio_embedding = get_audio_embedding(pipeline, audio_array, audio_start_idx, audio_end_idx)
            video = run_pipeline(pipeline, audio_embedding)[motion_frames_num:]
            generated_chunks.append(video.cpu().numpy().astype(np.uint8))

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
        "compiled": compiled,
        "use_face_crop": args.use_face_crop,
    }
    return render, settings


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
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--warmup", action="store_true", help="Render a 1s silent clip before reporting ready")
    parser.add_argument("--check", action="store_true", help="Validate paths without loading model weights")
    args = parser.parse_args(argv)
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

    render, settings = load_renderer(args, portrait, ckpt_dir, wav2vec_dir)
    if args.warmup:
        with TemporaryDirectory() as folder:
            folder_path = Path(folder)
            warmup_wav = folder_path / "warmup.wav"
            with wave.open(str(warmup_wav), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\0" * 32000)
            if not render(warmup_wav, folder_path).stat().st_size:
                raise RuntimeError("SoulX-FlashHead warm-up returned an empty clip")

    serve_renderer(
        port,
        model_name,
        portrait,
        args.max_seconds,
        render,
        renderer=args.model_type,
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
