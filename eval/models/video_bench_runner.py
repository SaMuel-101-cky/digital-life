"""Single-module offline benchmark runner for new video driving models (20..23).

Runs inside each model's isolated Conda environment with CWD set to the upstream
repository checkout. Emits paired ``[CIVAL_METRIC]`` markers so
``eval/models/evidence.py`` and ``eval/models/run_avatar_suite.py`` collect
complete load time, generation throughput (FPS), wall time, RTF, and GPU metrics
without requiring patches to the upstream repositories.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def emit_metric(name: str, count: int = 0) -> None:
    print(f"[CIVAL_METRIC] {name} {time.perf_counter():.6f} {int(count)}", flush=True)


def cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def mux_video_audio(video_only: Path, audio_path: Path, output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_only),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def first_existing(*candidates: Path) -> Path:
    for path in candidates:
        if path and path.exists():
            return path
    return candidates[0]


def write_rgb_frames(frames_rgb, output_path: Path, fps: int) -> None:
    import cv2
    import numpy as np

    first = np.asarray(frames_rgb[0], dtype=np.uint8)
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open OpenCV VideoWriter for {output_path}")
    try:
        for frame in frames_rgb:
            arr = np.asarray(frame, dtype=np.uint8)
            writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def run_flashhead(args: argparse.Namespace, model_type: str) -> None:
    from collections import deque
    import librosa
    import numpy as np
    import torch

    repo = args.repo.resolve()
    local_root = args.local_root.resolve()
    ckpt_dir = (
        args.ckpt_dir.resolve()
        if args.ckpt_dir
        else first_existing(
            repo / "models/SoulX-FlashHead-1_3B",
            local_root / "local_models/models/avatar_animation/SoulX-FlashHead-1_3B",
        )
    )
    wav2vec_dir = (
        args.wav2vec_dir.resolve()
        if args.wav2vec_dir
        else first_existing(
            repo / "models/wav2vec2-base-960h",
            local_root / "local_models/models/avatar_animation/wav2vec2-base-960h",
        )
    )
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Missing FlashHead checkpoint directory: {ckpt_dir}")
    if not wav2vec_dir.is_dir():
        raise FileNotFoundError(f"Missing wav2vec2 directory: {wav2vec_dir}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from flash_head.src.pipeline import flash_head_pipeline

    if args.no_compile or importlib.util.find_spec("triton") is None:
        flash_head_pipeline.COMPILE_MODEL = False
        flash_head_pipeline.COMPILE_VAE = False

    from flash_head.inference import (
        get_audio_embedding,
        get_base_data,
        get_infer_params,
        get_pipeline,
        run_pipeline,
    )

    emit_metric("load_start")
    pipeline = get_pipeline(
        world_size=1,
        ckpt_dir=str(ckpt_dir),
        wav2vec_dir=str(wav2vec_dir),
        model_type=model_type,
    )
    get_base_data(
        pipeline,
        cond_image_path_or_dir=args.source.resolve().as_posix(),
        base_seed=args.seed,
        use_face_crop=args.use_face_crop,
    )
    cuda_sync()
    emit_metric("load_end")

    infer_params = get_infer_params()
    sample_rate = int(infer_params["sample_rate"])
    tgt_fps = int(infer_params["tgt_fps"])
    cached_audio_duration = int(infer_params["cached_audio_duration"])
    frame_num = int(infer_params["frame_num"])
    motion_frames_num = int(infer_params["motion_frames_num"])
    slice_len = frame_num - motion_frames_num

    speech, _ = librosa.load(str(args.drive.resolve()), sr=sample_rate, mono=True)
    target_frames = max(1, math.ceil(len(speech) / sample_rate * tgt_fps))
    slice_samples = slice_len * sample_rate // tgt_fps
    remainder = len(speech) % slice_samples
    if len(speech) == 0:
        speech = np.zeros(slice_samples, dtype=np.float32)
    elif remainder > 0:
        speech = np.concatenate([speech, np.zeros(slice_samples - remainder, dtype=speech.dtype)])
    speech_slices = speech.reshape(-1, slice_samples)

    cached_audio_length = sample_rate * cached_audio_duration
    audio_end_idx = cached_audio_duration * tgt_fps
    audio_start_idx = audio_end_idx - frame_num
    audio_dq = deque([0.0] * cached_audio_length, maxlen=cached_audio_length)

    generated_chunks = []
    total_frames = 0

    cuda_sync()
    emit_metric("generate_start")
    for speech_chunk in speech_slices:
        audio_dq.extend(speech_chunk.tolist())
        audio_array = np.array(audio_dq, dtype=np.float32)
        audio_embedding = get_audio_embedding(pipeline, audio_array, audio_start_idx, audio_end_idx)
        video = run_pipeline(pipeline, audio_embedding)[motion_frames_num:]
        chunk_np = video.cpu().numpy().astype(np.uint8)
        generated_chunks.append(chunk_np)
        total_frames += int(chunk_np.shape[0])
    cuda_sync()
    emit_metric("generate_end", total_frames)

    all_frames = np.concatenate(generated_chunks, axis=0)[:target_frames]
    out_mp4 = args.output.resolve()
    tmp_mp4 = out_mp4.with_name(out_mp4.stem + "_tmp.mp4")
    write_rgb_frames(all_frames, tmp_mp4, tgt_fps)
    try:
        mux_video_audio(tmp_mp4, args.drive.resolve(), out_mp4)
    finally:
        if tmp_mp4.exists():
            tmp_mp4.unlink()


def resolve_ditto_backend(
    repo: Path, data_root: Path | None, cfg_pkl: Path | None
) -> tuple[Path, Path, str]:
    if data_root and cfg_pkl:
        resolved_root = data_root if data_root.is_absolute() else (repo / data_root)
        resolved_cfg = cfg_pkl if cfg_pkl.is_absolute() else (repo / cfg_pkl)
        backend = "tensorrt" if "trt" in resolved_cfg.name.lower() else "pytorch"
        return resolved_root.resolve(), resolved_cfg.resolve(), backend

    trt_dir = repo / "checkpoints/ditto_trt_4090"
    trt_cfg = repo / "checkpoints/ditto_cfg/v0.4_hubert_cfg_trt.pkl"
    if importlib.util.find_spec("tensorrt") is not None and trt_dir.is_dir() and trt_cfg.is_file():
        return trt_dir.resolve(), trt_cfg.resolve(), "tensorrt"

    pt_dir = repo / "checkpoints/ditto_pytorch"
    pt_cfg = repo / "checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"
    return pt_dir.resolve(), pt_cfg.resolve(), "pytorch"


def run_ditto(args: argparse.Namespace) -> None:
    import librosa
    import numpy as np
    # Preload PyTorch's CUDA/cuDNN DLLs before ONNX Runtime creates sessions.
    import torch  # noqa: F401

    repo = args.repo.resolve()
    data_root, cfg_pkl, backend = resolve_ditto_backend(repo, args.ditto_data_root, args.ditto_cfg_pkl)
    if not data_root.is_dir():
        raise FileNotFoundError(f"Missing Ditto data_root directory: {data_root}")
    if not cfg_pkl.is_file():
        raise FileNotFoundError(f"Missing Ditto cfg_pkl file: {cfg_pkl}")

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from stream_pipeline_offline import StreamSDK

    print(f"Ditto backend: {backend} ({data_root}, {cfg_pkl})", flush=True)
    emit_metric("load_start")
    sdk = StreamSDK(str(cfg_pkl), str(data_root))
    cuda_sync()
    emit_metric("load_end")

    audio, _ = librosa.core.load(str(args.drive.resolve()), sr=16000)
    num_f = max(1, math.ceil(len(audio) / 16000 * 25))
    out_mp4 = args.output.resolve()

    cuda_sync()
    emit_metric("generate_start")
    sdk.setup(str(args.source.resolve()), str(out_mp4))
    sdk.setup_Nd(N_d=num_f, fade_in=-1, fade_out=-1, ctrl_info={})
    if sdk.online_mode:
        chunksize = (3, 5, 2)
        padded = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), audio], 0)
        split_len = int(sum(chunksize) * 0.04 * 16000) + 80
        for i in range(0, len(padded), chunksize[1] * 640):
            audio_chunk = padded[i : i + split_len]
            if len(audio_chunk) < split_len:
                audio_chunk = np.pad(audio_chunk, (0, split_len - len(audio_chunk)), mode="constant")
            sdk.run_chunk(audio_chunk, chunksize)
    else:
        aud_feat = sdk.wav2feat.wav2feat(audio)
        sdk.audio2motion_queue.put(aud_feat)
    sdk.close()
    cuda_sync()
    emit_metric("generate_end", num_f)

    tmp_mp4 = Path(sdk.tmp_output_path)
    try:
        mux_video_audio(tmp_mp4, args.drive.resolve(), out_mp4)
    finally:
        if tmp_mp4.exists():
            tmp_mp4.unlink()


def run_echomimic_v3(args: argparse.Namespace) -> None:
    import librosa
    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor

    repo = args.repo.resolve()
    local_root = args.local_root.resolve()
    config_path = (repo / "config/config.yaml").resolve()
    model_name = first_existing(
        repo / "flash/Wan2.1-Fun-V1.1-1.3B-InP",
        repo / "models/Wan2.1-Fun-V1.1-1.3B-InP",
        local_root / "local_models/models/avatar_animation/Wan2.1-Fun-V1.1-1.3B-InP",
    )
    transformer_path = first_existing(
        repo / "flash/transformer/diffusion_pytorch_model.safetensors",
        repo / "models/EchoMimicV3/echomimicv3-flash-pro/diffusion_pytorch_model.safetensors",
        local_root / "local_models/models/avatar_animation/EchoMimicV3/echomimicv3-flash-pro/diffusion_pytorch_model.safetensors",
    )
    wav2vec_dir = first_existing(
        repo / "flash/chinese-wav2vec2-base",
        repo / "models/chinese-wav2vec2-base",
        local_root / "local_models/models/avatar_animation/chinese-wav2vec2-base",
    )
    for label, path in (
        ("config", config_path),
        ("Wan2.1 base model", model_name),
        ("EchoMimicV3 Flash transformer", transformer_path),
        ("chinese-wav2vec2-base", wav2vec_dir),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing EchoMimic V3 {label}: {path}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import infer_flash
    from src.cache_utils import get_teacache_coefficients
    from src.dist import set_multi_gpus_devices
    from src.fm_solvers import FlowDPMSolverMultistepScheduler
    from src.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from src.pipeline_wan_fun_inpaint_audio_2512 import WanFunInpaintAudioPipeline
    from src.utils import filter_kwargs, get_image_to_video_latent2, save_videos_grid
    from src.wan_image_encoder import CLIPModel
    from src.wan_text_encoder import WanT5EncoderModel
    from src.wan_transformer3d_audio_2512 import WanTransformerAudioMask3DModel as WanTransformer
    from src.wan_vae import AutoencoderKLWan
    from src.wav2vec2 import Wav2Vec2Model
    from safetensors.torch import load_file

    weight_dtype = torch.bfloat16
    fps = 25
    video_length = args.echomimicv3_video_length
    num_inference_steps = args.echomimicv3_steps
    sample_size = [args.echomimicv3_size, args.echomimicv3_size]
    gpu_memory_mode = args.echomimicv3_gpu_mode

    emit_metric("load_start")
    audio_encoder = Wav2Vec2Model.from_pretrained(str(wav2vec_dir), local_files_only=True).to("cpu")
    audio_encoder.feature_extractor._freeze_parameters()
    wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(wav2vec_dir), local_files_only=True)

    device = set_multi_gpus_devices(1, 1)
    config = OmegaConf.load(str(config_path))

    transformer = WanTransformer.from_pretrained(
        os.path.join(str(model_name), config["transformer_additional_kwargs"].get("transformer_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )
    state_dict = load_file(str(transformer_path))
    state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
    transformer.load_state_dict(state_dict, strict=False)

    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(str(model_name), config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(weight_dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(str(model_name), config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(str(model_name), config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    ).eval()
    clip_image_encoder = CLIPModel.from_pretrained(
        os.path.join(str(model_name), config["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder")),
    ).to(weight_dtype).eval()

    config["scheduler_kwargs"]["shift"] = 1
    scheduler = FlowUniPCMultistepScheduler(
        **filter_kwargs(FlowUniPCMultistepScheduler, OmegaConf.to_container(config["scheduler_kwargs"]))
    )

    pipeline = WanFunInpaintAudioPipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
        clip_image_encoder=clip_image_encoder,
    )

    use_stage_offload = gpu_memory_mode not in ("none", "off", "full", "") and torch.cuda.is_available()
    if use_stage_offload:
        pipeline._stage_offload_device = torch.device(device)
    else:
        pipeline.to(device=device)

    coefficients = get_teacache_coefficients(str(model_name))
    if coefficients is not None:
        pipeline.transformer.enable_teacache(
            coefficients, num_inference_steps, 0.1, num_skip_start_steps=5, offload=False
        )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    cuda_sync()
    emit_metric("load_end")

    ref_image = Image.open(args.source.resolve()).convert("RGB")
    mel_input, sr = librosa.load(str(args.drive.resolve()), sr=16000)
    audio_duration = len(mel_input) / float(sr)
    video_length_actual = max(1, min(int(audio_duration * fps), video_length))
    tcr = vae.config.temporal_compression_ratio
    if video_length_actual != 1:
        video_length_actual = int((video_length_actual - 1) // tcr * tcr) + 1
    mel_input = infer_flash.loudness_norm(mel_input, sr)
    mel_input = mel_input[: int(video_length_actual / float(fps) * sr)]

    cuda_sync()
    emit_metric("generate_start")
    with torch.no_grad():
        audio_feature_wav2vec = infer_flash.get_audio_embed(
            mel_input, wav2vec_feature_extractor, audio_encoder, video_length_actual, sr=16000, fps=fps, device="cpu"
        )
        audio_embeds = audio_feature_wav2vec.to(device=device, dtype=weight_dtype)
        indices = (torch.arange(5) - 2) * 1
        center_indices = torch.arange(0, video_length_actual, 1).unsqueeze(1) + indices.unsqueeze(0)
        center_indices = torch.clamp(center_indices, min=0, max=audio_embeds.shape[0] - 1)
        audio_embeds = audio_embeds[center_indices].unsqueeze(0).to(device=device)

        sample_h, sample_w = infer_flash.get_sample_size(ref_image, sample_size)
        input_video, input_video_mask, clip_image = get_image_to_video_latent2(
            ref_image, None, video_length=video_length_actual, sample_size=[sample_h, sample_w]
        )
        sample = pipeline(
            "A person is speaking.",
            num_frames=video_length_actual,
            negative_prompt="",
            audio_embeds=audio_embeds,
            audio_scale=1.0,
            ip_mask=None,
            use_un_ip_mask=False,
            height=sample_h,
            width=sample_w,
            generator=generator,
            neg_scale=1.0,
            neg_steps=0,
            use_dynamic_cfg=False,
            use_dynamic_acfg=False,
            guidance_scale=6.0,
            audio_guidance_scale=3.0,
            num_inference_steps=num_inference_steps,
            video=input_video,
            mask_video=input_video_mask,
            clip_image=clip_image,
            cfg_skip_ratio=0.0,
            shift=5.0,
        ).videos
    cuda_sync()
    emit_metric("generate_end", video_length_actual)

    out_mp4 = args.output.resolve()
    tmp_mp4 = out_mp4.with_name(out_mp4.stem + "_tmp.mp4")
    save_videos_grid(sample[:, :, :video_length_actual], str(tmp_mp4), fps=fps)
    try:
        mux_video_audio(tmp_mp4, args.drive.resolve(), out_mp4)
    finally:
        if tmp_mp4.exists():
            tmp_mp4.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["20", "21", "22", "23"])
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--local-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--drive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-dir", type=Path)
    parser.add_argument("--wav2vec-dir", type=Path)
    parser.add_argument("--use-face-crop", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--ditto-data-root", type=Path)
    parser.add_argument("--ditto-cfg-pkl", type=Path)
    parser.add_argument("--echomimicv3-steps", type=int, default=8)
    parser.add_argument("--echomimicv3-video-length", type=int, default=81)
    parser.add_argument("--echomimicv3-size", type=int, default=768)
    parser.add_argument("--echomimicv3-gpu-mode", default="sequential_cpu_offload")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.case == "20":
        run_flashhead(args, "lite")
    elif args.case == "21":
        run_flashhead(args, "pro")
    elif args.case == "22":
        run_ditto(args)
    elif args.case == "23":
        run_echomimic_v3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
