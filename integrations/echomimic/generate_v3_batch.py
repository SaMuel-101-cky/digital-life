"""Single-load batch generator for EchoMimic V3 Flash action library clips.

Loads Wan2.1 + EchoMimicV3-Flash + Wav2Vec2 ONCE into RAM/VRAM and generates multiple
action clips across one or more portraits sequentially (saving ~80s reload overhead per clip).
Run with local_models/envs/echomimicv3/python.exe.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
ECHO_REPO = ROOT / "local_models/repos/avatar_animation/echomimic_v3"
MODELS_ROOT = ROOT / "local_models/models/avatar_animation"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True, help="JSON file containing a list of clip generation specs")
    parser.add_argument("--model-name", type=Path, default=MODELS_ROOT / "Wan2.1-Fun-V1.1-1.3B-InP")
    parser.add_argument(
        "--transformer-path",
        type=Path,
        default=MODELS_ROOT / "EchoMimicV3/echomimicv3-flash-pro/diffusion_pytorch_model.safetensors",
    )
    parser.add_argument("--wav2vec-dir", type=Path, default=MODELS_ROOT / "chinese-wav2vec2-base")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--sample-size", type=int, nargs=2, default=[576, 576])
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--gpu-memory-mode", default="sequential_cpu_offload")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    jobs = json.loads(args.jobs.resolve(strict=True).read_text(encoding="utf-8"))
    if not jobs:
        raise ValueError("Empty jobs list")

    os.chdir(ECHO_REPO)
    if str(ECHO_REPO) not in sys.path:
        sys.path.insert(0, str(ECHO_REPO))

    import librosa
    from moviepy import AudioFileClip, VideoFileClip
    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image
    from safetensors.torch import load_file
    import torch
    from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor

    from infer_flash import get_audio_embed, get_sample_size, loudness_norm
    from src.cache_utils import get_teacache_coefficients
    from src.dist import set_multi_gpus_devices
    from src.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from src.pipeline_wan_fun_inpaint_audio_2512 import WanFunInpaintAudioPipeline
    from src.utils import filter_kwargs, get_image_to_video_latent2, save_videos_grid
    from src.wan_image_encoder import CLIPModel
    from src.wan_text_encoder import WanT5EncoderModel
    from src.wan_transformer3d_audio_2512 import WanTransformerAudioMask3DModel as WanTransformer
    from src.wan_vae import AutoencoderKLWan
    from src.wav2vec2 import Wav2Vec2Model

    t_load = perf_counter()
    weight_dtype = torch.bfloat16
    device = set_multi_gpus_devices(1, 1)
    config = OmegaConf.load("config/config.yaml")

    audio_encoder = Wav2Vec2Model.from_pretrained(str(args.wav2vec_dir), local_files_only=True).to("cpu")
    audio_encoder.feature_extractor._freeze_parameters()
    wav2vec_fe = Wav2Vec2FeatureExtractor.from_pretrained(str(args.wav2vec_dir), local_files_only=True)

    transformer = WanTransformer.from_pretrained(
        os.path.join(str(args.model_name), config["transformer_additional_kwargs"].get("transformer_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )
    state_dict = load_file(str(args.transformer_path))
    state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
    m, u = transformer.load_state_dict(state_dict, strict=False)
    print(f"Loaded EchoMimicV3 Flash transformer (missing={len(m)}, unexpected={len(u)})", flush=True)

    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(str(args.model_name), config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(weight_dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(str(args.model_name), config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(str(args.model_name), config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    ).eval()
    clip_image_encoder = CLIPModel.from_pretrained(
        os.path.join(str(args.model_name), config["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder")),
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
    if args.gpu_memory_mode not in ("none", "off", "full", "") and torch.cuda.is_available():
        pipeline._stage_offload_device = torch.device(device)
    else:
        pipeline.to(device=device)

    coefficients = get_teacache_coefficients(str(args.model_name))
    print(f"Models ready in {perf_counter() - t_load:.1f}s; running {len(jobs)} jobs...", flush=True)

    with torch.no_grad():
        for idx, job in enumerate(jobs, start=1):
            name = job["name"]
            out_path = Path(job["output"])
            if not out_path.is_absolute():
                out_path = ROOT / out_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists() and not args.overwrite:
                print(f"[{idx}/{len(jobs)}] SKIP {name} (exists: {out_path})", flush=True)
                continue

            img_path = Path(job["image"])
            if not img_path.is_absolute():
                img_path = ROOT / img_path
            aud_path = Path(job["audio"])
            if not aud_path.is_absolute():
                aud_path = ROOT / aud_path

            t0 = perf_counter()
            print(f"[{idx}/{len(jobs)}] START {name} -> {out_path.name}", flush=True)

            # Reset TeaCache counter cleanly for each clip
            if coefficients is not None:
                pipeline.transformer.enable_teacache(
                    coefficients, args.steps, 0.1, num_skip_start_steps=5, offload=False
                )

            ref_image = Image.open(img_path).convert("RGB")
            audio_clip = AudioFileClip(str(aud_path))
            vlen = int(job.get("video_length", 81))
            vlen_actual = min(int(audio_clip.duration * args.fps), vlen)
            tcr = vae.config.temporal_compression_ratio
            vlen_actual = int((vlen_actual - 1) // tcr * tcr) + 1 if vlen_actual != 1 else 1

            mel_input, sr = librosa.load(str(aud_path), sr=16000)
            mel_input = loudness_norm(mel_input, sr)
            mel_input = mel_input[: int(vlen_actual / args.fps * sr)]
            audio_feat = get_audio_embed(mel_input, wav2vec_fe, audio_encoder, vlen_actual, sr=16000, fps=args.fps, device="cpu")
            audio_embeds = audio_feat.to(device=device, dtype=weight_dtype)

            win_idx = (torch.arange(5) - 2)
            center = torch.arange(0, vlen_actual, 1).unsqueeze(1) + win_idx.unsqueeze(0)
            center = torch.clamp(center, min=0, max=audio_embeds.shape[0] - 1)
            audio_embeds = audio_embeds[center].unsqueeze(0).to(device=device)

            sample_size = job.get("sample_size", args.sample_size)
            h, w = get_sample_size(ref_image, sample_size)
            in_vid, in_mask, clip_img = get_image_to_video_latent2(ref_image, None, video_length=vlen_actual, sample_size=[h, w])
            gen = torch.Generator(device=device).manual_seed(int(job.get("seed", 43)))

            sample = pipeline(
                job["prompt"],
                num_frames=vlen_actual,
                negative_prompt=job.get("negative_prompt", ""),
                audio_embeds=audio_embeds,
                audio_scale=float(job.get("audio_scale", 1.0)),
                ip_mask=None,
                use_un_ip_mask=False,
                height=h,
                width=w,
                generator=gen,
                neg_scale=1.0,
                neg_steps=0,
                use_dynamic_cfg=False,
                use_dynamic_acfg=False,
                guidance_scale=float(job.get("guidance_scale", 6.0)),
                audio_guidance_scale=float(job.get("audio_guidance_scale", 3.0)),
                num_inference_steps=int(job.get("steps", args.steps)),
                video=in_vid,
                mask_video=in_mask,
                clip_image=clip_img,
                cfg_skip_ratio=0.0,
                shift=5.0,
            ).videos

            tmp_mp4 = out_path.with_suffix(".tmp.mp4")
            save_videos_grid(sample[:, :, :vlen_actual], str(tmp_mp4), fps=args.fps)
            vc = VideoFileClip(str(tmp_mp4))
            ac = audio_clip.subclipped(0, vlen_actual / args.fps)
            vc = vc.with_audio(ac)
            vc.write_videofile(str(out_path), codec="libx264", audio_codec="aac", threads=2, logger=None)
            vc.close()
            audio_clip.close()
            tmp_mp4.unlink(missing_ok=True)
            del sample, in_vid, in_mask, clip_img, audio_embeds
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[{idx}/{len(jobs)}] DONE {name} ({w}x{h}, {vlen_actual}f) in {perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
