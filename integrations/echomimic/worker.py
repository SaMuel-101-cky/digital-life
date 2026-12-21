"""Serve EchoMimic V2 accelerated clip inference from its own Python environment."""
import argparse
import json
import os
from pathlib import Path
import sys
import wave

from integrations.avatar.render_service import serve_renderer

ROOT = Path(__file__).resolve().parents[2]
FPS = 25
SAMPLES_PER_FRAME = 16000 // FPS
MAX_SECONDS = 4
CONTEXT_FRAMES = 12


def load_renderer(args, portrait, pose):
    import cv2
    import numpy as np
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler
    from omegaconf import OmegaConf
    from PIL import Image, ImageOps
    from src.models.pose_encoder import PoseEncoder
    from src.models.unet_2d_condition import UNet2DConditionModel
    from src.models.unet_3d_emo import EMOUNet3DConditionModel
    from src.models.whisper.audio2feature import load_audio_model
    from src.pipelines.pipeline_echomimicv2_acc import EchoMimicV2Pipeline
    from src.utils.dwpose_util import draw_pose_select_v2

    if not torch.cuda.is_available():
        raise RuntimeError("EchoMimic V2 worker requires CUDA")
    device = torch.device(args.device)
    config = OmegaConf.load(args.config)
    settings = OmegaConf.load(config.inference_config)
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[config.weight_dtype]
    vae = AutoencoderKL.from_pretrained(config.pretrained_vae_path, local_files_only=True)
    reference = UNet2DConditionModel.from_pretrained(
        config.pretrained_base_model_path, subfolder="unet", local_files_only=True)
    reference.load_state_dict(torch.load(config.reference_unet_path, map_location="cpu", weights_only=True))
    denoising = EMOUNet3DConditionModel.from_pretrained_2d(
        config.pretrained_base_model_path, config.motion_module_path, subfolder="unet",
        unet_additional_kwargs=settings.unet_additional_kwargs)
    denoising.load_state_dict(torch.load(config.denoising_unet_path, map_location="cpu", weights_only=True),
                             strict=False)
    # The inference driver uses these three conditioned models for every segment.
    locator = PoseEncoder(320, conditioning_channels=3, block_out_channels=(16, 32, 96, 256))
    locator.load_state_dict(torch.load(config.pose_encoder_path, map_location="cpu", weights_only=True))
    for model in (vae, reference, denoising, locator):
        model.eval().to(device=device, dtype=dtype)
    pipe = EchoMimicV2Pipeline(
        vae=vae, reference_unet=reference, denoising_unet=denoising, pose_encoder=locator,
        audio_guider=load_audio_model(model_path=config.audio_model_path, device=device),
        scheduler=DDIMScheduler(**OmegaConf.to_container(settings.noise_scheduler_kwargs)),
    )
    pipe.to(device, dtype=dtype)
    pipe.set_progress_bar_config(disable=True)

    size = args.size
    image = ImageOps.pad(Image.open(portrait).convert("RGB"), (size, size), color=(0, 0, 0))
    # Pose coordinates in the bundled demo are stored on a 768-square canvas.
    prepared_poses = []
    for index in range(FPS * MAX_SECONDS):
        landmarks = np.load(pose / f"{index}.npy", allow_pickle=True).item()
        height, width, top, bottom, left, right = landmarks["draw_pose_params"]
        canvas = np.zeros((768, 768, 3), dtype=np.uint8)
        skeleton = draw_pose_select_v2(landmarks, height, width, ref_w=800)
        canvas[top:bottom, left:right] = np.transpose(skeleton, (1, 2, 0))
        prepared_poses.append(cv2.resize(canvas, (size, size)))
    poses = torch.from_numpy(np.stack(prepared_poses)).permute(3, 0, 1, 2).unsqueeze(0)

    def render(audio, folder):
        with wave.open(str(audio), "rb") as stream:
            pcm = stream.readframes(stream.getnframes())
        # Pad very short input to the default context size and trim the result to speech duration.
        frames = (len(pcm) // 2 + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME
        inference_frames = max(frames, CONTEXT_FRAMES)
        padded = folder / "echo-input.wav"
        with wave.open(str(padded), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(pcm.ljust(inference_frames * SAMPLES_PER_FRAME * 2, b"\0"))
        generated = pipe(
            image, str(padded), poses[:, :, :inference_frames].to(device=device, dtype=dtype) / 255,
            size, size, inference_frames, args.steps, 1.0,
            generator=torch.Generator(device=device).manual_seed(args.seed),
            audio_sample_rate=16000, fps=FPS, context_frames=CONTEXT_FRAMES, context_overlap=3,
        ).videos[0, :, :frames]
        if generated.shape[1] != frames:
            raise ValueError(f"EchoMimic rendered {generated.shape[1]} of {frames} frames")
        output = folder / "echo.mp4"
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (size, size))
        if not writer.isOpened():
            raise RuntimeError("Cannot encode EchoMimic clip with OpenCV")
        try:
            for rgb in (generated.permute(1, 2, 3, 0).clamp(0, 1) * 255).byte().cpu().numpy():
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        return output

    return render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=ROOT)
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--pose", type=Path, help="Directory containing the numbered EchoMimic pose files")
    parser.add_argument("--config", type=Path, default=Path("configs/prompts/infer_acc.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=9872)
    parser.add_argument("--size", type=int, choices=(384, 512, 768), default=512)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--check", action="store_true", help="Validate paths without loading the models")
    args = parser.parse_args()
    if args.steps < 1 or not args.device.startswith("cuda"):
        parser.error("EchoMimic needs a CUDA device and at least one inference step")
    root = args.local_root.resolve()
    checkout = root / "local_models/repos/avatar_animation/echomimic_v2"
    portrait = (args.portrait or root / "test_assets/video/portrait.png").resolve()
    pose = (args.pose or checkout / "assets/halfbody_demo/pose/01").resolve()
    args.config = (checkout / args.config).resolve()
    if not checkout.is_dir():
        parser.error(f"Missing checkout: {checkout}")
    required = [portrait, args.config] + [pose / f"{index}.npy" for index in range(FPS * MAX_SECONDS)]
    missing = next((file for file in required if not file.is_file()), None)
    if missing:
        parser.error(f"Missing input: {missing}")
    if args.check:
        print(json.dumps({"portrait": str(portrait), "pose": str(pose),
                          "config": str(args.config), "weights_loaded": False}))
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.chdir(checkout)
    sys.path.insert(0, str(checkout))
    serve_renderer(args.port, "echomimic_v2", portrait, MAX_SECONDS, load_renderer(args, portrait, pose),
                   renderer="acc", settings={"size": args.size, "steps": args.steps})


if __name__ == "__main__":
    main()
