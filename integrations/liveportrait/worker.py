"""Run inside the FasterLivePortrait environment and serve one local portrait."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import wave

from integrations.avatar.render_service import serve_renderer


REPO = Path(__file__).resolve().parents[2]

def resolve_paths(local_root, faster_root, portrait, config):
    local_root = local_root.resolve()
    root = (faster_root or local_root / "local_models/repos/avatar_animation/FasterLivePortrait").resolve()
    portrait = (portrait or local_root / "test_assets/video/portrait.png").resolve()
    if config is None:
        config = REPO / "integrations/liveportrait/onnx_infer_opset20.yaml"
    elif not config.is_absolute():
        config = root / config
    return root, portrait, config.resolve()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--faster-root", type=Path)
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--renderer", choices=("config", "torch"), default="config",
                        help="Use the configured renderer or the native LivePortrait CUDA renderer")
    parser.add_argument("--check", action="store_true", help="Check paths only; does not load or validate model weights")
    parser.add_argument("--warmup", action="store_true", help="Render a short clip before reporting ready")
    parser.add_argument("--prepare-motion", nargs=2, type=Path, metavar=("WAV", "VIDEO"))
    parser.add_argument("--eye-lock", action="store_true", help="Keep source eye expression points")
    parser.add_argument("--lip-gain", type=float, default=1.0, help="Scale lip expression variation per segment (0 to 3)")
    parser.add_argument("--pose-weight", type=float, default=1.0, help="Driving rotation weight (0 to 1)")
    parser.add_argument("--fusion-url", default="", help="Local persistent MuseTalk fusion service URL")
    parser.add_argument("--port", type=int, default=9871)
    args = parser.parse_args()
    if args.prepare_motion:
        if args.fusion_url:
            parser.error("Offline motion requires neutral lips, without fusion")
        args.prepare_motion = [p.resolve() for p in args.prepare_motion]
    if not 0 <= args.lip_gain <= 3 or not 0 <= args.pose_weight <= 1:
        parser.error("--lip-gain must be in [0, 3] and --pose-weight in [0, 1]")
    root, portrait, config_path = resolve_paths(args.local_root, args.faster_root, args.portrait, args.config)
    if not root.is_dir() or not portrait.is_file() or not config_path.is_file():
        parser.error("FasterLivePortrait checkout, portrait or config does not exist")
    native_root = args.local_root.resolve() / "local_models/repos/avatar_animation/LivePortrait"
    if args.renderer == "torch":
        weights = native_root / "pretrained_weights/liveportrait/base_models"
        for file in (native_root / "src/modules/__init__.py", native_root / "src/config/models.yaml",
                     weights / "warping_module.pth", weights / "spade_generator.pth"):
            if not file.is_file():
                parser.error(f"Missing native LivePortrait resource: {file}")
    if args.check:
        print(json.dumps({"faster_root": str(root), "portrait": str(portrait), "config": str(config_path),
                          "renderer": args.renderer, "weights_loaded": False}))
        return
    os.chdir(root)
    os.environ["HF_HUB_OFFLINE"] = "1"

    import sys
    sys.path.insert(0, str(root))
    import torch
    from omegaconf import OmegaConf
    from src.pipelines import gradio_live_portrait_pipeline as liveportrait

    import soundfile
    from types import SimpleNamespace
    from src.pipelines import joyvasa_audio_to_motion_pipeline as joyvasa

    def load_wav(path):
        samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(samples.T.copy()), rate

    # This worker receives PCM WAV. Decode it without TorchCodec's FFmpeg DLLs.
    joyvasa.torchaudio = SimpleNamespace(load=load_wav, functional=joyvasa.torchaudio.functional)
    config = OmegaConf.load(config_path)
    config.infer_params.flag_pasteback = True
    config.infer_params.flag_relative_motion = False
    if args.renderer == "torch":
        from integrations.liveportrait.torch_renderer import TorchWarpingSpade

        # The stock pipeline uses the same predict() contract for the warping stage.
        config.models.pop("warping_spade")
        native_renderer = TorchWarpingSpade(native_root)
    pipeline = liveportrait.GradioLivePortraitPipeline(config)
    renderer = args.renderer
    if renderer == "torch":
        pipeline.model_dict["warping_spade"] = native_renderer
    else:
        renderer = str(config.models.warping_spade.predict_type)
    print(f"LivePortrait renderer: {renderer}", flush=True)
    if not pipeline.prepare_source(str(portrait)):
        raise RuntimeError("FasterLivePortrait could not detect a face in the portrait")

    checkpoint_args = [argparse.Namespace, (type(portrait), "pathlib.PosixPath")]
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    with (safe_globals(checkpoint_args) if safe_globals else nullcontext()):
        motion = joyvasa.JoyVASAAudio2MotionPipeline(
            motion_model_path=config.joyvasa_models.motion_model_path,
            audio_model_path=config.joyvasa_models.audio_model_path,
            motion_template_path=config.joyvasa_models.motion_template_path,
            cfg_mode=config.infer_params.cfg_mode, cfg_scale=config.infer_params.cfg_scale)

    def render(audio, folder):
        # LiveTalking sends the original TTS PCM, so the worker only writes video.
        driving = folder / "motion.pkl"
        sequence = motion.gen_motion_sequence(str(audio))
        if args.eye_lock or args.lip_gain != 1 or args.pose_weight != 1:
            from integrations.liveportrait.motion_controls import control_motion
            source = pipeline.src_infos[0][0]
            sequence = control_motion(sequence, source[0], source[2], eye_lock=args.eye_lock,
                                      lip_gain=args.lip_gain, pose_weight=args.pose_weight)
        if args.fusion_url or args.prepare_motion:
            from integrations.liveportrait.motion_controls import LIP_POINTS
            source_exp = pipeline.src_infos[0][0][0]["exp"]
            for frame in sequence["motion"]:
                frame["exp"][:, LIP_POINTS, :] = source_exp[:, LIP_POINTS, :]
        with driving.open("wb") as output:
            pickle.dump(sequence, output)
        video, _, _ = pipeline.run_pickle_driving(str(driving), str(portrait), save_dir=str(folder))
        if args.fusion_url:
            from urllib.request import Request, urlopen
            video = Path(video).resolve()
            fused = folder.resolve() / "fused.mp4"
            payload = json.dumps({"video": str(video), "audio": str(audio.resolve()),
                                  "output": str(fused)}).encode()
            request = Request(args.fusion_url.rstrip("/") + "/render", data=payload,
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=240) as response:
                print(f"Fusion: {response.read().decode()}", flush=True)
            return fused
        return Path(video)

    if args.prepare_motion:
        import shutil
        audio, destination = args.prepare_motion
        with TemporaryDirectory() as folder:
            shutil.copyfile(render(audio, Path(folder)), destination)
        return
    if args.warmup:
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            audio = folder / "warmup.wav"
            with wave.open(str(audio), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\0" * 16000)
            if not render(audio, folder).stat().st_size:
                raise RuntimeError("LivePortrait warm-up returned an empty clip")

    settings = {"eye_lock": args.eye_lock, "lip_gain": args.lip_gain, "pose_weight": args.pose_weight}
    if args.fusion_url:
        settings["fusion"] = "musetalk_v15_neutral_lips"
        settings["fusion_url"] = args.fusion_url
    serve_renderer(args.port, "liveportrait", portrait, 12, render, renderer=renderer, settings=settings)


if __name__ == "__main__":
    main()
