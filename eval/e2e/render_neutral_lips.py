"""Render a LivePortrait base with source lip expression for mouth fusion."""
import argparse
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--portrait", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    root, portrait, driving, audio, out = (p.resolve() for p in
                                          (args.root, args.portrait, args.motion, args.audio, args.output))
    out.mkdir(parents=True, exist_ok=True)
    faster = root / "local_models/repos/avatar_animation/FasterLivePortrait"
    sys.path[:0] = [str(root), str(faster)]
    os.chdir(faster)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from omegaconf import OmegaConf
    from src.pipelines import gradio_live_portrait_pipeline as liveportrait
    from integrations.liveportrait.torch_renderer import TorchWarpingSpade
    from integrations.liveportrait.motion_controls import LIP_POINTS

    config = OmegaConf.load(root / "integrations/liveportrait/onnx_infer_opset20.yaml")
    config.infer_params.flag_pasteback = True
    config.infer_params.flag_relative_motion = False
    config.models.pop("warping_spade")
    renderer = TorchWarpingSpade(root / "local_models/repos/avatar_animation/LivePortrait")
    pipeline = liveportrait.GradioLivePortraitPipeline(config)
    pipeline.model_dict["warping_spade"] = renderer
    if not pipeline.prepare_source(str(portrait)):
        raise RuntimeError("Could not prepare portrait")
    source = pipeline.src_infos[0][0][0]["exp"]
    # Only load locally produced, trusted motion files.
    with driving.open("rb") as stream:
        sequence = pickle.load(stream)
    for frame in sequence["motion"]:
        frame["exp"][:, LIP_POINTS, :] = source[:, LIP_POINTS, :]
    path = out / "neutral_motion.pkl"
    with path.open("wb") as stream:
        pickle.dump(sequence, stream)
    video, _, _ = pipeline.run_pickle_driving(str(path), str(portrait), save_dir=str(out))
    subprocess.run([args.ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-threads", "4",
                    "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", "-movflags", "+faststart", str(out / "neutral_base.mp4")], check=True)


if __name__ == "__main__":
    main()
