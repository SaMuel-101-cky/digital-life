"""Run inside the FasterLivePortrait environment and serve one local portrait."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback


REPO = Path(__file__).resolve().parent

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
    parser.add_argument("--check", action="store_true", help="Check paths only; does not load or validate model weights")
    parser.add_argument("--port", type=int, default=9871)
    args = parser.parse_args()
    root, portrait, config_path = resolve_paths(args.local_root, args.faster_root, args.portrait, args.config)
    if not root.is_dir() or not portrait.is_file() or not config_path.is_file():
        parser.error("FasterLivePortrait checkout, portrait or config does not exist")
    if args.check:
        print(json.dumps({"faster_root": str(root), "portrait": str(portrait), "config": str(config_path), "weights_loaded": False}))
        return
    os.chdir(root)

    import sys
    sys.path.insert(0, str(root))
    import torch
    from omegaconf import OmegaConf
    from src.pipelines.gradio_live_portrait_pipeline import GradioLivePortraitPipeline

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
    pipeline = GradioLivePortraitPipeline(config)
    if not pipeline.prepare_source(str(portrait)):
        raise RuntimeError("FasterLivePortrait could not detect a face in the portrait")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            if self.path != "/render":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 44 < size <= 400_000:
                self.send_error(400, "Expected a mono PCM WAV of up to 12 seconds")
                return
            try:
                self.connection.settimeout(10)
                with TemporaryDirectory() as folder:
                    audio = Path(folder) / "speech.wav"
                    audio.write_bytes(self.rfile.read(size))
                    checkpoint_args = [argparse.Namespace, (type(portrait), "pathlib.PosixPath")]
                    with torch.serialization.safe_globals(checkpoint_args):
                        video, _, _ = pipeline.run_audio_driving(
                            str(audio), str(portrait), save_dir=folder
                        )
                    payload = Path(video).read_bytes()
            except Exception:
                traceback.print_exc()
                self.send_error(500, "FasterLivePortrait inference failed")
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"FasterLivePortrait worker listening on 127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
