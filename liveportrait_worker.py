"""Run inside the FasterLivePortrait environment and serve one local portrait."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--faster-root", type=Path, required=True)
    parser.add_argument("--portrait", type=Path, required=True)
    parser.add_argument("--config", default="configs/onnx_infer.yaml")
    parser.add_argument("--port", type=int, default=9871)
    args = parser.parse_args()
    portrait = args.portrait.resolve(strict=True)
    root = args.faster_root.resolve(strict=True)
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

    config = OmegaConf.load(args.config)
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
