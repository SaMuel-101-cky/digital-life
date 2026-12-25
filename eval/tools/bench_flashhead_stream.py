"""Measure native FlashHead slices and the legacy MP4 path on the local GPU.

Run with the flashhead environment's Python from the repository root.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import uuid
import wave

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from integrations.flashhead.worker import load_renderer, resolve_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lite", "pro"), required=True)
    parser.add_argument("--audio", type=Path, default=ROOT / "test_assets/video/speech.wav")
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--pro-profile", choices=("default", "layout", "vae", "fp8"), default="default")
    parser.add_argument("--use-face-crop", action="store_true")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.model != "pro" and args.pro_profile != "default":
        parser.error("--pro-profile requires --model pro")
    if args.runs < 1:
        parser.error("--runs must be positive")
    audio = args.audio.resolve()
    checkout, portrait, ckpt, wav2vec = resolve_paths(ROOT, args.portrait, None, None)
    args.model_type = args.model
    args.seed = 42
    args.face_crop_output = None
    with wave.open(str(audio), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            parser.error("Audio must be 16 kHz mono PCM16")
        pcm = wav.readframes(min(wav.getnframes(), 16000 * 8))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.chdir(checkout)
    sys.path.insert(0, str(checkout))
    started = perf_counter()
    render, settings, frames = load_renderer(args, portrait, ckpt, wav2vec)
    load_seconds = perf_counter() - started
    if settings["fps"] != 25:
        raise ValueError("Benchmark expects a 25 fps model")
    slice_bytes = settings["slice_len"] * 640 * 2
    results = []
    with TemporaryDirectory() as folder:
        legacy_audio = Path(folder) / "input.wav"
        with wave.open(str(legacy_audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        for run in range(args.runs + 1):
            stream_id = uuid.uuid4().hex
            times = []
            for seq, pos in enumerate(range(0, len(pcm), slice_bytes)):
                start = perf_counter()
                data, width, height, count = frames(pcm[pos:pos + slice_bytes], stream_id, seq)
                times.append(round(perf_counter() - start, 4))
                assert len(data) == width * height * 3 * count
            legacy_start = perf_counter()
            clip = render(legacy_audio, Path(folder))
            legacy_seconds = perf_counter() - legacy_start
            row = dict(warmup=run == 0, slice_seconds=times, native_total_s=round(sum(times), 4),
                       legacy_mp4_s=round(legacy_seconds, 4), legacy_bytes=clip.stat().st_size)
            results.append(row)
            print(json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(model=args.model, settings=settings, load_s=round(load_seconds, 3),
                                           audio_s=len(pcm)/32000, runs=results), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
