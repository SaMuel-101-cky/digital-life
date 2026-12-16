"""Local MuseTalk batch sweep. No LLM, transport or TTS time included."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("avatar")
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root / "LiveTalking")
    sys.path[:0] = [os.getcwd(), str(root)]
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    import numpy as np
    import registry  # Resolve LiveTalking utils before MuseTalk adds its own utils.py.
    from avatars import musetalk_avatar as muse
    from realtime_muse import MuseBatches, prepare_model
    vae, unet, pe, steps, processor = muse.load_model()
    if args.channels_last:
        unet.model.to(memory_format=torch.channels_last)
        vae.vae.to(memory_format=torch.channels_last)
    avatar = SimpleNamespace(vae=vae, unet=unet, pe=pe, timesteps=steps, audio_processor=processor,
                             input_latent_list_cycle=muse.load_avatar(args.avatar)[-1])
    samples = np.random.default_rng(42).normal(0, 0.05, 21760).astype("float32")
    with torch.inference_mode():
        prepare_model((vae, unet, pe, steps, processor), 4, False)
        engine = MuseBatches(avatar)
        chunks = engine.encode(samples, 24, 10)
        original = processor.audio2feat(samples)
        expected = np.stack([original[6+i*2:16+i*2].reshape(-1,384) for i in range(24)])
        np.testing.assert_allclose(chunks.cpu().numpy(), expected, rtol=.01, atol=.01)
        for size in (1, 2, 4, 8):
            avatar.batch_size = size
            original_frames = muse.MuseReal.inference_batch(avatar, 0, expected[:size])
            if args.graph:
                engine.runner.capture(size)
            actual = engine.predict(chunks, list(range(size)), 0)
            np.testing.assert_allclose(actual, original_frames, rtol=0, atol=1)
            times = []
            for i in range(args.runs + 2):
                before = perf_counter()
                frames = engine.predict(chunks, list(range(size)), i)
                torch.cuda.synchronize()
                if i >= 2:
                    times.append(perf_counter() - before)
                assert len(frames) == size
            print(json.dumps(dict(batch=size, median_ms=round(median(times)*1000, 2),
                                  fps=round(size/median(times), 2), max_ms=round(max(times)*1000, 2))), flush=True)


if __name__ == "__main__":
    main()
