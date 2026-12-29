"""Compare Pro backends on identical native slices without restarting the model."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import wave
from time import perf_counter
import json

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from integrations.flashhead.worker import load_renderer, resolve_paths


def main():
    from integrations.flashhead.profile import prepare_acceleration
    prepare_acceleration(root)
    import numpy as np
    folder = root / "outputs/benchmarks/flashhead-pro-acceleration"
    folder.mkdir(parents=True, exist_ok=True)
    checkout, portrait, ckpt, wav = resolve_paths(root, None, None, None)
    os.environ.update(HF_HUB_OFFLINE="1", FLASHHEAD_LOSSY_ACCEL="0")
    os.chdir(checkout)
    sys.path.insert(0, str(checkout))
    args = SimpleNamespace(model_type="pro", seed=42, no_compile=True,
                           use_face_crop=False, face_crop_output=None)
    models = []
    _, settings, frames = load_renderer(args, portrait, ckpt, wav, inspect_pipeline=models.append)
    pipeline = models.pop()
    from flash_head.src.modules import flash_head_model as model
    with wave.open(str(root / "test_assets/video/speech.wav"), "rb") as source:
        pcm = source.readframes(settings["slice_len"] * 640 * 3)
    size = settings["slice_len"] * 1280
    results = {}
    reference = []
    def test(name):
        print("BENCH", name)
        frames(pcm[:size], "warm", 0)
        timings, errors = [], []
        for i in range(3):
            start = perf_counter()
            data, w, h, n = frames(pcm[i*size:(i+1)*size], "trial", i)
            timings.append(round(perf_counter()-start, 4))
            x = np.frombuffer(data, np.uint8)
            assert n == settings["slice_len"] and x.std() > 1
            if name == "sdpa":
                reference.append(x)
            errors.append(round(float(np.abs(x.astype(np.int16)-reference[i]).mean()), 3))
        results[name] = dict(seconds=timings, fps=round(3*n/sum(timings), 2), rgb_mae=errors)
        print("RESULT", name, results[name])
        (folder/"pro.json").write_text(json.dumps(results, indent=2))
    from integrations.flashhead.acceleration import apply_layout, enable_decoder
    from integrations.flashhead.fp8 import enable_fp8
    if not (model.SAGE_ATTN_AVAILABLE and model.FUSED_RMSNORM_ROPE_AVAILABLE):
        raise RuntimeError("SageAttention and fused RoPE are required for the full comparison")
    model.SAGE_ATTN_AVAILABLE = False
    model.FLASH_ATTN_2_AVAILABLE = model.FLASH_ATTN_3_AVAILABLE = False
    test("sdpa")
    model.SAGE_ATTN_AVAILABLE = True
    test("sage")
    model.USE_LOSSY_ACCEL = True
    test("fused")
    apply_layout(pipeline.vae.model)
    test("layout")
    enable_decoder(pipeline.vae.model)
    test("vae")
    print("FP8 layers", enable_fp8(pipeline.model))
    test("fp8")


if __name__ == "__main__":
    main()
