"""Benchmark WSL Pro in fresh processes so import-time model flags stay isolated."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
import wave

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROFILES = ("sdpa", "flash", "sage", "lossy", "flash-lossy")


EXTRA = ("graph", "compile", "sage2", "sage2-graph", "compile-graph", "sage2-compile", "sage2-compile-graph")


def timings(log, steps=4):
    def values(label, count):
        samples = re.findall(re.escape("[generate] " + label + ": ") + r"([0-9.e+-]+)s", log)
        if len(samples) != count:
            raise ValueError(f"Expected {count} timings for {label}, got {samples}")
        return round(sum(map(float, samples)), 5)
    return dict(denoise_s=values("model denoise per step", steps),
                decode_s=values("decode video frames", 1),
                motion_s=values("encode motion frames", 1))


def measure(profile, out):
    lossy = profile in ("lossy", "flash-lossy") + EXTRA
    if profile.startswith("sage2"):
        sys.path.insert(0, str(Path.home()/".cache/soulx-pro/sage2"))
        from importlib.metadata import version
        assert version("sageattention").startswith("2.")
    os.environ.update(FLASHHEAD_LOSSY_ACCEL=str(int(lossy)), HF_HUB_OFFLINE="1")
    import numpy as np
    import torch
    from PIL import Image
    from integrations.flashhead.worker import load_renderer, resolve_paths

    repo, portrait, ckpt, wav = resolve_paths(ROOT, None, None, None)
    from integrations.flashhead.wsl_cache import checkpoint
    ckpt = checkpoint(ckpt)
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from flash_head.src.modules import flash_head_model as model
    from flash_head.src.pipeline import flash_head_pipeline as pipe
    if profile.startswith("flash") and not model.FLASH_ATTN_2_AVAILABLE:
        raise RuntimeError("FlashAttention 2 unavailable")
    if profile in ("sage", "lossy") + EXTRA and not model.SAGE_ATTN_AVAILABLE:
        raise RuntimeError("SageAttention unavailable")
    model.SAGE_ATTN_AVAILABLE = profile in ("sage", "lossy") + EXTRA
    model.FLASH_ATTN_3_AVAILABLE = False
    model.FLASH_ATTN_2_AVAILABLE = profile.startswith("flash")
    assert pipe.USE_LOSSY_ACCEL == lossy
    args = SimpleNamespace(model_type="pro", seed=42, no_compile=True,
                           use_face_crop=False, face_crop_output=None)
    models = []
    started = perf_counter()
    _, settings, frames = load_renderer(args, portrait, ckpt, wav, inspect_pipeline=models.append)
    load_s = perf_counter() - started
    pipeline = models.pop()
    fp8 = sum(type(m).__name__ == "FP8Linear" for m in pipeline.model.modules())
    vae = sum(bool(getattr(m, "fp16_accum", False)) for m in pipeline.vae.model.modules())
    if lossy and not (fp8 and vae and model.FUSED_RMSNORM_ROPE_AVAILABLE):
        raise RuntimeError("Incomplete upstream acceleration")
    with wave.open(str(ROOT / "test_assets/video/speech.wav"), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        size = settings["slice_len"] * 1280
        pcm = f.readframes(3 * size // 2)
        assert len(pcm) == 3 * size
    from integrations.flashhead.dit_runtime import configure
    configure(pipeline.model, "compile" in profile, "graph" in profile)
    variant = os.getenv("VAE_BENCH", "")
    if variant:
        assert profile == "sage2-compile" and variant in ("ref", "inductor", "trt", "parallel", "inductor-parallel")
        profile += "-" + variant
        decoder = pipeline.vae.model.decoder
        if variant.startswith("inductor"):
            decoder.forward = torch.compile(decoder.forward, dynamic=False)
        if variant == "trt":
            from vae_experiment import install_trt
            install_trt(decoder)
        if variant.endswith("parallel"):
            from vae_experiment import Replay
            replay = Replay(pipeline)
    start = perf_counter()
    frames(pcm[:size], "warm", 0)
    warm = perf_counter()-start
    rows = []
    for i in range(3):
        with redirect_stdout(StringIO()) as captured:
            start = perf_counter()
            data, w, h, n = frames(pcm[i*size:(i+1)*size], "measure", i)
            elapsed = perf_counter() - start
        assert n == 28 and w == h == 512
        row = dict(seconds=round(elapsed, 5), **timings(captured.getvalue()))
        rgb = np.frombuffer(data, np.uint8).reshape(n, h, w, 3)
        if variant == "ref":
            np.save(out / f"vae-ref-{i}.npy", rgb)
        elif variant:
            diff = rgb.astype(np.float32) - np.load(out / f"vae-ref-{i}.npy")
            row["ref_mae"] = float(np.abs(diff).mean())
            row["ref_psnr"] = float(10*np.log10(255**2/(diff**2).mean())) if diff.any() else None
        if rgb.std() < 1:
            raise ValueError("Degenerate video")
        if profile == "lossy":
            np.save(out / f"lossy-{i}.npy", rgb)
        if profile in EXTRA:
            row["lossy_mae"] = float(np.abs(rgb.astype(np.float32)-np.load(out/f"lossy-{i}.npy")).mean())
        ref = out / f"sdpa-{i}.npy"
        if profile == "sdpa":
            np.save(ref, rgb)
        else:
            delta = rgb.astype(np.float32) - np.load(ref)
            row["mae"] = round(float(np.abs(delta).mean()), 3)
            mse = float((delta ** 2).mean())
            row["psnr_db"] = round(float(10*np.log10(255**2/mse)), 3) if mse else None
        Image.fromarray(rgb[n//2]).save(out / f"{profile}-{i}.png")
        rows.append(row)
    result = dict(profile=profile, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  warm_s=round(warm, 3), load_s=round(load_s, 2), ckpt=str(ckpt),
                  fp8_layers=fp8, vae_fp16_layers=vae, slices=rows,
                  fps=round(28/mean(r["seconds"] for r in rows), 2))
    # Gross corruption check calibrated only for this fixed benchmark fixture.
    result["suspect_output"] = any(r.get("lossy_mae", 0) > 25 for r in rows)
    if variant.endswith("parallel"):
        result["replay"] = replay.compare()
        result["shortcut_serial"], a = replay.shortcut(pipeline, out, False, variant)
        result["shortcut_parallel"], b = replay.shortcut(pipeline, out, True, variant)
        result["identical_schedule_outputs"] = all(np.array_equal(x, y) for x, y in zip(a, b))
    (out / f"{profile}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    if result["suspect_output"]:
        raise RuntimeError("Large deviation from lossy baseline. Inspect PNGs before using FPS.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES + EXTRA)
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if args.profile:
        measure(args.profile, folder)
    else:
        failed = []
        for name in PROFILES:
            with (folder / f"{name}.log").open("w") as log:
                rc = subprocess.call([sys.executable, "-B", "-u", __file__, "--out", str(folder),
                                      "--profile", name], stdout=log, stderr=subprocess.STDOUT)
            print(name, rc, flush=True)
            if rc:
                failed.append(name)
                if name == "sdpa":
                    break
        if failed:
            raise SystemExit(f"Failed profiles: {failed}")
