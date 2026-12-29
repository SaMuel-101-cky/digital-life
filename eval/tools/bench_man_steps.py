"""Compare native Pro schedules and an evenly spaced 3-step control."""
from bench_flashhead_wsl import ROOT, Path, os, sys, wave, json, SimpleNamespace, timings, perf_counter, redirect_stdout, StringIO

out = ROOT/"outputs/benchmarks/flashhead-pro-wsl/man-steps"
sys.path.insert(0, str(Path.home()/".cache/soulx-pro/sage2"))
os.environ["FLASHHEAD_LOSSY_ACCEL"] = "1"
import numpy as np
import torch
from integrations.flashhead.worker import load_renderer, resolve_paths
from integrations.flashhead.wsl_cache import checkpoint
repo, portrait, ckpt, wav = resolve_paths(ROOT, out/"input.png", None, None)
os.chdir(repo)
sys.path.insert(0, str(repo))
args = SimpleNamespace(model_type="pro", seed=42, no_compile=True, attention="sage2",
                       use_face_crop=False, face_crop_output=None, compile_decoder=True, compile_dit=True)
models = []
_, settings, frames = load_renderer(args, portrait, checkpoint(ckpt), wav, inspect_pipeline=models.append)
p = models.pop()
from flash_head.inference import infer_params, get_base_data
from flash_head.src.pipeline.flash_head_pipeline import timestep_transform
size = 28*1280
with wave.open(str(ROOT/"test_assets/video/speech.wav")) as f:
    assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000,1,2)
    pcm = f.readframes(3*size//2)
    assert len(pcm)==3*size
results = {}
for name in ["4","3","2","3even"]:
    steps = int(name[0])
    if name == "3even":
        p.timesteps = [timestep_transform(torch.tensor([v], device=p.device), shift=infer_params["sample_shift"])
                       for v in (1000.,2000/3,1000/3,0.)]
    elif steps != 4:
        infer_params["sample_steps"] = steps
        get_base_data(p, str(portrait), 42, False)
    ts = [t.item() for t in p.timesteps]
    print(name,ts,flush=True)
    frames(pcm[:size], "warm"+name, 0)
    rows = []
    with (out/f"{name}.rgb").open("wb") as file:
        for i in range(3):
            with redirect_stdout(StringIO()) as log:
                start = perf_counter()
                data,w,h,n = frames(pcm[i*size:(i+1)*size],name,i)
                elapsed = perf_counter()-start
            assert (w,h,n)==(512,512,28)
            rows.append(dict(seconds=elapsed, **timings(log.getvalue(),steps)))
            file.write(data)
    results[name] = dict(timesteps=ts, slices=rows, fps=84/sum(r["seconds"] for r in rows))
    print(name,results[name]["fps"],flush=True)
    (out/"stats.json").write_text(json.dumps(results,indent=2))
