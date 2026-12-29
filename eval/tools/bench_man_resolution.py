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
out = out/"resolution"
out.mkdir(exist_ok=True)
side = int(sys.argv[1])
assert side in (512,480,448)
for steps in (2,1):
    name = f"{side}-{steps}"
    infer_params.update(height=side,width=side,sample_steps=steps)
    get_base_data(p,str(portrait),42,False)
    ts = [t.item() for t in p.timesteps]
    assert len(ts)==steps+1 and ts[-1]==0
    print("Warmup",name,ts,flush=True)
    for i in range(2):
        frames(pcm[i*size:(i+1)*size],"warm"+name,i)
    rows, samples = [], []
    for i in range(36):
        chunk = pcm[i%3*size:(i%3+1)*size]
        with redirect_stdout(StringIO()) as log:
            start = perf_counter()
            data,w,h,n = frames(chunk,name,i)
            elapsed = perf_counter()-start
        assert (w,h,n)==(side,side,28)
        rows.append(dict(seconds=elapsed, **timings(log.getvalue(),steps)))
        if i<3 or i>=33:
            samples.append(data)
        if i%9==8:
            print(name,i+1,elapsed,flush=True)
    for suffix,clips in (("",samples[:3]),("-end",samples[3:])):
        (out/f"{name}{suffix}.rgb").write_bytes(b"".join(clips))
    s=np.array([r["seconds"] for r in rows])
    result=dict(name=name,timesteps=ts,fps=28/s.mean(),p95=np.percentile(s,95),worst=s.max(),
                missed30=int(sum(s>28/30)),missed25=int(sum(s>28/25)),rows=rows)
    (out/f"{name}.json").write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!="rows"},flush=True)
