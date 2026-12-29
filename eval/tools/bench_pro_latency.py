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

infer_params["sample_steps"] = 2
get_base_data(p, str(portrait), 42, False)
assert len(p.timesteps)==3
long_run = "--stream" in sys.argv
out = out/("stream" if long_run else "latency")
out.mkdir(exist_ok=True)
ref = []
results = {}
first = []
pending = []
transfer = "--copy" in sys.argv
if transfer:
    assert long_run
    out = out/"copy"
    out.mkdir(exist_ok=True)
    host = torch.empty((28,512,512,3),dtype=torch.uint8,pin_memory=True)
    copy_stream = torch.cuda.Stream()
    origin = torch.cuda.Event(enable_timing=True)
def bench(name, count=3):
    print("Starting", name, flush=True)
    frames(pcm[:size], "warm"+name, 0)
    rows = []
    for i in range(count):
        first.clear()
        pending.clear()
        start = perf_counter()
        if transfer:
            origin.record()
        data,w,h,n = frames(pcm[(i%3)*size:(i%3+1)*size],name,i)
        if pending:
            copy_stream.synchronize()
            for offset, event in pending:
                first.append((start+origin.elapsed_time(event)/1000,host[offset:offset+4].numpy()))
        elapsed = perf_counter()-start
        assert (w,h,n)==(512,512,28)
        rgb = np.frombuffer(data,np.uint8).reshape(28,512,512,3)
        if name=="base":
            ref.append(rgb)
        row = dict(seconds=elapsed)
        if i<len(ref):
            row["mae"] = float(np.abs(rgb.astype(np.int16)-ref[i]).mean())
        if first:
            row["first4"] = first[0][0]-start
            row["preview_mae"] = float(np.abs(first[0][1].astype(np.int16)-rgb[:4]).mean())
            if long_run:
                assert len(first)==7
                row["batch_seconds"] = [t-start for t,_ in first]
                assert np.array_equal(np.concatenate([v for _,v in first]),rgb)
        rows.append(row)
        if i==2:
            from PIL import Image
            Image.fromarray(rgb[14]).save(out/(name+".png"))
    results[name] = dict(fps=28*count/sum(r["seconds"] for r in rows),rows=rows)
    print(name,results[name],flush=True)
    (out/"results.json").write_text(json.dumps(results,indent=2))

bench("base")
enc = p.vae.model.encoder
if not long_run:
    enc.forward = torch.compile(enc.forward, dynamic=False)
    bench("encoder")


# Isolate timing barriers to the pipeline function, retaining all stream dependencies.
from types import FunctionType, MethodType
class Proxy:
    def __init__(self, module, **kw):
        self.module = module
        self.__dict__.update(kw)
    def __getattr__(self, name):
        return getattr(self.module,name)

fn = p.generate.__wrapped__
local_torch = Proxy(torch,cuda=Proxy(torch.cuda,synchronize=lambda:None))
p.generate = MethodType(FunctionType(fn.__code__,dict(fn.__globals__,torch=local_torch,print=lambda *a:None)),p)
bench("async" if long_run else "encoder_async")
decode = p.vae.decode
from flash_head.src.pipeline.flash_head_pipeline import match_and_blend_colors_torch
buf = torch.empty((1,3,33,512,512),device=p.device,dtype=p.param_dtype)
preview = False
def streamed(x):
    offset = 0
    for chunk in p.vae.decode_stream(x):
        end = offset+chunk.size(2)
        assert chunk.dtype==buf.dtype
        buf[:,:,offset:end].copy_(chunk)
        if preview and (end==9 or (long_run and end>9)):
            y = match_and_blend_colors_torch(chunk,p.original_color_reference,p.color_correction_strength)
            arr = (((y[0].float()+1)/2).permute(1,2,3,0).clip(0,1)*255).contiguous().byte()
            if transfer:
                copy_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(copy_stream):
                    arr.record_stream(copy_stream)
                    host[offset-5:end-5].copy_(arr,non_blocking=True)
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    pending.append((offset-5,event))
            else:
                first.append((perf_counter(),arr.cpu().numpy()))
        offset = end
    p.vae.model.clear_cache()
    assert offset==33
    return buf
p.vae.decode = streamed
bench("buffer")
preview = True
if long_run:
    bench("stream",27)
    preview = False
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        frames(pcm[:size],"profile",0)
    (out/"operators.txt").write_text(prof.key_averages().table(sort_by="self_cuda_time_total",row_limit=30,max_name_column_width=100))
    raise SystemExit
bench("preview")
preview = False
static = None
def replay(x):
    global static, graph, output
    if static is None:
        static = x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                streamed(static)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=s):
            output = streamed(static)
    static.copy_(x)
    graph.replay()
    return output
p.vae.decode = replay
bench("graph",9)
