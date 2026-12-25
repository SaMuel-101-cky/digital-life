"""Isolated WSL experiments. Replay uses saved conditioning, never live feedback."""
from pathlib import Path
import sys
import time
import torch


class Replay:
    def __init__(self, pipeline):
        self.steps, self.latents = [], []
        self.model = pipeline.model.forward
        self.decode = pipeline.vae.decode

        def record(**kw):
            self.steps.append({k: v.clone() for k, v in kw.items()})
            return self.model(**kw)

        def capture(x):
            self.latents.append(x.clone())
            return self.decode(x)

        pipeline.model.forward = record
        pipeline.vae.decode = capture

    @torch.inference_mode()
    def compare(self):
        stream = torch.cuda.Stream()
        assert len(self.steps) == 16 and len(self.latents) == 4

        def run(i, overlap):
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.cuda.stream(stream if overlap else torch.cuda.current_stream()):
                video = self.decode(self.latents[i])
            pred = [self.model(**kw)[0] for kw in self.steps[4*i+4:4*i+8]]
            torch.cuda.synchronize()
            return time.perf_counter()-start, [video, *pred]

        run(1, True)
        rows = []
        for i in [1, 2, 2, 1]:
            a, b = (False, True) if len(rows)%2 == 0 else (True, False)
            t, x = run(i, a)
            u, y = run(i, b)
            rows.append(dict(serial=u if a else t, parallel=t if a else u,
                             max_abs=[(v-w).abs().max().item() for v,w in zip(x,y)]))
        return rows

    @torch.inference_mode()
    def shortcut(self, p, out, parallel, variant):
        """Approximate feedback via latent tail. Audio embeddings are precomputed."""
        import numpy as np
        from PIL import Image
        from flash_head.src.pipeline.flash_head_pipeline import match_and_blend_colors_torch
        p.reset_person_name()
        gen = torch.Generator(device=p.device).manual_seed(42)
        main = torch.cuda.current_stream()
        other = torch.cuda.Stream() if parallel else main
        frames = []
        motion = p.latent_motion_frames
        tail = (p.motion_frames_num-1)//p.config.vae_stride[0]+1
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(1, 4):
            x = torch.randn(self.latents[i].shape, device=p.device, dtype=p.param_dtype, generator=gen)
            for j in range(4):
                x[:, :motion.size(1)] = motion
                kw = self.steps[4*i+j]
                pred = self.model(**dict(kw, x=x.unsqueeze(0)))[0]
                a, b = [(t[:, None, None, None]/p.num_timesteps).to(p.param_dtype)
                        for t in p.timesteps[j:j+2]]
                x = (1-b)*(x-pred*a)+b*torch.randn(x.size(), dtype=x.dtype, device=x.device, generator=gen)
            x[:, :motion.size(1)] = motion
            motion = x[:, -tail:].clone()
            other.wait_stream(main)
            x.record_stream(other)
            with torch.cuda.stream(other):
                y = self.decode(x)
                if p.color_correction_strength > 0:
                    y = match_and_blend_colors_torch(y, p.original_color_reference, p.color_correction_strength)
                y = y[0].float()[:, p.motion_frames_num:]
                frames.append((((y+1)/2).permute(1,2,3,0).clip(0,1)*255).byte().contiguous())
        torch.cuda.synchronize()
        rgb = [v.cpu().numpy() for v in frames]
        elapsed = time.perf_counter()-start
        errors = []
        for i, arr in enumerate(rgb):
            ref = np.load(out/f"vae-ref-{i}.npy")
            delta = arr.astype(np.float32)-ref
            errors.append(float(np.abs(delta).mean()))
            if parallel:
                Image.fromarray(arr[14]).save(out/f"{variant}-shortcut-{i}.png")
        return dict(seconds=elapsed, fps=84/elapsed, mae=errors), rgb


class ExportDecoder(torch.nn.Module):
    def __init__(self, decoder, cache):
        super().__init__()
        import copy
        self.net = copy.deepcopy(decoder).half().eval()
        for layer in self.net.modules():
            if isinstance(layer, torch.nn.Upsample) and layer.mode == "nearest-exact":
                assert layer.scale_factor == (2., 2.)
                layer.mode = "nearest"  # identical mapping for integer 2x
            if hasattr(layer, "channels_last"):
                layer.channels_last = False
            if hasattr(layer, "fp16_accum"):
                layer.fp16_accum = False
        self.pattern = [None if torch.is_tensor(v) else v for v in cache]
        self.keys = [i for i,v in enumerate(cache) if torch.is_tensor(v)]

    def forward(self, x, *inputs):
        cache = list(self.pattern)
        for i, value in zip(self.keys, inputs):
            cache[i] = value
        y = self.net(x, cache, [0])
        return (y, *(v for v in cache if torch.is_tensor(v)))


class Engine:
    def __init__(self, path):
        import tensorrt_libs
        import tensorrt_bindings as trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(self.logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse_from_file(str(path)):
            raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2<<30)
        config.builder_optimization_level = 2
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT build failed")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        self.ctx = self.engine.create_execution_context()
        self.outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            assert self.engine.get_tensor_dtype(name) == trt.float16
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                self.outputs[name] = tuple(self.engine.get_tensor_shape(name))

    def run(self, inputs):
        tensors = {f"in{i}": t.half().contiguous() for i,t in enumerate(inputs)}
        outputs = [torch.empty(self.outputs[f"out{i}"], device=inputs[0].device, dtype=torch.float16)
                   for i in range(len(self.outputs))]
        tensors.update({f"out{i}": t for i,t in enumerate(outputs)})
        for name,t in tensors.items():
            assert tuple(t.shape) == tuple(self.engine.get_tensor_shape(name))
            assert self.ctx.set_tensor_address(name, t.data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return outputs


def install_trt(decoder):
    root = Path.home()/".cache/soulx-pro/trt"
    sys.path.insert(0, str(root))
    original = decoder.forward
    engines = {}

    def forward(x, feat_cache, feat_idx):
        key = tuple(tuple(v.shape) if torch.is_tensor(v) else v for v in feat_cache)
        inputs = [x, *(v for v in feat_cache if torch.is_tensor(v))]
        if key not in engines:
            print("Building decoder variant", len(engines), flush=True)
            decoder.forward = original
            wrapper = ExportDecoder(decoder, feat_cache)
            decoder.forward = forward
            updated = [v.to(x.dtype) if torch.is_tensor(v) else v for v in feat_cache]
            idx = [0]
            original(x, updated, idx)
            pattern = [None if torch.is_tensor(v) else v for v in updated]
            indices = [i for i,v in enumerate(updated) if torch.is_tensor(v)]
            path = root/f"decoder{len(engines)}.onnx"
            torch.onnx.export(wrapper, tuple(t.half() for t in inputs), str(path),
                              opset_version=18, dynamo=False,
                              input_names=[f"in{i}" for i in range(len(inputs))],
                              output_names=[f"out{i}" for i in range(len(indices)+1)])
            del wrapper, updated
            torch.cuda.empty_cache()
            engines[key] = Engine(path), pattern, indices, idx[0]
        engine, pattern, indices, count = engines[key]
        y, *values = engine.run(inputs)
        feat_cache[:] = pattern
        for i,v in zip(indices, values):
            feat_cache[i] = v
        feat_idx[0] = count
        return y.to(x.dtype)
    decoder.forward = forward
