"""Optional fixed-shape, single-stream DiT acceleration for FlashHead Pro."""


def configure(model, compile_dit, graph):
    import torch
    if compile_dit:
        model.forward = torch.compile(model.forward, dynamic=False, mode="default")
    if graph:
        model.forward = capture_dit(model.forward)


def capture_dit(forward):
    import torch
    graph = torch.cuda.CUDAGraph()
    static = {}
    output = None

    def run(**inputs):
        nonlocal output
        if not static:
            static.update({k: v.clone() for k, v in inputs.items()})
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward(**static)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(graph, stream=stream):
                output = forward(**static)
        else:
            for k, v in inputs.items():
                assert static[k].shape == v.shape
                static[k].copy_(v)
        graph.replay()
        return output
    return run
