"""Set up isolated, opt-in Pro CUDA dependencies before importing torch."""
import os
from pathlib import Path
import sys


def prepare_acceleration(root: Path):
    if os.environ.get("FLASHHEAD_LOSSY_ACCEL") == "1":
        raise ValueError("Choose either the upstream vLLM mode or the local Pro profile")
    folder = root / "outputs/benchmarks/flashhead-pro-acceleration"
    deps = folder / "deps"
    if deps.is_dir():
        sys.path.insert(0, str(deps))
        compiler = deps / "triton/runtime/tcc/tcc.exe"
        if compiler.is_file():
            os.environ.setdefault("CC", str(compiler))
    os.environ.setdefault("TRITON_CACHE_DIR", str(folder / "cache"))
    import importlib.util
    for name in ("triton", "sageattention"):
        if importlib.util.find_spec(name) is None:
            raise RuntimeError(f"Missing {name}. See docs/FlashHead流式性能分析.md")
