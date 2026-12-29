#!/usr/bin/env bash
# Run in Ubuntu from any directory. Never activate the Windows Python environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
conda_root="${SOULX_CONDA_ROOT:-$HOME/miniconda3}"
prefix="$conda_root/envs/soulx-pro"
cache="$HOME/.cache/soulx-pro"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export HF_HOME="$cache/hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export PATH="$prefix/bin:$PATH"
unset PYTHONPATH CIVAL_FLASHHEAD_PRO_PROFILE
mkdir -p "$cache/wheels" outputs/benchmarks/flashhead-pro-wsl
cmd="${1:-check}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $cmd == setup && ! -x $prefix/bin/python ]]; then
    "$conda_root/bin/conda" create -y --override-channels -c conda-forge -n soulx-pro python=3.10 pip
fi
if [[ ! -x $prefix/bin/python ]]; then echo "Run $0 setup first" >&2; exit 1; fi
case "$cmd" in
  setup)
    "$conda_root/bin/conda" env config vars set -n soulx-pro PYTHONNOUSERSITE=1
    "$prefix/bin/python" -m pip install uv
    uv pip install --python "$prefix/bin/python" --torch-backend cu128 -r integrations/flashhead/requirements-wsl.txt
    wheel=flash_attn-2.8.0.post2+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
    if [[ ! -f "$cache/wheels/$wheel" ]]; then
        curl -fL --retry 3 "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/${wheel/+/%2B}" -o "$cache/wheels/$wheel.partial"
        mv "$cache/wheels/$wheel.partial" "$cache/wheels/$wheel"
    fi
    uv pip install --python "$prefix/bin/python" --no-deps "$cache/wheels/$wheel"
    bash "$0" check
    ;;
  check)
    python -m pip check
    python - <<'PY'
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
import triton, flash_attn, sageattention
from importlib.metadata import version
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.w8a8_utils import Fp8LinearOp
q = torch.randn(1,256,12,128,device="cuda",dtype=torch.bfloat16)
for fn in (flash_attn.flash_attn_func, sageattention.sageattn):
    extra = {"tensor_layout":"NHD"} if fn == sageattention.sageattn else {}
    out = fn(q, q.clone(), q, **extra)
    assert out.shape == q.shape and torch.isfinite(out).all()
quantized, scale = ops.scaled_fp8_quant(q.reshape(-1,1536), scale=None)
print("FP8",quantized.dtype, "Triton",triton.__version__,"FlashAttention",flash_attn.__version__,
      "SageAttention",version("sageattention"),"vLLM",version("vllm"))
PY
    ;;
  bench)
    exec python -u eval/tools/bench_flashhead_wsl.py --out outputs/benchmarks/flashhead-pro-wsl/bench "$@"
    ;;
  cache)
    python -m integrations.flashhead.wsl_cache --populate
    ;;
  worker)
    export FLASHHEAD_LOSSY_ACCEL="${FLASHHEAD_LOSSY_ACCEL:-1}"
    ckpt=$(python -m integrations.flashhead.wsl_cache)
    exec python -u -m integrations.flashhead.worker --model-type pro --ckpt-dir "$ckpt" --no-compile --warmup "$@"
    ;;
  *) echo "Usage: bash $0 {setup|check|cache|bench|worker}" >&2; exit 2 ;;
esac
