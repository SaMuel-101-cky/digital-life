"""Reuse the Linux copy only when it matches this checkout's Pro checkpoint."""
from pathlib import Path
import shutil
import hashlib

CACHE = Path.home() / ".cache/soulx-pro"
WEIGHT = Path("Model_Pro/diffusion_pytorch_model.safetensors")
CONFIG = Path("Model_Pro/config.json")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.digest()


def checkpoint(source, populate=False):
    source = source.resolve()
    original = source / WEIGHT
    target = CACHE / WEIGHT
    marker = CACHE / "verified"
    signature = str(original.stat().st_mtime_ns)
    vae = CACHE / "VAE_Wan"
    if (marker.is_file() and marker.read_text().strip() == signature
            and target.is_file() and target.stat().st_size == original.stat().st_size
            and (CACHE / CONFIG).is_file() and (CACHE / CONFIG).read_bytes() == (source / CONFIG).read_bytes()
            and vae.resolve() == (source / "VAE_Wan").resolve()):
        return CACHE
    if not populate:
        return source
    target.parent.mkdir(parents=True, exist_ok=True)
    if not vae.exists():
        vae.symlink_to(source / "VAE_Wan", target_is_directory=True)
    if vae.resolve() != (source / "VAE_Wan").resolve():
        raise RuntimeError("The cache points to another checkout")
    tmp = target.with_suffix(".partial")
    shutil.copyfile(original, tmp)
    if digest(tmp) != digest(original):
        raise IOError("Checkpoint copy verification failed")
    tmp.replace(target)
    shutil.copyfile(source / CONFIG, CACHE / CONFIG)
    marker.write_text(signature)
    return CACHE


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parents[2]
    print(checkpoint(root / "local_models/models/avatar_animation/SoulX-FlashHead-1_3B",
                     populate="--populate" in sys.argv))
