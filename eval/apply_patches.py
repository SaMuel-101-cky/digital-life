"""Preflight/install fixed-baseline avatar instrumentation from the migration bundle."""
import argparse
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MODELS = {
    "LiveTalking": ("LiveTalking", "2aa3ca11ab48d519997bed3b9a274faaa68c4604"),
    "LivePortrait": ("local_models/repos/avatar_animation/LivePortrait", "9b294b3d0536135442ea73cb01e6cb3ca7029dd3"),
    "MuseTalk": ("local_models/repos/avatar_animation/MuseTalk", "c7513c27150a86d8c11222a5058940269fd06196"),
    "SadTalker": ("local_models/repos/avatar_animation/SadTalker", "cd4c0465ae0b54a6f85af57f5c65fec9fe23e7f8"),
    "echomimic_v2": ("local_models/repos/avatar_animation/echomimic_v2", "38c86809efa041884c774ee31d984a9577c0e0aa"),
}

def git(root, *args):
    return subprocess.run(["git", "-c", f"safe.directory={root.resolve().as_posix()}", "-C", str(root),
                           *map(str, args)], capture_output=True, text=True, encoding="utf-8")

def inspect_patch(root, patch_file, expected_head):
    head = git(root, "rev-parse", "HEAD")
    if head.returncode or head.stdout.strip() != expected_head:
        raise RuntimeError(f"Wrong baseline in {root}: expected {expected_head}, got {head.stdout.strip() or head.stderr.strip()}")
    if git(root, "apply", "--check", patch_file).returncode == 0:
        return "ready"
    if git(root, "apply", "--reverse", "--check", patch_file).returncode == 0:
        return "applied"
    error = git(root, "apply", "--check", patch_file)
    raise RuntimeError(f"Patch conflict in {root}: {error.stderr.strip()}")

def apply_patch(root, patch_file, expected_head):
    if inspect_patch(root, patch_file, expected_head) == "applied":
        return
    result = git(root, "apply", patch_file)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--apply", action="store_true", help="Apply after all selected patches pass preflight; default only checks")
    args = parser.parse_args()
    root = args.local_root.resolve()
    plan = []
    for name in args.models:
        relative, head = MODELS[name]
        path, patch_file = root / relative, HERE / "patches" / (name + ".patch")
        plan.append((name, path, patch_file, head, inspect_patch(path, patch_file, head)))
    helper_source = (HERE / "cival_e2e_events.py").read_text(encoding="utf-8")
    helper = root / "LiveTalking/cival_e2e_events.py"
    if "LiveTalking" in args.models and helper.exists() and helper.read_text(encoding="utf-8-sig") != helper_source:
        raise RuntimeError(f"Refusing to overwrite different event helper: {helper}")
    # Preflight every project and helper before the first write.
    for name, path, patch_file, head, state in plan:
        if args.apply:
            apply_patch(path, patch_file, head)
        print(json.dumps({"model": name, "state": "applied" if args.apply else state, "repo": str(path)}))
    if args.apply and "LiveTalking" in args.models and not helper.exists():
        helper.write_text(helper_source, encoding="utf-8")

if __name__ == "__main__":
    main()
