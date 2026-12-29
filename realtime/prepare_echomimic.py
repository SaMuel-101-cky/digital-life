"""Offline EchoMimic V3 -> MuseTalk multi-action library builder and keyframe inspector.

Usage examples (from repository root, using local_models/envs/livetalking/python.exe):
  1. Analyze candidate videos and render annotated keyframe contact sheets:
       python -B -m realtime.prepare_echomimic inspect --portrait test_assets/video/man_and_woman/man.png \
         --clip idle=outputs/.../idle/man_output.mp4 --clip speaking=experiments_results/.../man_output.mp4 \
         --out outputs/echomimic_v3_action_lib/p1/inspect

  2. Build a multi-action MuseTalk avatar pack from sliced EchoMimic V3 clips:
       python -B -m realtime.prepare_echomimic build --spec outputs/echomimic_v3_action_lib/p1/spec.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from realtime.action_lib import ActionClip, ActionManifest, MANIFEST_NAME, SCENE_STATES

ROOT = Path(__file__).resolve().parent.parent
AVATARS = ROOT / "LiveTalking/data/avatars"
DEFAULT_FFMPEG = ROOT / "local_models/envs/ffmpeg/Library/bin/ffmpeg.exe"


def _anchor_scores(video_path: Path, anchor_bgr: Any | None = None) -> tuple[list[float], tuple[int, int], float]:
    """Compute per-frame L1 distance to frame 0 (or provided anchor portrait) in upper-torso/head space."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    scores: list[float] = []
    size = (0, 0)
    ref = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if size == (0, 0):
                h, w = frame.shape[:2]
                size = (w, h)
                base = anchor_bgr if anchor_bgr is not None else frame
                ref = cv2.resize(base, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
            cur = cv2.resize(frame, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
            scores.append(float(np.mean(np.abs(cur - ref))))
    finally:
        cap.release()
    if not scores:
        raise ValueError(f"No frames decoded from {video_path}")
    return scores, size, float(fps)


def select_switch_frames(scores: list[float], max_points: int = 5, min_gap: int = 15) -> list[int]:
    """Pick local anchor-like frame indices (always including 0) suitable for smooth clip transitions."""
    n = len(scores)
    if n <= 1:
        return [0]
    chosen = [0]
    # Also consider the last frame if it returns close to the anchor pose.
    ordered = sorted(range(1, n), key=lambda idx: scores[idx])
    threshold = min(scores) + max(2.5, 0.35 * (max(scores) - min(scores)))
    for idx in ordered:
        if len(chosen) >= max_points:
            break
        if scores[idx] > threshold and len(chosen) >= 2:
            break
        if all(abs(idx - prev) >= min_gap for prev in chosen):
            chosen.append(idx)
    return sorted(chosen)


def render_contact_sheet(
    video_path: Path,
    out_png: Path,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    step: int = 8,
    cols: int = 5,
    thumb_w: int = 208,
    scores: list[float] | None = None,
) -> dict[str, Any]:
    """Render an annotated keyframe contact sheet with exact frame numbers and anchor distances."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames: list[tuple[int, Any]] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= start_frame and (end_frame is None or idx < end_frame):
                if (idx - start_frame) % max(1, step) == 0:
                    frames.append((idx, frame))
            idx += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frames in range [{start_frame}, {end_frame}) for {video_path}")

    h0, w0 = frames[0][1].shape[:2]
    thumb_h = max(1, int(round(h0 * thumb_w / w0)))
    rows = math.ceil(len(frames) / cols)
    canvas = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for slot, (fidx, frame) in enumerate(frames):
        r, c = divmod(slot, cols)
        tile = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        label = f"f={fidx}"
        if scores is not None and fidx < len(scores):
            label += f" d={scores[fidx]:.1f}"
        cv2.rectangle(tile, (2, 2), (min(thumb_w - 2, 138), 24), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        canvas[r * thumb_h:(r + 1) * thumb_h, c * thumb_w:(c + 1) * thumb_w] = tile
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_png), canvas):
        raise IOError(f"Failed to write contact sheet: {out_png}")
    return {
        "video": str(video_path),
        "total_frames": idx,
        "sampled": [fidx for fidx, _ in frames],
        "contact_sheet": str(out_png),
    }


def extract_clip_frames(
    video_path: Path,
    dest_dir: Path,
    *,
    start_offset: int,
    start_frame: int = 0,
    end_frame: int | None = None,
    target_size: tuple[int, int] | None = None,
    ffmpeg: Path = DEFAULT_FFMPEG,
) -> tuple[int, tuple[int, int], list[float]]:
    """Decode [start_frame, end_frame) at 25 FPS into dest_dir as %08d.png starting at start_offset."""
    import cv2
    import numpy as np

    with TemporaryDirectory() as tmp:
        norm_video = Path(tmp) / "norm25.mp4"
        cap_probe = cv2.VideoCapture(str(video_path))
        src_fps = cap_probe.get(cv2.CAP_PROP_FPS) or 25.0
        cap_probe.release()
        source = video_path
        if abs(src_fps - 25.0) > 0.05:
            subprocess.run(
                [str(ffmpeg), "-y", "-v", "error", "-i", str(video_path), "-an", "-vf", "fps=25",
                 "-c:v", "libx264", "-crf", "16", str(norm_video)],
                check=True,
            )
            source = norm_video

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {source}")
        written = 0
        idx = 0
        size = target_size
        ref = None
        scores: list[float] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx >= start_frame and (end_frame is None or idx < end_frame):
                    if size is None:
                        size = (frame.shape[1], frame.shape[0])
                    elif (frame.shape[1], frame.shape[0]) != size:
                        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LANCZOS4)
                    small = cv2.resize(frame, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
                    if ref is None:
                        ref = small
                    scores.append(float(np.mean(np.abs(small - ref))))
                    out_path = dest_dir / f"{start_offset + written:08d}.png"
                    if not cv2.imwrite(str(out_path), frame):
                        raise IOError(f"Failed to write frame: {out_path}")
                    written += 1
                idx += 1
        finally:
            cap.release()
    if written < 2:
        raise ValueError(f"Clip {video_path} [{start_frame}:{end_frame}] yielded only {written} frames")
    assert size is not None
    return written, size, scores


def build_action_pack(spec: dict[str, Any], *, overwrite: bool = False, ffmpeg: Path = DEFAULT_FFMPEG) -> Path:
    """Build a multi-action MuseTalk avatar directory + action_manifest.json from a JSON spec."""
    avatar_id = str(spec["avatar_id"])
    if Path(avatar_id).name != avatar_id or avatar_id in (".", ".."):
        raise ValueError(f"Invalid avatar_id: {avatar_id}")
    voice_path = (ROOT / spec["voice"]).resolve(strict=True)
    target = AVATARS / avatar_id
    if target.exists():
        if not overwrite:
            raise FileExistsError(f"Avatar already exists: {target} (pass --overwrite to replace)")
        shutil.rmtree(target)

    preview_dir = Path(spec["preview_dir"]) if spec.get("preview_dir") else None
    if preview_dir and not preview_dir.is_absolute():
        preview_dir = ROOT / preview_dir

    clips_meta: dict[str, ActionClip] = {}
    skip_indices: list[int] = []
    offset = 0
    common_size: tuple[int, int] | None = None

    with TemporaryDirectory(prefix=f"{avatar_id}_stage_", dir=AVATARS) as tmp:
        stage = Path(tmp)
        full_imgs = stage / "full_imgs"
        full_imgs.mkdir()

        for item in spec["clips"]:
            clip_id = str(item["clip_id"])
            video = Path(item["video"])
            if not video.is_absolute():
                video = ROOT / video
            video = video.resolve(strict=True)
            start_f = int(item.get("start_frame", 0))
            end_f = int(item["end_frame"]) if item.get("end_frame") is not None else None

            count, common_size, scores = extract_clip_frames(
                video,
                full_imgs,
                start_offset=offset,
                start_frame=start_f,
                end_frame=end_f,
                target_size=common_size,
                ffmpeg=ffmpeg,
            )
            if item.get("switch_frames"):
                switches = tuple(sorted({max(0, min(count - 1, int(x))) for x in item["switch_frames"]}))
            else:
                switches = tuple(select_switch_frames(scores))

            if preview_dir:
                render_contact_sheet(
                    video,
                    preview_dir / f"{clip_id}_sliced.png",
                    start_frame=start_f,
                    end_frame=(start_f + count),
                    step=max(1, count // 15),
                    scores=None,
                )

            state = str(item.get("state", "speaking"))
            skip_mt = bool(item["skip_musetalk"]) if "skip_musetalk" in item else (state in SCENE_STATES)
            if skip_mt:
                skip_indices.extend(range(offset, offset + count))

            clips_meta[clip_id] = ActionClip(
                clip_id=clip_id,
                state=state,
                offset=offset,
                length=count,
                loop_mode=str(item.get("loop_mode", "pingpong")),
                emotion=str(item.get("emotion", "neutral")),
                action=str(item.get("action", "none")),
                switch_frames=switches,
                return_to=item.get("return_to"),
                return_frame=int(item.get("return_frame", 0)),
                next_clip=item.get("next_clip"),
                skip_musetalk=skip_mt,
                source_video=str(video.relative_to(ROOT)) if video.is_relative_to(ROOT) else str(video),
                source_range=(start_f, start_f + count),
            )
            print(
                f"[clip] {clip_id}: state={clips_meta[clip_id].state} frames={count} "
                f"offset={offset} loop={clips_meta[clip_id].loop_mode} skip_mt={skip_mt} switches={list(switches)}",
                flush=True,
            )
            offset += count

        output = stage / "cache"
        prep_cmd = [
            sys.executable,
            "-B",
            str(ROOT / "eval/e2e/prepare_musetalk_avatar_from_w2l_frames.py"),
            "--local-root",
            str(ROOT),
            "--source-avatar",
            stage.name,
            "--avatar-id",
            avatar_id,
            "--output-dir",
            str(output),
        ]
        if skip_indices:
            skip_file = stage / "skip_indices.json"
            skip_file.write_text(json.dumps(skip_indices), encoding="utf-8")
            prep_cmd += ["--skip-indices-file", str(skip_file)]
        subprocess.run(prep_cmd, cwd=ROOT, check=True)
        subprocess.run(
            [
                str(ffmpeg),
                "-y",
                "-v",
                "error",
                "-i",
                str(voice_path),
                "-t",
                str(spec.get("voice_max_seconds", 8)),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(output / "voice.wav"),
            ],
            check=True,
        )

        anchor_clip = str(spec.get("anchor_clip") or next(iter(clips_meta)))
        manifest = ActionManifest(
            avatar_id=avatar_id,
            fps=25,
            total_frames=offset,
            anchor_clip=anchor_clip,
            clips=clips_meta,
            generator=str(spec.get("generator", "echomimic_v3_flash")),
            portrait=str(spec.get("portrait", "")),
            notes=str(spec.get("notes", "")),
        )
        manifest.save(output / MANIFEST_NAME)
        if spec.get("interrupt_inhale"):
            from realtime.action_lib import INHALE_NAME, load_inhale
            import cv2
            shutil.copyfile(ROOT / spec["interrupt_inhale"], output / INHALE_NAME)
            shape = cv2.imread(str(output / "full_imgs/00000000.png")).shape
            if not load_inhale(output, manifest.fps, shape):
                raise ValueError("Invalid interrupt_inhale for this avatar")
        output.rename(target)

    for required in ("coords.pkl", "mask_coords.pkl", "latents.pt", "mask/00000000.png",
                     "full_imgs/00000000.png", "voice.wav", MANIFEST_NAME):
        (target / required).resolve(strict=True)
    print(json.dumps({"avatar_id": avatar_id, "total_frames": offset, "clips": len(clips_meta), "path": str(target)}, ensure_ascii=False))
    return target


def cmd_inspect(args: argparse.Namespace) -> None:
    import cv2

    anchor_bgr = cv2.imread(str(args.portrait)) if args.portrait else None
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for entry in args.clip:
        name, _, raw_path = entry.partition("=")
        if not name or not raw_path:
            raise ValueError(f"Expected --clip name=path, got: {entry}")
        video = Path(raw_path).resolve(strict=True)
        scores, size, fps = _anchor_scores(video, anchor_bgr=anchor_bgr)
        switches = select_switch_frames(scores)
        sheet = render_contact_sheet(video, args.out / f"{name}_grid.png", step=args.step, scores=scores)
        report[name] = {
            **sheet,
            "size": list(size),
            "fps": fps,
            "min_anchor_dist": round(min(scores), 2),
            "max_anchor_dist": round(max(scores), 2),
            "recommended_switch_frames": switches,
        }
    (args.out / "inspect_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_build(args: argparse.Namespace) -> None:
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    build_action_pack(spec, overwrite=args.overwrite, ffmpeg=args.ffmpeg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect EchoMimic videos and render keyframe contact sheets")
    p_inspect.add_argument("--portrait", type=Path, help="Optional reference portrait for anchor distance scoring")
    p_inspect.add_argument("--clip", action="append", required=True, help="name=path/to/video.mp4")
    p_inspect.add_argument("--out", type=Path, required=True)
    p_inspect.add_argument("--step", type=int, default=8)
    p_inspect.set_defaults(func=cmd_inspect)

    p_build = sub.add_parser("build", help="Build a multi-action MuseTalk avatar pack from a JSON spec")
    p_build.add_argument("--spec", type=Path, required=True)
    p_build.add_argument("--overwrite", action="store_true")
    p_build.add_argument("--ffmpeg", type=Path, default=DEFAULT_FFMPEG)
    p_build.set_defaults(func=cmd_build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
