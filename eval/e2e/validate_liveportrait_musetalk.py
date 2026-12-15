"""Offline, frame-aligned mouth fusion validation for a LivePortrait clip.

The initial crop and mouth ellipse are in pixels of the input clip. This is
an experimental, portrait-specific setup. It does not provide a live worker.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch


def track_face(frames, box):
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    x1, y1, x2, y2 = box
    mask = np.zeros_like(gray[0])
    # Use the upper face for tracking so speech does not move the alignment.
    mask[y1 + 8:y1 + int((y2 - y1) * 0.65), x1 + 8:x2 - 8] = 255
    points = cv2.goodFeaturesToTrack(gray[0], 100, 0.015, 4, mask=mask)
    if points is None or len(points) < 8:
        raise RuntimeError("Insufficient upper-face features")
    transforms = [np.eye(3, dtype=np.float32)[:2]]
    last = np.eye(3, dtype=np.float32)[:2]
    for g in gray[1:]:
        guess = cv2.transform(points, last)
        tracked, ok, _ = cv2.calcOpticalFlowPyrLK(
            gray[0], g, points, guess, winSize=(21, 21), maxLevel=3,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        if tracked is None:
            transforms.append(last.copy())
            continue
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(g, gray[0], tracked, points.copy(),
                                                   winSize=(21, 21), maxLevel=3,
                                                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        valid = (ok.ravel() > 0) & (back_ok.ravel() > 0)
        valid &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.5
        if valid.sum() >= 8:
            m, inliers = cv2.estimateAffinePartial2D(points[valid], tracked[valid],
                                                    method=cv2.RANSAC, ransacReprojThreshold=2)
            if m is not None and 0.8 < np.linalg.norm(m[0, :2]) < 1.25:
                last = m.astype(np.float32)
        transforms.append(last.copy())
    return transforms


def write_video(frames, fps, audio, target, ffmpeg):
    h, w = frames[0].shape[:2]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-i", str(audio),
           "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(target)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            p.stdin.write(frame.tobytes())
    finally:
        p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--box", nargs=4, type=int, required=True)
    parser.add_argument("--mouth", nargs=4, type=int, required=True,
                        help="center x, center y, horizontal and vertical radii")
    parser.add_argument("--feather", type=float, default=0.35,
                        help="Fraction of ellipse radius used for edge feathering")
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    if not 0 < args.feather <= 1 or min(args.mouth[2:]) <= 0:
        parser.error("Feather must be in (0, 1] and mouth radii must be positive")
    repo, video, audio, out = (p.resolve() for p in (args.repo, args.video, args.audio, args.output))
    ffmpeg = str(Path(args.ffmpeg).resolve())
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(repo)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import sys
    sys.path.insert(0, str(repo))
    from musetalk.utils.utils import load_all_model
    from musetalk.utils.audio_processor import AudioProcessor
    from transformers import WhisperModel

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames or abs(fps - 25) > 0.01:
        raise ValueError("Expected a 25 fps input clip")
    h, w = frames[0].shape[:2]
    x1, y1, x2, y2 = args.box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError("Invalid face crop")
    transforms = track_face(frames, args.box)
    crops = []
    for frame, m in zip(frames, transforms):
        aligned = cv2.warpAffine(frame, cv2.invertAffineTransform(m), (w, h),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        crops.append(cv2.resize(aligned[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4))
    torch.manual_seed(42)
    device = torch.device("cuda")
    vae, unet, pe = load_all_model(unet_model_path="./models/musetalkV15/unet.pth",
                                  unet_config="./models/musetalkV15/musetalk.json", device=device)
    vae.vae = vae.vae.half().eval().to(device)
    unet.model = unet.model.half().eval().to(device)
    pe = pe.half().eval().to(device)
    processor = AudioProcessor(feature_extractor_path="./models/whisper")
    whisper = WhisperModel.from_pretrained("./models/whisper").half().eval().to(device)
    features, length = processor.get_audio_feature(str(audio))
    chunks = processor.get_whisper_chunk(features, device, torch.float16, whisper, length, fps=int(fps))
    n = min(len(crops), len(chunks))
    if n < len(crops) - 1:
        raise ValueError(f"Audio/video length mismatch {len(chunks)} vs {len(crops)}")
    print(f"Generating {n} frames", flush=True)
    predictions = []
    for start in range(0, n, 4):
        batch = crops[start:min(start + 4, n)]
        masked = torch.cat([vae.preprocess_img(c, half_mask=True) for c in batch]).half()
        full = torch.cat([vae.preprocess_img(c, half_mask=False) for c in batch]).half()
        latent = torch.cat([vae.encode_latents(masked), vae.encode_latents(full)], dim=1)
        audio_features = pe(chunks[start:start + len(batch)].to(device=device, dtype=torch.float16))
        pred = unet.model(latent, torch.tensor([0], device=device), encoder_hidden_states=audio_features).sample
        predictions.extend(vae.decode_latents(pred))
    cx, cy, rx, ry = args.mouth
    yy, xx = np.mgrid[:h, :w]
    distance = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    # Keep the lips opaque, with cosine feathering outside them.
    t = np.clip((1 - distance) / args.feather, 0, 1)
    mask = (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
    variants = {"fusion_070": [], "fusion_100": []}
    for frame, m, pred in zip(frames, transforms, predictions):
        aligned = np.zeros_like(frame)
        aligned[y1:y2, x1:x2] = cv2.resize(pred, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
        warped = cv2.warpAffine(aligned, m, (w, h), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_LINEAR)[..., None]
        for name, strength in (("fusion_070", 0.7), ("fusion_100", 1.0)):
            a = alpha * strength
            fused = np.clip(frame.astype(np.float32) * (1 - a) + warped.astype(np.float32) * a, 0, 255)
            variants[name].append(fused.astype(np.uint8))
    for name, result in variants.items():
        write_video(result, fps, audio, out / (name + ".mp4"), ffmpeg)
    write_video(frames[:n], fps, audio, out / "liveportrait.mp4", ffmpeg)
    (out / "settings.json").write_text(json.dumps(
        {"box": args.box, "mouth": args.mouth, "fps": fps, "frames": n,
         "strengths": [0.7, 1.0], "feather": args.feather,
         "tracking": "upper-face affine optical flow"}, indent=2), encoding="utf-8")
    print("Fusion clips written", flush=True)


if __name__ == "__main__":
    main()
