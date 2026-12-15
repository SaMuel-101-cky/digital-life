"""Persistent MuseTalk mouth inference for a neutral-lip LivePortrait video."""
import subprocess

import cv2
import numpy as np
import torch


def track_face(frames, box):
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    x1, y1, x2, y2 = box
    mask = np.zeros_like(gray[0])
    mask[y1 + 8:y1 + int((y2 - y1) * 0.65), x1 + 8:x2 - 8] = 255
    points = cv2.goodFeaturesToTrack(gray[0], 100, 0.015, 4, mask=mask)
    if points is None or len(points) < 8:
        raise ValueError("Insufficient upper-face features")
    last = np.eye(3, dtype=np.float32)[:2]
    transforms = [last.copy()]
    for g in gray[1:]:
        guess = cv2.transform(points, last)
        tracked, ok, _ = cv2.calcOpticalFlowPyrLK(
            gray[0], g, points, guess, winSize=(21, 21), maxLevel=3,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        if tracked is not None:
            back, back_ok, _ = cv2.calcOpticalFlowPyrLK(
                g, gray[0], tracked, points.copy(), winSize=(21, 21), maxLevel=3,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            if back is not None:
                valid = (ok.ravel() > 0) & (back_ok.ravel() > 0)
                valid &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.5
                if valid.sum() >= 8:
                    m, _ = cv2.estimateAffinePartial2D(points[valid], tracked[valid],
                                                      method=cv2.RANSAC, ransacReprojThreshold=2)
                    if m is not None and 0.8 < np.linalg.norm(m[0, :2]) < 1.25:
                        last = m.astype(np.float32)
        transforms.append(last.copy())
    return transforms


class MouthFusion:
    def __init__(self, box, mouth, feather, ffmpeg, batch=4):
        from musetalk.utils.utils import load_all_model
        from musetalk.utils.audio_processor import AudioProcessor
        from transformers import WhisperModel

        self.box, self.mouth, self.feather = box, mouth, feather
        self.ffmpeg, self.batch = ffmpeg, batch
        self.device = torch.device("cuda")
        self.vae, self.unet, self.pe = load_all_model(
            unet_model_path="./models/musetalkV15/unet.pth",
            unet_config="./models/musetalkV15/musetalk.json", device=self.device)
        self.vae.vae = self.vae.vae.half().eval().to(self.device)
        self.unet.model = self.unet.model.half().eval().to(self.device)
        self.pe = self.pe.half().eval().to(self.device)
        self.processor = AudioProcessor(feature_extractor_path="./models/whisper")
        self.whisper = WhisperModel.from_pretrained("./models/whisper").half().eval().to(self.device)

    @torch.inference_mode()
    def render(self, video, audio, output):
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
            raise ValueError("Expected nonempty 25 FPS LivePortrait video")
        h, w = frames[0].shape[:2]
        x1, y1, x2, y2 = self.box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Face crop outside video")
        transforms = track_face(frames, self.box)
        cx, cy, rx, ry = self.mouth
        yy, xx = np.mgrid[:h, :w]
        distance = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        t = np.clip((1 - distance) / self.feather, 0, 1)
        mask = (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
        features, length = self.processor.get_audio_feature(str(audio))
        chunks = self.processor.get_whisper_chunk(features, self.device, torch.float16,
                                                  self.whisper, length, fps=25)
        if len(chunks) == 0 or abs(len(chunks) - len(frames)) > 2:
            raise ValueError(f"Audio/video frame mismatch {len(chunks)} / {len(frames)}")
        h264 = [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{w}x{h}", "-r", "25", "-i", "-", "-an", "-c:v", "libx264",
                "-threads", "4", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", str(output)]
        proc = subprocess.Popen(h264, stdin=subprocess.PIPE)
        try:
            for start in range(0, len(frames), self.batch):
                end = min(start + self.batch, len(frames))
                crops = []
                for i in range(start, end):
                    aligned = cv2.warpAffine(frames[i], cv2.invertAffineTransform(transforms[i]), (w, h),
                                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                    crops.append(cv2.resize(aligned[y1:y2, x1:x2], (256, 256),
                                            interpolation=cv2.INTER_LANCZOS4))
                masked = torch.cat([self.vae.preprocess_img(c, half_mask=True) for c in crops]).half()
                full = torch.cat([self.vae.preprocess_img(c, half_mask=False) for c in crops]).half()
                latent = torch.cat([self.vae.encode_latents(masked), self.vae.encode_latents(full)], dim=1)
                idx = [min(i, len(chunks) - 1) for i in range(start, end)]
                audio_features = self.pe(chunks[idx].to(device=self.device, dtype=torch.float16))
                pred = self.unet.model(latent, torch.tensor([0], device=self.device),
                                       encoder_hidden_states=audio_features).sample
                for i, patch in zip(range(start, end), self.vae.decode_latents(pred)):
                    aligned = np.zeros_like(frames[i])
                    aligned[y1:y2, x1:x2] = cv2.resize(patch, (x2 - x1, y2 - y1),
                                                       interpolation=cv2.INTER_CUBIC)
                    warped = cv2.warpAffine(aligned, transforms[i], (w, h), flags=cv2.INTER_LINEAR)
                    alpha = cv2.warpAffine(mask, transforms[i], (w, h), flags=cv2.INTER_LINEAR)[..., None]
                    fused = np.clip(frames[i].astype(np.float32) * (1 - alpha) +
                                    warped.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
                    proc.stdin.write(fused.tobytes())
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg fusion encoding failed")
