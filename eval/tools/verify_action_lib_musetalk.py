"""End-to-end offline renderer to verify a multi-action EchoMimic V3 + MuseTalk avatar pack.

Exercises the exact same unified-cursor ActionController, ClipCrossfader, MuseBatches,
and LiveTalking MuseReal.paste_back_frame path used in online realtime playback, in true
chronological order:
  idle (base spine) -> interrupt (listening) -> speaking (elastic return + gesture -> base spine) -> idle (same base spine)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "LiveTalking"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avatar-id", required=True)
    parser.add_argument("--audio", type=Path, required=True, help="16kHz speech WAV for MuseTalk speaking segments")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crossfade-frames", type=int, default=2)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_path = args.audio.resolve(strict=True)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(LIVE) not in sys.path:
        sys.path.insert(0, str(LIVE))
    os.chdir(LIVE)

    import cv2
    import torch
    import registry  # Resolve LiveTalking utils package before MuseTalk adds its own utils.py.
    from avatars.musetalk.myutil import get_image_blending
    from avatars.musetalk_avatar import load_avatar, load_model
    from realtime.action_lib import ActionController, ClipCrossfader
    from realtime.muse import MuseBatches, prepare_model
    from types import SimpleNamespace

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    avatar_dir = LIVE / "data/avatars" / args.avatar_id
    frame_list, mask_list, coord_list, mask_coord_list, latent_list = load_avatar(args.avatar_id)
    controller = ActionController.from_avatar_dir(avatar_dir, expected_frames=len(frame_list))
    if controller is None:
        raise RuntimeError(f"Missing action_manifest.json in {avatar_dir}")

    model = load_model()
    prepare_model(model, args.batch_size, use_graph=False)
    vae, unet, pe, timesteps, audio_processor = model

    fake_avatar = SimpleNamespace(
        vae=vae,
        unet=unet,
        pe=pe,
        timesteps=timesteps,
        audio_processor=audio_processor,
        input_latent_list_cycle=latent_list,
    )
    muse = MuseBatches(fake_avatar)
    print("MuseTalk models and action latents ready", flush=True)

    # Load 16 kHz mono PCM speech via stdlib wave
    with wave.open(str(audio_path), "rb") as wf:
        ch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        raw_pcm = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sw}")
    pcm = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        new_len = int(round(len(pcm) * 16000 / sr))
        pcm = np.interp(np.linspace(0, len(pcm) - 1, new_len), np.arange(len(pcm)), pcm).astype(np.float32)
    speech_pcm = pcm

    fps = controller.manifest.fps
    samples_per_frame = 16000 // fps  # 640

    # Chronological 11.2s interactive demo timeline:
    #   [0..40)    idle on base spine (1.6s)
    #   [40..90)   interrupt -> elastic glide to listening (2.0s)
    #   [90..250)  speaking (6.4s): elastic rewind from listening -> gesture_explain -> seamless base spine
    #   [250..280) idle tail (1.2s): continues on the exact same base spine frame cursor (zero jump!)
    idle_lead = 40
    listen_frames = 50
    # Dynamically exercise all available speaking actions (e.g. nod -> shake -> sway, or gesture -> base)
    avail_actions = [
        c.action for c in sorted(controller.manifest.clips_by_state("speaking"), key=lambda x: x.offset)
        if c.action and c.action != "none"
    ]
    speak_frames = min(max(160, 85 * max(1, len(avail_actions)) + 40), len(speech_pcm) // samples_per_frame)
    idle_tail = 30
    total_frames = idle_lead + listen_frames + speak_frames + idle_tail

    speech_pcm = speech_pcm[: speak_frames * samples_per_frame]
    full_audio = np.concatenate([
        np.zeros((idle_lead + listen_frames) * samples_per_frame, dtype=np.float32),
        speech_pcm.astype(np.float32),
        np.zeros(idle_tail * samples_per_frame, dtype=np.float32),
    ])

    # Step 1: Chronologically schedule EVERY frame's global index via the unified ActionController
    plan: list[tuple[int, str, int, str]] = []  # (timeline_f, phase, global_idx, clip_id)
    for f in range(idle_lead):
        gidx = controller.next_idle_index(now=f / fps)
        plan.append((f, "IDLE", gidx, controller.clip_id_for_index(gidx)))

    controller.on_interrupt(now=idle_lead / fps)
    for i in range(listen_frames):
        f = idle_lead + i
        gidx = controller.next_idle_index(now=f / fps)
        plan.append((f, "LISTEN", gidx, controller.clip_id_for_index(gidx)))

    speak_indices: list[int] = []
    # Trigger each available non-gesture/expressive action at evenly spaced turn segments
    segment_len = max(60, speak_frames // max(1, len(avail_actions) + 1))
    for i in range(speak_frames):
        f = idle_lead + listen_frames + i
        seg_idx = i // segment_len
        act = avail_actions[seg_idx] if seg_idx < len(avail_actions) else "none"
        meta = {
            "request_id": f"demo_turn_{seg_idx + 1}" if i % segment_len == 0 and seg_idx < len(avail_actions) else "demo_turn_active",
            "status": "start" if i == 0 else "",
            "action_emotion": "warm" if act != "none" else "neutral",
            "action_name": act,
        }
        if i > 0 and not (i % segment_len == 0 and seg_idx < len(avail_actions)):
            meta["request_id"] = f"demo_turn_{min(seg_idx, max(0, len(avail_actions) - 1)) + 1}"
        gidx = controller.next_speaking_index(meta)
        speak_indices.append(gidx)
        plan.append((f, "SPEAK+MT", gidx, controller.clip_id_for_index(gidx)))

    for i in range(idle_tail):
        f = idle_lead + listen_frames + speak_frames + i
        gidx = controller.next_idle_index(now=100.0 + i / fps)
        plan.append((f, "IDLE", gidx, controller.clip_id_for_index(gidx)))

    # Step 2: Run MuseTalk batched inference on the speaking frames
    left_pad = 10
    right_pad = 10
    chunk = 320
    speech_chunks = [speech_pcm[i * chunk : (i + 1) * chunk] for i in range(speak_frames * 2)]
    predicted_mouths: list[np.ndarray] = []
    t0 = perf_counter()
    silence_chunk = np.zeros(chunk, dtype=np.float32)
    with torch.inference_mode():
        offset = 0
        while offset < speak_frames:
            win_frames = min(24, speak_frames - offset)
            hist_start = max(0, offset * 2 - left_pad)
            hist = [silence_chunk] * max(0, left_pad - offset * 2) + speech_chunks[hist_start : offset * 2]
            cur = speech_chunks[offset * 2 : (offset + win_frames) * 2]
            fut_end = min(len(speech_chunks), (offset + win_frames) * 2 + right_pad)
            fut = speech_chunks[(offset + win_frames) * 2 : fut_end]
            fut = fut + [silence_chunk] * max(0, right_pad - len(fut))
            audio_win = np.concatenate(hist + cur + fut)
            chunks_feat = muse.encode(audio_win, win_frames, left_pad)
            for b in range(0, win_frames, args.batch_size):
                pos = list(range(b, min(b + args.batch_size, win_frames)))
                fids = [speak_indices[offset + p] for p in pos]
                preds = muse.predict_indices(chunks_feat, pos, fids)
                for pred in preds:
                    predicted_mouths.append(pred)
            offset += win_frames
    infer_elapsed = perf_counter() - t0
    muse_fps = speak_frames / max(1e-6, infer_elapsed)

    # Step 3: Render all frames with ClipCrossfader and compute transition smoothness
    fader = ClipCrossfader(transition_frames=args.crossfade_frames)
    h, w = frame_list[0].shape[:2]
    rendered_frames: list[np.ndarray] = []
    speak_cursor = 0

    for f, phase, gidx, cid in plan:
        if phase == "SPEAK+MT":
            bbox = coord_list[gidx]
            x1, y1, x2, y2 = bbox
            ori = frame_list[gidx].copy()
            res = cv2.resize(predicted_mouths[speak_cursor].astype(np.uint8), (x2 - x1, y2 - y1))
            speak_cursor += 1
            raw_frame = get_image_blending(ori, res, bbox, mask_list[gidx], mask_coord_list[gidx])
        else:
            raw_frame = frame_list[gidx].copy()
        fader.enqueue_clip(cid)
        rendered_frames.append(fader.apply(raw_frame))

    # Measure frame-to-frame MAE across full timeline and specifically at clip switches
    small = [cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) for im in rendered_frames]
    diffs = [float(np.mean(np.abs(small[i] - small[i - 1]))) for i in range(1, len(small))]
    clip_switch_points = [i for i in range(1, len(plan)) if plan[i][3] != plan[i - 1][3]]
    switch_maes = {
        f"{plan[i-1][3]}->{plan[i][3]}@f{i}": round(diffs[i - 1], 2)
        for i in clip_switch_points
    }

    # Step 4: Mux directly to H.264 + AAC MP4 using PyAV (fast, no external ffmpeg subprocess hang)
    import av
    final_mp4 = out_dir / "demo_fused_multistate.mp4"
    out_c = av.open(str(final_mp4), "w")
    try:
        vs = out_c.add_stream("libx264", rate=fps)
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        vs.options = {"crf": "18"}
        as_out = out_c.add_stream("aac", rate=16000)
        for im in rendered_frames:
            vf = av.VideoFrame.from_ndarray(im, format="bgr24")
            for pkt in vs.encode(vf):
                out_c.mux(pkt)
        for pkt in vs.encode():
            out_c.mux(pkt)
        pcm16 = np.clip(full_audio * 32767.0, -32768, 32767).astype(np.int16)
        step_s = 1024
        for start in range(0, len(pcm16), step_s):
            chunk_i16 = pcm16[start : start + step_s].reshape(1, -1)
            af = av.AudioFrame.from_ndarray(chunk_i16, format="s16", layout="mono")
            af.sample_rate = 16000
            for pkt in as_out.encode(af):
                out_c.mux(pkt)
        for pkt in as_out.encode():
            out_c.mux(pkt)
    finally:
        out_c.close()

    # Step 5: Render overview contact sheet + exact boundary strips
    sample_idx = sorted(set(np.linspace(0, total_frames - 1, 15, dtype=int).tolist()))
    cols = 5
    thumb_w = 208
    thumb_h = max(1, int(round(h * thumb_w / w)))
    rows = (len(sample_idx) + cols - 1) // cols
    grid = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for slot, idx in enumerate(sample_idx):
        r, c = divmod(slot, cols)
        _, phase, _, cid = plan[idx]
        tile = cv2.resize(rendered_frames[idx], (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (2, 2), (thumb_w - 2, 26), (0, 0, 0), -1)
        cv2.putText(tile, f"f={idx} {phase}:{cid}", (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
        grid[r * thumb_h : (r + 1) * thumb_h, c * thumb_w : (c + 1) * thumb_w] = tile
    grid_path = out_dir / "demo_fused_grid.png"
    cv2.imwrite(str(grid_path), grid)

    # Boundary strip around each clip switch + speak->idle boundary
    focus_points = sorted(set(clip_switch_points + [idle_lead + listen_frames + speak_frames]))[:5]
    bw = 160
    bh = max(1, int(round(h * bw / w)))
    b_rows = []
    for center in focus_points:
        row_tiles = []
        for idx in range(max(0, center - 3), min(total_frames, center + 4)):
            _, phase, _, cid = plan[idx]
            t = cv2.resize(rendered_frames[idx], (bw, bh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (2, 2), (bw - 2, 22), (0, 0, 0), -1)
            cv2.putText(t, f"f={idx} {cid[:8]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
            row_tiles.append(t)
        while len(row_tiles) < 7:
            row_tiles.append(np.zeros((bh, bw, 3), dtype=np.uint8))
        b_rows.append(np.hstack(row_tiles[:7]))
    boundary_path = out_dir / "demo_boundaries_grid.png"
    if b_rows:
        cv2.imwrite(str(boundary_path), np.vstack(b_rows))

    summary = {
        "avatar_id": args.avatar_id,
        "total_frames": total_frames,
        "speak_frames": speak_frames,
        "musetalk_infer_seconds": round(infer_elapsed, 3),
        "musetalk_effective_fps": round(muse_fps, 2),
        "crossfades_applied": fader.transitions_applied,
        "median_frame_mae": round(float(np.median(diffs)), 2),
        "p95_frame_mae": round(float(np.percentile(diffs, 95)), 2),
        "switch_boundary_maes": switch_maes,
        "action_stats": controller.stats(),
        "video": str(final_mp4),
        "grid": str(grid_path),
        "boundaries_grid": str(boundary_path),
    }
    (out_dir / "verify_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
