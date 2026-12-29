"""Prepare LiveTalking MuseTalk avatar assets from its existing Wav2Lip frame set.

This is one-time adapter setup, not an offline generation measurement. It reuses
the exact source frames and detected full-face boxes; all inference measurements
remain WebRTC client measurements.
"""
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source-avatar", default="wav2lip256_avatar1")
    parser.add_argument("--avatar-id", default="musetalk_e2e")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-indices-file", type=Path,
                        help="Optional JSON list of display-only scene frame indices that skip S3FD/VAE")
    args = parser.parse_args()
    for name in (args.source_avatar, args.avatar_id):
        if Path(name).name != name or name in (".", ".."):
            parser.error("avatar identifiers must be directory names")
    REPO = (args.local_root / "LiveTalking").resolve(strict=True)
    SOURCE = REPO / "data/avatars" / args.source_avatar
    AVATAR_ID = args.avatar_id
    OUTPUT = args.output_dir.resolve() if args.output_dir else REPO / "data/avatars" / AVATAR_ID
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "avatars/musetalk/utils"))
    import cv2
    import numpy as np
    import torch
    from face_detection import FaceAlignment, LandmarksType
    from avatars.musetalk.utils.blending import get_image_prepare_material
    from avatars.musetalk.utils.face_parsing import FaceParsing
    from avatars.musetalk.utils.utils import load_all_model
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing avatar: {OUTPUT}")
    source_images = sorted((SOURCE / "full_imgs").glob("*.png"))
    if not source_images:
        raise FileNotFoundError(f"No source frames in {SOURCE / 'full_imgs'}")
    OUTPUT.mkdir(parents=True)
    full_out = OUTPUT / "full_imgs"
    mask_out = OUTPUT / "mask"
    full_out.mkdir()
    mask_out.mkdir()
    for path in source_images:
        shutil.copy2(path, full_out / path.name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = FaceAlignment(LandmarksType._2D, flip_input=False, device=str(device))
    vae, unet, _ = load_all_model(device=device)
    vae.vae = vae.vae.half().to(device)
    parser = FaceParsing(left_cheek_width=90, right_cheek_width=90)

    skip_indices = set()
    if args.skip_indices_file is not None:
        skip_indices = {int(i) for i in json.loads(args.skip_indices_file.read_text(encoding="utf-8"))}

    coordinates = []
    mask_coords = []
    latents = []
    failed = []
    dummy_mask = np.zeros((16, 16, 3), dtype=np.uint8)
    dummy_latent = torch.zeros((1, 8, 32, 32), device=device, dtype=torch.float16)
    for index, image_path in enumerate(source_images):
        if index in skip_indices:
            cv2.imwrite(str(mask_out / image_path.name), dummy_mask)
            coordinates.append((0, 0, 16, 16))
            mask_coords.append([0, 0, 16, 16])
            latents.append(dummy_latent)
            if index % 25 == 0:
                print(f"processed {index + 1}/{len(source_images)} frames (scene skip)", flush=True)
            continue
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Unable to read source frame: {image_path}")
        detections = detector.get_detections_for_batch(np.asarray([frame]))
        if not detections or detections[0] is None:
            failed.append(image_path.name)
            continue
        x1, y1, x2, y2 = map(int, detections[0])
        y2 = min(frame.shape[0], y2 + 10)
        if x2 <= x1 or y2 <= y1:
            failed.append(image_path.name)
            continue
        box = (x1, y1, x2, y2)
        crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        with torch.no_grad():
            latents.append(vae.get_latents_for_unet(crop))
        mask, crop_box = get_image_prepare_material(frame, box, fp=parser, mode="jaw")
        if mask is None:
            failed.append(image_path.name)
            latents.pop()
            continue
        cv2.imwrite(str(mask_out / image_path.name), mask)
        coordinates.append(box)
        mask_coords.append(crop_box)
        if index % 25 == 0:
            print(f"processed {index + 1}/{len(source_images)} frames", flush=True)

    if failed:
        raise RuntimeError(f"Avatar setup aborted: {len(failed)} frames lacked face assets; first={failed[:8]}")
    if not (len(coordinates) == len(mask_coords) == len(latents) == len(source_images)):
        raise RuntimeError("Generated avatar asset counts do not match source frame count")

    with (OUTPUT / "coords.pkl").open("wb") as f:
        pickle.dump(coordinates, f)
    with (OUTPUT / "mask_coords.pkl").open("wb") as f:
        pickle.dump(mask_coords, f)
    torch.save(latents, OUTPUT / "latents.pt")
    (OUTPUT / "avator_info.json").write_text(
        json.dumps({"avatar_id": AVATAR_ID, "source_avatar": args.source_avatar, "source_frames": len(source_images), "bbox_method": "cached S3FD full-face detector"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"avatar_id": AVATAR_ID, "frames": len(source_images), "device": str(device), "output": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
