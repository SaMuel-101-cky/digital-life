"""Optional workbench cut reaction on FlashHead's 512 px output."""
from pathlib import Path
import json
import logging
import cv2

from realtime.action_lib import load_inhale
from realtime.interrupt_motion import InterruptMotion


PACKS = {
    "P1": ("echomimic_p1_v1", (704, 416, 3), (149, 101, 298, 299)),
    "P2": ("echomimic_p2_close_v1", (544, 416, 3), (135, 111, 282, 314)),
}


def face_box(image):
    # OpenCV 5 minimal builds omit the legacy Haar detector.
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return (160, 96, 352, 300)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if not cascade.empty():
        faces = cascade.detectMultiScale(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                         scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
            return (x, y, x+w, y+h)
    return (160, 96, 352, 300)


def prepare(source, portrait, fps):
    motion = InterruptMotion(fps)
    if source in PACKS:
        name, shape, box = PACKS[source]
        directory = Path(__file__).resolve().parents[2] / "LiveTalking/data/avatars" / name
        frames = load_inhale(directory, fps, shape)
        if frames:
            # Same top square as the workbench portrait. Preserve the reference
            # aspect ratio instead of squeezing a vertical clip into a square.
            side = shape[1]
            motion.clip = [cv2.resize(f[:side], (512, 512)) for f in frames]
            return motion, tuple(round(v * 512 / side) for v in box)
        logging.warning("Missing %s breath clip, using procedural motion", source)
    motion.strength = 0.32
    return motion, face_box(portrait)


def attach(avatar, source):
    motion, box = prepare(source, avatar.frame_list_cycle[0], avatar.opt.fps)
    push = avatar.output.push_video_frame
    logger = logging.getLogger("utils.logger")
    logger.info("FlashHead inhale enabled source=%s clip_frames=%d", source, len(motion.clip))

    def push_with_inhale(frame, *args, **kwargs):
        # Observe the consumer, not prefetched segments. flush_talk advances
        # generation and drops their audio; the next silent frame starts the cut.
        count = motion.count
        frame = motion.apply(frame, box, avatar.speaking, avatar.generation)
        if motion.count != count:
            logger.info("FlashHead inhale triggered count=%d", motion.count)
            avatar.send_msg(json.dumps({"event": "interrupt_inhale", "count": motion.count,
                                        "source": source if motion.clip else "procedural"}))
        return push(frame, *args, **kwargs)

    avatar.output.push_video_frame = push_with_inhale
    return motion
