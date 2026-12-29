"""Multi-action clip manifest, two-tier scene + near-field state machine, directive filter, and light cross-fading.

Architecture ("Two-tier scene roaming + LiveTalking-style continuous base spine + non-gesture behaviors"):
1. Outer Scene Layer (optional, enabled when `ambient` clip exists):
   - `ambient` (roaming/living in scene, display-only, `skip_musetalk=True`)
   - `approach` (walking/turning toward camera into front anchor pose on user input, `once`)
   - `depart` (stepping back into scene after prolonged idle timeout, `once`)
2. Inner Near-Field Conversation Layer:
   - One or more closed-mouth `base` clips form a long, continuous neutral spine shared by BOTH
     `idle` and normal `speaking` (zero-jump continuity).
   - Non-gesture expressive branches (`listening`, `nod`, `shake`, `sway`, `gesture`, etc.) all
     originate from the same anchor portrait (`f=0`). Entering or leaving a branch elastically
     glides/rewinds along the active clip's own real frames back to anchor `f=0` before handoff.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from threading import Lock
from time import monotonic
from typing import Any, Iterable

MANIFEST_NAME = "action_manifest.json"
MANIFEST_VERSION = 1
INHALE_NAME = "interrupt_inhale.mp4"


def load_inhale(avatar_dir: Path, fps: int, shape: tuple) -> list:
    """Optional display-only branch. It never consumes a MuseTalk latent."""
    path = avatar_dir / INHALE_NAME
    if not path.is_file():
        return []
    import cv2
    import logging
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        if abs(video.get(cv2.CAP_PROP_FPS) - fps) < 0.1:
            while len(frames) <= 2 * fps:
                ok, frame = video.read()
                if not ok:
                    if 5 <= len(frames) == int(video.get(cv2.CAP_PROP_FRAME_COUNT)):
                        return frames
                    break
                if frame.shape != shape:
                    break
                frames.append(frame)
    finally:
        video.release()
    logging.warning("Ignoring incompatible interrupt clip %s", path)
    return []

SCENE_STATES = ("ambient", "approach", "depart")

DIRECTIVE_RE = re.compile(
    r"\[(?P<body>(?:emotion|action|state)\s*:\s*[a-zA-Z0-9_\-]+"
    r"(?:\s+(?:emotion|action|state)\s*:\s*[a-zA-Z0-9_\-]+)*)\]\s*"
)

DEFAULT_DIRECTIVE_PROMPT = (
    "请用自然口语回答，先用简短完整的一句话回应，再按需补充。避免 Markdown。"
    "可在回答开头或语义转折句首附加一个简短动作标签（如 [action:nod]、[action:shake]、"
    "[action:sway]、[emotion:warm] 或 [emotion:neutral]），标签必须用英文方括号包裹且仅用给定关键词，不要朗读标签。"
)


def mirror_index(length: int, step: int) -> int:
    """Match LiveTalking's ping-pong index without requiring LiveTalking on sys.path."""
    if length <= 1:
        return 0
    turn = step // length
    res = step % length
    return res if turn % 2 == 0 else length - res - 1


@dataclass(frozen=True)
class ActionClip:
    clip_id: str
    state: str  # ambient | approach | depart | base | idle | listening | thinking | speaking
    offset: int
    length: int
    loop_mode: str = "pingpong"  # pingpong | loop | once
    emotion: str = "neutral"
    action: str = "none"
    switch_frames: tuple[int, ...] = (0,)
    return_to: str | None = None
    return_frame: int = 0
    next_clip: str | None = None
    skip_musetalk: bool = False
    source_video: str = ""
    source_range: tuple[int, int] = (0, 0)

    def local_index(self, step: int) -> int:
        if self.length <= 1:
            return 0
        if self.loop_mode == "loop":
            return step % self.length
        if self.loop_mode == "once":
            return min(step, self.length - 1)
        return mirror_index(self.length, step)

    def is_finished(self, step: int) -> bool:
        return self.loop_mode == "once" and step >= self.length

    def can_switch_at(self, local_idx: int) -> bool:
        if not self.switch_frames:
            return local_idx == 0
        return local_idx in self.switch_frames

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "state": self.state,
            "offset": self.offset,
            "length": self.length,
            "loop_mode": self.loop_mode,
            "emotion": self.emotion,
            "action": self.action,
            "switch_frames": list(self.switch_frames),
            "return_to": self.return_to,
            "return_frame": self.return_frame,
            "next_clip": self.next_clip,
            "skip_musetalk": self.skip_musetalk,
            "source_video": self.source_video,
            "source_range": list(self.source_range),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionClip":
        length = int(data["length"])
        state = str(data.get("state", "speaking"))
        raw_switches = data.get("switch_frames") or [0]
        switches = tuple(sorted({max(0, min(length - 1, int(x))) for x in raw_switches})) if length > 0 else (0,)
        src_range = data.get("source_range") or [0, length]
        skip_mt = bool(data["skip_musetalk"]) if "skip_musetalk" in data else (state in SCENE_STATES)
        return cls(
            clip_id=str(data["clip_id"]),
            state=state,
            offset=int(data["offset"]),
            length=length,
            loop_mode=str(data.get("loop_mode", "pingpong")),
            emotion=str(data.get("emotion", "neutral")),
            action=str(data.get("action", "none")),
            switch_frames=switches,
            return_to=data.get("return_to"),
            return_frame=max(0, int(data.get("return_frame", 0))),
            next_clip=data.get("next_clip"),
            skip_musetalk=skip_mt,
            source_video=str(data.get("source_video", "")),
            source_range=(int(src_range[0]), int(src_range[1])),
        )


@dataclass(frozen=True)
class ActionManifest:
    avatar_id: str
    fps: int
    total_frames: int
    anchor_clip: str
    clips: dict[str, ActionClip]
    version: int = MANIFEST_VERSION
    generator: str = "echomimic_v3_flash"
    portrait: str = ""
    notes: str = ""

    def validate(self) -> None:
        if self.version != MANIFEST_VERSION:
            raise ValueError(f"Unsupported action manifest version: {self.version}")
        if not self.clips:
            raise ValueError("Action manifest has no clips")
        if self.anchor_clip not in self.clips:
            raise ValueError(f"Missing anchor clip: {self.anchor_clip}")
        cursor = 0
        for clip in sorted(self.clips.values(), key=lambda c: c.offset):
            if clip.length <= 0:
                raise ValueError(f"Clip {clip.clip_id} has invalid length {clip.length}")
            if clip.offset != cursor:
                raise ValueError(f"Clip {clip.clip_id} offset {clip.offset} != expected {cursor}")
            cursor += clip.length
        if cursor != self.total_frames:
            raise ValueError(f"Manifest total_frames {self.total_frames} != clip sum {cursor}")

    def clip_for_index(self, global_idx: int) -> ActionClip:
        for clip in self.clips.values():
            if clip.offset <= global_idx < clip.offset + clip.length:
                return clip
        return self.clips[self.anchor_clip]

    def clips_by_state(self, state: str) -> list[ActionClip]:
        return [c for c in self.clips.values() if c.state == state]

    def base_clips(self) -> list[ActionClip]:
        return [c for c in sorted(self.clips.values(), key=lambda x: x.offset) if c.state == "base"]

    def has_scene_layer(self) -> bool:
        return bool(self.clips_by_state("ambient"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "avatar_id": self.avatar_id,
            "fps": self.fps,
            "generator": self.generator,
            "portrait": self.portrait,
            "notes": self.notes,
            "anchor_clip": self.anchor_clip,
            "total_frames": self.total_frames,
            "clips": [c.to_dict() for c in sorted(self.clips.values(), key=lambda x: x.offset)],
        }

    def save(self, path: Path) -> None:
        self.validate()
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ActionManifest":
        raw = json.loads(path.read_text(encoding="utf-8"))
        clips = {item["clip_id"]: ActionClip.from_dict(item) for item in raw["clips"]}
        manifest = cls(
            version=int(raw.get("version", MANIFEST_VERSION)),
            avatar_id=str(raw["avatar_id"]),
            fps=int(raw.get("fps", 25)),
            generator=str(raw.get("generator", "echomimic_v3_flash")),
            portrait=str(raw.get("portrait", "")),
            notes=str(raw.get("notes", "")),
            anchor_clip=str(raw["anchor_clip"]),
            total_frames=int(raw["total_frames"]),
            clips=clips,
        )
        manifest.validate()
        return manifest


def load_manifest_for_avatar(avatar_dir: Path) -> ActionManifest | None:
    path = avatar_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    return ActionManifest.load(path)


def extract_directives(text: str) -> tuple[str, dict[str, str]]:
    """Strip [emotion:... action:...] directive tags from text and return (clean_text, directives)."""
    directives: dict[str, str] = {}

    def _collect(match: re.Match[str]) -> str:
        for pair in match.group("body").split():
            key, _, value = pair.partition(":")
            if key and value:
                directives[key.strip().lower()] = value.strip().lower()
        return ""

    cleaned = DIRECTIVE_RE.sub(_collect, text)
    return cleaned.strip(), directives


class DirectiveStreamFilter:
    """Streaming token filter that strips [emotion:... action:...] tags before TTS."""

    def __init__(self) -> None:
        self.latest: dict[str, str] = {}
        self._buf = ""

    def feed(self, tokens: Iterable[str]) -> Iterable[str]:
        for token in tokens:
            self._buf += token
            while self._buf:
                idx = self._buf.find("[")
                if idx == -1:
                    out, self._buf = self._buf, ""
                    yield out
                    break
                if idx > 0:
                    yield self._buf[:idx]
                    self._buf = self._buf[idx:]
                end = self._buf.find("]")
                if end == -1:
                    if len(self._buf) > 80:
                        out, self._buf = self._buf, ""
                        yield out
                    break
                candidate = self._buf[: end + 1]
                rest = self._buf[end + 1 :]
                match = DIRECTIVE_RE.fullmatch(candidate + " ")
                if match:
                    _, found = extract_directives(candidate)
                    self.latest.update(found)
                    self._buf = rest.lstrip()
                else:
                    yield candidate
                    self._buf = rest
        if self._buf:
            out, self._buf = self._buf, ""
            yield out


@dataclass
class ActionController:
    """Unified physical-cursor state machine supporting scene roaming + near-field elastic return.

    Key continuity guarantees:
    1. A single physical cursor `(clip_id, local_idx, direction)` tracks the avatar's actual pose
       across ambient, approach, depart, idle, listening, and speaking.
    2. When `base` clips exist, both near-field idle and neutral speaking share the same continuous
       base spine (zero-jump idle<->speaking continuity).
    3. Switching into or out of near-field branch clips (`listening`, `nod`, `shake`, `sway`, etc.)
       elastically glides/rewinds along the active clip's own real frames back to anchor `f=0`.
    4. When scene-layer clips (`ambient`, `approach`, `depart`) exist, prolonged idle smoothly
       departs into `ambient` roaming, and user input triggers `approach` back to the front anchor
       before releasing lip-synced speech.
    """

    manifest: ActionManifest
    listening_hold_s: float = 5.0
    ambient_idle_timeout_s: float = 20.0
    return_stride: int = 2
    start_in_ambient: bool = False
    _lock: Lock = field(default_factory=Lock, repr=False)
    _clip_id: str = ""
    _local_idx: int = 0
    _dir: int = 1
    _started: bool = False
    _queued_clip: str | None = None
    _queued_entry: int = 0
    _returning: bool = False
    _listening_until: float = 0.0
    _last_activity_at: float | None = None
    _last_request_key: Any = None
    _played_once_in_turn: set[str] = field(default_factory=set)
    _last_emitted_global: int = 0
    _clip_switches: int = 0
    _elastic_return_frames: int = 0
    _clip_counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.start_in_ambient and self.manifest.has_scene_layer():
            self._clip_id = self.manifest.clips_by_state("ambient")[0].clip_id
        else:
            self._clip_id = self._pick_default_clip("idle")
        self._local_idx = 0
        self._dir = 1
        self._last_emitted_global = self.manifest.clips[self._clip_id].offset

    @classmethod
    def from_avatar_dir(cls, avatar_dir: Path, expected_frames: int | None = None) -> "ActionController | None":
        manifest = load_manifest_for_avatar(avatar_dir)
        if manifest is None:
            return None
        if expected_frames is not None and manifest.total_frames != expected_frames:
            raise ValueError(
                f"Action manifest frame count {manifest.total_frames} != loaded avatar length {expected_frames}"
            )
        return cls(manifest=manifest)

    def _is_base(self, clip_id: str) -> bool:
        return self.manifest.clips[clip_id].state == "base"

    def _is_scene(self, clip_id: str) -> bool:
        return self.manifest.clips[clip_id].state in SCENE_STATES

    def is_in_scene_transition(self) -> bool:
        """Return True while the avatar is still in ambient/approach/depart and not yet at front anchor."""
        with self._lock:
            return self._is_scene(self._clip_id)

    def _pick_default_clip(self, state: str) -> str:
        bases = self.manifest.base_clips()
        if state in ("idle", "speaking") and bases:
            return bases[0].clip_id
        candidates = self.manifest.clips_by_state(state)
        if candidates:
            neutral = [c for c in candidates if c.emotion == "neutral" and c.action == "none"]
            return (neutral[0] if neutral else candidates[0]).clip_id
        return self.manifest.anchor_clip

    def _resolve_speaking_clip(self, emotion: str | None, action: str | None) -> str:
        speaking = self.manifest.clips_by_state("speaking")
        if not speaking:
            return self._pick_default_clip("speaking")
        if action and action != "none":
            for clip in speaking:
                if clip.action == action and clip.clip_id not in self._played_once_in_turn:
                    return clip.clip_id
        if emotion and emotion != "neutral":
            for clip in speaking:
                if clip.emotion == emotion and clip.action == "none":
                    return clip.clip_id
            for clip in speaking:
                if clip.emotion == emotion and clip.clip_id not in self._played_once_in_turn:
                    return clip.clip_id
        if self._is_base(self._clip_id):
            return self._clip_id
        return self._pick_default_clip("speaking")

    def _queue_transition(self, target_clip_id: str, entry_frame: int = 0) -> None:
        if target_clip_id == self._clip_id:
            self._queued_clip = None
            self._returning = False
            return
        self._queued_clip = target_clip_id
        self._queued_entry = max(0, entry_frame)
        self._returning = True

    def _switch_now(self, target_clip_id: str, entry_frame: int = 0) -> None:
        clip = self.manifest.clips[target_clip_id]
        if target_clip_id != self._clip_id:
            self._clip_switches += 1
        self._clip_id = target_clip_id
        self._local_idx = max(0, min(clip.length - 1, entry_frame))
        self._dir = 1
        self._queued_clip = None
        self._queued_entry = 0
        self._returning = False

    def _advance_locked(self) -> int:
        clip = self.manifest.clips[self._clip_id]

        if not self._started:
            self._started = True
            return self._emit_locked(clip, self._local_idx)

        # Elastic return-to-anchor path when a clip transition is queued.
        if self._returning and self._queued_clip is not None:
            target = self._queued_clip
            entry = self._queued_entry
            if self._local_idx == 0:
                self._switch_now(target, entry)
                clip = self.manifest.clips[self._clip_id]
                return self._emit_locked(clip, self._local_idx)

            # For closed-loop `once` speaking clips in their final third, finish forward to their anchor end.
            if clip.loop_mode == "once" and clip.state == "speaking" and self._local_idx >= (clip.length * 2) // 3:
                nxt = self._local_idx + max(1, self.return_stride)
                if nxt >= clip.length - 1:
                    self._played_once_in_turn.add(clip.clip_id)
                    final_entry = clip.return_frame if target == (clip.return_to or self._pick_default_clip("speaking")) else entry
                    self._switch_now(target, final_entry)
                    clip = self.manifest.clips[self._clip_id]
                    return self._emit_locked(clip, self._local_idx)
                self._local_idx = nxt
                self._elastic_return_frames += 1
                return self._emit_locked(clip, self._local_idx)

            # For `ambient` roaming loops, wait for nearest switch_frame or jump cleanly to `approach[0]`.
            if clip.state == "ambient":
                if clip.can_switch_at(self._local_idx):
                    self._switch_now(target, entry)
                    clip = self.manifest.clips[self._clip_id]
                    return self._emit_locked(clip, self._local_idx)
                # Fast glide toward next switch point (or immediate handoff if none within 8 frames).
                future_switches = [sf for sf in clip.switch_frames if sf > self._local_idx]
                if future_switches and (future_switches[0] - self._local_idx) <= 8:
                    self._local_idx = min(future_switches[0], self._local_idx + max(1, self.return_stride))
                    self._elastic_return_frames += 1
                    if self._local_idx == future_switches[0]:
                        self._switch_now(target, entry)
                        clip = self.manifest.clips[self._clip_id]
                    return self._emit_locked(clip, self._local_idx)
                self._switch_now(target, entry)
                clip = self.manifest.clips[self._clip_id]
                return self._emit_locked(clip, self._local_idx)

            # Otherwise elastically rewind along this clip's own real frames back toward f=0.
            stride = max(1, self.return_stride)
            if self._local_idx > 36:
                stride = max(stride, 3)
            self._local_idx = max(0, self._local_idx - stride)
            self._dir = -1
            self._elastic_return_frames += 1
            if self._local_idx == 0:
                self._switch_now(target, entry)
                clip = self.manifest.clips[self._clip_id]
                return self._emit_locked(clip, self._local_idx)
            return self._emit_locked(clip, self._local_idx)

        # Normal steady progression inside current clip.
        if clip.loop_mode == "once":
            if self._local_idx + 1 < clip.length:
                self._local_idx += 1
                return self._emit_locked(clip, self._local_idx)
            if clip.state == "speaking":
                self._played_once_in_turn.add(clip.clip_id)
            if clip.state == "depart":
                ambient_clips = self.manifest.clips_by_state("ambient")
                dest = clip.return_to or (ambient_clips[0].clip_id if ambient_clips else self._pick_default_clip("idle"))
                self._switch_now(dest, clip.return_frame)
            elif clip.state == "approach":
                dest = self._queued_clip or clip.return_to or self._pick_default_clip("idle")
                if dest not in self.manifest.clips:
                    dest = self._pick_default_clip("idle")
                self._switch_now(dest, clip.return_frame)
            else:
                dest = self._queued_clip or clip.return_to or self._pick_default_clip("speaking")
                if dest not in self.manifest.clips:
                    dest = self._pick_default_clip("speaking")
                self._switch_now(dest, clip.return_frame)
            clip = self.manifest.clips[self._clip_id]
            return self._emit_locked(clip, self._local_idx)

        if clip.loop_mode == "loop":
            self._local_idx = (self._local_idx + 1) % clip.length
            return self._emit_locked(clip, self._local_idx)

        # Default: pingpong (0 -> L-1 -> 0), optionally rotating to `next_clip` at f=0.
        if clip.length <= 1:
            return self._emit_locked(clip, 0)
        nxt = self._local_idx + self._dir
        if nxt >= clip.length:
            self._dir = -1
            self._local_idx = clip.length - 2
        elif nxt < 0:
            self._dir = 1
            if clip.next_clip and clip.next_clip in self.manifest.clips and clip.next_clip != clip.clip_id:
                self._switch_now(clip.next_clip, 1 if self.manifest.clips[clip.next_clip].length > 1 else 0)
                clip = self.manifest.clips[self._clip_id]
                return self._emit_locked(clip, self._local_idx)
            self._local_idx = 1
        elif nxt == 0 and self._dir == -1 and clip.next_clip and clip.next_clip in self.manifest.clips:
            self._switch_now(clip.next_clip, 0)
            clip = self.manifest.clips[self._clip_id]
            return self._emit_locked(clip, self._local_idx)
        else:
            self._local_idx = nxt
        return self._emit_locked(clip, self._local_idx)

    def _emit_locked(self, clip: ActionClip, local_idx: int) -> int:
        gidx = clip.offset + local_idx
        self._last_emitted_global = gidx
        self._clip_counts[clip.clip_id] = self._clip_counts.get(clip.clip_id, 0) + 1
        return gidx

    def last_index(self) -> int:
        with self._lock:
            return self._last_emitted_global

    def on_user_input(self, *, interrupted: bool = False, now: float | None = None) -> None:
        ts = monotonic() if now is None else now
        with self._lock:
            self._last_activity_at = ts
            self._listening_until = ts + self.listening_hold_s
            cur_state = self.manifest.clips[self._clip_id].state

            # If currently roaming in scene (`ambient`), trigger `approach` to walk up to camera!
            if cur_state == "ambient":
                approaches = self.manifest.clips_by_state("approach")
                target = approaches[0].clip_id if approaches else self._pick_default_clip("idle")
                self._queue_transition(target, entry_frame=0)
                return

            # If currently walking away (`depart`), elastically rewind back to front anchor `base_a[0]`!
            if cur_state == "depart":
                self._queue_transition(self._pick_default_clip("idle"), entry_frame=0)
                return

            # If already walking toward camera (`approach`), let it finish into near-field naturally.
            if cur_state == "approach":
                return

            listening = self.manifest.clips_by_state("listening")
            if not listening:
                return
            target = listening[0].clip_id
            if self._clip_id != target:
                self._queue_transition(target, entry_frame=0)

    def on_interrupt(self, now: float | None = None) -> None:
        self.on_user_input(interrupted=True, now=now)

    def next_idle_index(self, now: float | None = None) -> int:
        ts = monotonic() if now is None else now
        with self._lock:
            if self._last_activity_at is None:
                self._last_activity_at = ts
            cur_state = self.manifest.clips[self._clip_id].state

            # Let active `approach` or `depart` transitions run to completion unless interrupted.
            if cur_state in ("approach", "depart"):
                return self._advance_locked()

            # Stay in `ambient` roaming unless woken by `on_user_input`.
            if cur_state == "ambient":
                return self._advance_locked()

            has_listen = bool(self.manifest.clips_by_state("listening"))
            if ts < self._listening_until and has_listen:
                desired = self._pick_default_clip("listening")
                if self._clip_id != desired and self._queued_clip != desired:
                    self._queue_transition(desired, entry_frame=0)
                return self._advance_locked()

            # Prolonged idle -> transition from near-field base spine into `depart` -> `ambient`.
            if (
                self.manifest.has_scene_layer()
                and self.ambient_idle_timeout_s > 0
                and (ts - self._last_activity_at) >= self.ambient_idle_timeout_s
            ):
                departs = self.manifest.clips_by_state("depart")
                target = departs[0].clip_id if departs else self.manifest.clips_by_state("ambient")[0].clip_id
                if self._queued_clip != target:
                    self._queue_transition(target, entry_frame=0)
                return self._advance_locked()

            # Normal near-field idle: stay seamlessly on current base clip if already on base.
            if not self._is_base(self._clip_id):
                desired = self._pick_default_clip("idle")
                if self._clip_id != desired and self._queued_clip != desired:
                    self._queue_transition(desired, entry_frame=0)
            else:
                if self._queued_clip is not None and not self._is_base(self._queued_clip):
                    self._queued_clip = None
                    self._returning = False
            return self._advance_locked()

    def next_speaking_index(self, userdata: dict[str, Any] | None = None, now: float | None = None) -> int:
        ts = monotonic() if now is None else now
        meta = userdata or {}
        req_key = meta.get("request_id") or meta.get("_cival_request_started_perf")
        emotion = meta.get("action_emotion") or meta.get("emotion")
        action = meta.get("action_name") or meta.get("action")

        with self._lock:
            self._last_activity_at = ts
            new_turn = req_key is not None and req_key != self._last_request_key
            if new_turn:
                self._last_request_key = req_key
                self._played_once_in_turn.clear()
                self._listening_until = 0.0

            # Never emit a `skip_musetalk` scene-layer frame for lip-synced speaking.
            if self._is_scene(self._clip_id):
                self._switch_now(self._pick_default_clip("speaking"), entry_frame=0)

            desired = self._resolve_speaking_clip(emotion, action)
            cur_clip = self.manifest.clips[self._clip_id]
            if cur_clip.loop_mode == "once" and cur_clip.state == "speaking" and not self._returning:
                if desired == self._pick_default_clip("speaking") or self._is_base(desired):
                    return self._advance_locked()

            if self._returning and self._queued_clip is not None:
                queued_meta = self.manifest.clips[self._queued_clip]
                if queued_meta.state == "speaking" and queued_meta.action != "none" and self._is_base(desired):
                    return self._advance_locked()

            if desired != self._clip_id:
                if self._queued_clip != desired:
                    self._queue_transition(desired, entry_frame=0)
            else:
                self._queued_clip = None
                self._returning = False
            return self._advance_locked()

    def clip_id_for_index(self, global_idx: int) -> str:
        return self.manifest.clip_for_index(global_idx).clip_id

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "action_clip_switches": self._clip_switches,
                "action_elastic_return_frames": self._elastic_return_frames,
                "action_clip_frames": dict(self._clip_counts),
            }


class ClipCrossfader:
    """Subtle cosine cross-fader at anchor clip switches (disabled within the same clip)."""

    def __init__(self, transition_frames: int = 2) -> None:
        self.transition_frames = max(0, int(transition_frames))
        self._clip_queue: deque[str] = deque()
        self._last_clip: str | None = None
        self._last_frame: Any = None
        self._from_frame: Any = None
        self._remaining: int = 0
        self.transitions_applied: int = 0

    def enqueue_clip(self, clip_id: str) -> None:
        self._clip_queue.append(clip_id)

    def apply(self, frame: Any) -> Any:
        clip_id = self._clip_queue.popleft() if self._clip_queue else self._last_clip
        if (
            self.transition_frames > 0
            and self._last_frame is not None
            and clip_id is not None
            and self._last_clip is not None
            and clip_id != self._last_clip
            and getattr(self._last_frame, "shape", None) == getattr(frame, "shape", None)
        ):
            self._from_frame = self._last_frame.copy()
            self._remaining = self.transition_frames
            self.transitions_applied += 1
        self._last_clip = clip_id

        output = frame
        if self._remaining > 0 and self._from_frame is not None:
            step = self.transition_frames - self._remaining + 1
            alpha = 0.5 * (1.0 - math.cos(math.pi * step / (self.transition_frames + 1)))
            import cv2
            output = cv2.addWeighted(self._from_frame, 1.0 - alpha, frame, alpha, 0.0)
            self._remaining -= 1
            if self._remaining == 0:
                self._from_frame = None
        self._last_frame = output
        return output
