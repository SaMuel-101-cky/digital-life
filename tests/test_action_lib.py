import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from realtime.action_lib import (
    ActionClip,
    ActionController,
    ActionManifest,
    ClipCrossfader,
    DirectiveStreamFilter,
    extract_directives,
)
from realtime.prepare_echomimic import select_switch_frames


def _sample_manifest() -> ActionManifest:
    clips = {
        "base_a": ActionClip(
            clip_id="base_a", state="base", offset=0, length=5,
            loop_mode="pingpong", switch_frames=(0,), next_clip="base_b",
        ),
        "base_b": ActionClip(
            clip_id="base_b", state="base", offset=5, length=4,
            loop_mode="pingpong", switch_frames=(0,), next_clip="base_a",
        ),
        "listening": ActionClip(
            clip_id="listening", state="listening", offset=9, length=5,
            loop_mode="pingpong", switch_frames=(0,),
        ),
        "gesture": ActionClip(
            clip_id="gesture", state="speaking", offset=14, length=4,
            loop_mode="once", emotion="warm", action="gesture", switch_frames=(0,),
            return_to="base_a", return_frame=0,
        ),
    }
    return ActionManifest(
        avatar_id="echomimic_p1_v1",
        fps=25,
        total_frames=18,
        anchor_clip="base_a",
        clips=clips,
    )


class ActionLibTests(unittest.TestCase):
    def test_manifest_roundtrip_and_validation(self):
        manifest = _sample_manifest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "action_manifest.json"
            manifest.save(path)
            loaded = ActionManifest.load(path)
        self.assertEqual(loaded.total_frames, 18)
        self.assertEqual(loaded.clip_for_index(0).clip_id, "base_a")
        self.assertEqual(loaded.clip_for_index(6).clip_id, "base_b")
        self.assertEqual(loaded.clip_for_index(10).clip_id, "listening")
        self.assertEqual(loaded.clip_for_index(15).clip_id, "gesture")

    def test_directive_filter_strips_split_tokens(self):
        cleaned, d = extract_directives("[emotion:warm action:gesture] 你好呀！")
        self.assertEqual(cleaned, "你好呀！")
        self.assertEqual(d, {"emotion": "warm", "action": "gesture"})

        filt = DirectiveStreamFilter()
        chunks = ["[emo", "tion:warm ", "action:nod] 好的，", "没[问题]！"]
        out = "".join(filt.feed(chunks))
        self.assertEqual(out, "好的，没[问题]！")
        self.assertEqual(filt.latest, {"emotion": "warm", "action": "nod"})

    def test_idle_and_neutral_speaking_share_continuous_base_spine(self):
        ctrl = ActionController(_sample_manifest(), listening_hold_s=2.0, return_stride=2)
        # Idle advances smoothly along base_a: 0, 1, 2
        self.assertEqual([ctrl.next_idle_index(now=0.0) for _ in range(3)], [0, 1, 2])
        # Normal speaking continues from the EXACT same cursor without jumping! 3, 4, 3
        meta = {"request_id": "turn1", "status": "start"}
        self.assertEqual([ctrl.next_speaking_index(meta) for _ in range(3)], [3, 4, 3])
        # Returning to idle continues seamlessly on the exact same base_a cursor: 2, 1, 0 -> rotates to base_b (5)
        self.assertEqual([ctrl.next_idle_index(now=1.0) for _ in range(4)], [2, 1, 5, 6])
        self.assertEqual(ctrl.stats()["action_elastic_return_frames"], 0)

    def test_elastic_rewind_and_once_gesture_return(self):
        ctrl = ActionController(_sample_manifest(), listening_hold_s=2.0, return_stride=2)
        # Start on base_a: 0, 1, 2, 3
        self.assertEqual([ctrl.next_idle_index(now=0.0) for _ in range(4)], [0, 1, 2, 3])
        # Interrupt at local_idx=3 -> elastically glides back 3 -> 1 -> 0(listening[0]=9) -> 10 -> 11
        ctrl.on_interrupt(now=1.0)
        seq = [ctrl.next_idle_index(now=1.1 + i * 0.04) for i in range(4)]
        self.assertEqual(seq, [1, 9, 10, 11])
        # Speaking requests gesture while at listening local_idx=2 (global 11):
        # Elastically rewinds listening 2 -> 0 (enters gesture[0]=14), plays 14, 15, 16, 17, then hands off to base_a[0]=0!
        meta_g = {"request_id": "turn2", "action_name": "gesture", "status": "start"}
        meta_c = {"request_id": "turn2"}
        speak_seq = [ctrl.next_speaking_index(meta_g if i == 0 else meta_c) for i in range(6)]
        self.assertEqual(speak_seq, [14, 15, 16, 17, 0, 1])

    def test_neutral_continuation_does_not_cancel_queued_gesture_during_rewind(self):
        ctrl = ActionController(_sample_manifest(), listening_hold_s=2.0, return_stride=1)
        # Advance to listening local_idx=3 (global 12)
        ctrl.on_interrupt(now=0.0)
        self.assertEqual([ctrl.next_idle_index(now=0.1 * i) for i in range(5)], [0, 9, 10, 11, 12])
        # Frame 0 of speech requests gesture; subsequent frames have neutral metadata while rewinding 3->2->1->0
        meta_g = {"request_id": "turn3", "action_name": "gesture", "status": "start"}
        meta_c = {"request_id": "turn3", "action_name": "none"}
        seq = [ctrl.next_speaking_index(meta_g if i == 0 else meta_c) for i in range(8)]
        # Rewinds listening 11, 10, then enters gesture 14, 15, 16, 17, then returns to base_a 0, 1
        self.assertEqual(seq, [11, 10, 14, 15, 16, 17, 0, 1])

    def test_infer_uses_predict_indices_when_action_controller_attached(self):
        from realtime.playback import Packet, infer

        model = MagicMock()
        model.predict_indices.side_effect = lambda chunks, positions, frame_ids: frame_ids
        avatar = SimpleNamespace(
            batch_size=4,
            opt=SimpleNamespace(fps=25),
            asr=SimpleNamespace(stride_left_size=10),
            _muse=model,
            _actions=ActionController(_sample_manifest()),
            _inferred=0,
            _inference_seconds=0,
        )
        frame_ids = [14, 15, 16, 17, 0]
        packets = [
            Packet([SimpleNamespace(userdata={"status": "start" if i == 0 else ""})], fid, lambda _: False)
            for i, fid in enumerate(frame_ids)
        ]
        infer(avatar, [np.zeros(320)], 0, packets, Event())
        self.assertEqual([c.args[2] for c in model.predict_indices.call_args_list], [[14, 15], [16, 17, 0]])
        self.assertEqual([p.prediction for p in packets], frame_ids)

    def test_crossfader_blends_on_clip_change_only(self):
        fader = ClipCrossfader(transition_frames=2)
        black = np.zeros((16, 16, 3), dtype=np.uint8)
        white = np.full((16, 16, 3), 200, dtype=np.uint8)

        fader.enqueue_clip("base_a")
        out0 = fader.apply(black)
        self.assertEqual(int(out0.mean()), 0)

        # Same clip -> no blend
        fader.enqueue_clip("base_a")
        out_same = fader.apply(white)
        self.assertEqual(fader.transitions_applied, 0)
        self.assertEqual(int(out_same.mean()), 200)

        # Clip switch -> cosine blend
        fader.enqueue_clip("gesture")
        out1 = fader.apply(black)
        self.assertEqual(fader.transitions_applied, 1)
        self.assertTrue(0 < int(out1.mean()) < 200)

    def test_select_switch_frames_picks_low_anchor_distance(self):
        scores = [0.0, 5.0, 8.0, 9.0, 1.0, 7.0, 8.5, 0.5]
        switches = select_switch_frames(scores, max_points=3, min_gap=2)
        self.assertIn(0, switches)
        self.assertIn(7, switches)

    def test_scene_layer_ambient_approach_depart_lifecycle(self):
        clips = {
            "ambient_roam": ActionClip(
                clip_id="ambient_roam", state="ambient", offset=0, length=4,
                loop_mode="loop", switch_frames=(0, 2), skip_musetalk=True,
            ),
            "approach_cam": ActionClip(
                clip_id="approach_cam", state="approach", offset=4, length=3,
                loop_mode="once", return_to="base_a", return_frame=0, skip_musetalk=True,
            ),
            "depart_cam": ActionClip(
                clip_id="depart_cam", state="depart", offset=7, length=3,
                loop_mode="once", return_to="ambient_roam", return_frame=0, skip_musetalk=True,
            ),
            "base_a": ActionClip(
                clip_id="base_a", state="base", offset=10, length=4,
                loop_mode="pingpong", switch_frames=(0,),
            ),
            "head_shake": ActionClip(
                clip_id="head_shake", state="speaking", offset=14, length=3,
                loop_mode="once", action="shake", return_to="base_a", return_frame=0,
            ),
        }
        manifest = ActionManifest(
            avatar_id="scene_p1_v1", fps=25, total_frames=17, anchor_clip="base_a", clips=clips,
        )
        ctrl = ActionController(manifest, ambient_idle_timeout_s=5.0, return_stride=2, start_in_ambient=True)
        self.assertTrue(ctrl.is_in_scene_transition())
        # Ambient roam loops [0, 1]
        self.assertEqual([ctrl.next_idle_index(now=0.0), ctrl.next_idle_index(now=0.04)], [0, 1])
        # User input wakes avatar -> approaches camera [4, 5, 6] -> lands on base_a[0]=10
        ctrl.on_user_input(now=0.08)
        seq = [ctrl.next_idle_index(now=0.12 + 0.04 * i) for i in range(5)]
        self.assertEqual(seq, [4, 5, 6, 10, 11])
        self.assertFalse(ctrl.is_in_scene_transition())
        # Speak with shake action -> elastically glides to base_a[0] then plays head_shake [14, 15, 16] -> base_a[0]=10
        meta = {"request_id": "s1", "action_name": "shake", "status": "start"}
        speak = [ctrl.next_speaking_index(meta, now=1.0) for _ in range(5)]
        self.assertEqual(speak, [14, 15, 16, 10, 11])
        # Prolonged idle (>5s) triggers depart [7, 8, 9] -> ambient_roam [0]
        idle_after = [ctrl.next_idle_index(now=10.0 + 0.04 * i) for i in range(5)]
        self.assertEqual(idle_after, [7, 8, 9, 0, 1])
        self.assertTrue(ctrl.is_in_scene_transition())


if __name__ == "__main__":
    unittest.main()
