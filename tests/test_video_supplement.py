"""Unit tests for new video single-module benchmarks (20..23) and E2E-19..21."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from eval.e2e.e2e_suite import E2E_CASES, HERE as E2E_HERE, plan
from eval.e2e.run_live_e2e_case import VIDEO_WORKERS, build_server_command, resolve_tts_transport
from eval.models import run_avatar_suite as suite
from eval.models.video_bench_runner import build_parser as video_runner_parser, resolve_ditto_backend
from integrations.ditto.worker import resolve_paths as ditto_resolve_paths
from integrations.ditto.worker import sdk_portrait_path
from integrations.flashhead.worker import resolve_paths as flashhead_resolve_paths
from integrations.liveportrait.launcher import DEFAULT_WORKER_PORTS, add_backend


class NewVideoSingleModuleTests(unittest.TestCase):
    def test_cases_20_to_23_registered_in_suite(self):
        self.assertEqual(suite.NEW_VIDEO_CASES, ("20", "21", "22", "23"))
        expected = {
            "20": ("SoulX-FlashHead", "flashhead", "speech.wav", "SoulX-FlashHead Lite"),
            "21": ("SoulX-FlashHead", "flashhead", "speech.wav", "SoulX-FlashHead Pro"),
            "22": ("ditto-talkinghead", "ditto", "speech.wav", "Ditto-TalkingHead"),
            "23": ("echomimic_v3", "echomimicv3", "speech.wav", "EchoMimic V3 Flash"),
        }
        for case, (repo_name, env_name, drive, model_name) in expected.items():
            self.assertEqual(suite.AVATARS[case], (repo_name, env_name, drive))
            self.assertEqual(suite.MODELS[case], model_name)

    def test_case_command_routes_new_video_cases_to_avatar_bench(self):
        args = SimpleNamespace(
            local_root=Path("workspace"),
            assets_root=Path("workspace/test_assets/video"),
            runs=2,
            label="M4090",
            gpu_index=0,
            echo_config=None,
            musetalk_fp16=False,
            seed=42,
            flashhead_no_compile=True,
            ditto_data_root=Path("checkpoints/ditto_pytorch"),
            ditto_cfg_pkl=Path("checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"),
            echomimicv3_steps=8,
            echomimicv3_video_length=81,
            echomimicv3_size=768,
            echomimicv3_gpu_mode="sequential_cpu_offload",
        )
        for case in suite.NEW_VIDEO_CASES:
            cmd, cwd = suite.case_command(args, case, Path("out"), Path(f"out/M4090-{case}"))
            self.assertEqual(cmd[2], str(suite.HERE / "avatar_bench.py"))
            self.assertEqual(cmd[3], case)
            self.assertIn("--local-root", cmd)
            self.assertIn("--source", cmd)
            self.assertIn("--drive", cmd)
            self.assertTrue(str(cwd).endswith(suite.AVATARS[case][0]))
            if case in ("20", "21"):
                self.assertIn("--flashhead-no-compile", cmd)
            if case == "22":
                self.assertIn("--ditto-data-root", cmd)
                self.assertIn("--ditto-cfg-pkl", cmd)
            if case == "23":
                self.assertIn("--echomimicv3-steps", cmd)

    def test_case_command_accepts_custom_video_inputs(self):
        args = SimpleNamespace(
            local_root=Path("workspace"),
            assets_root=Path("workspace/test_assets/video"),
            runs=1, label="M4090", gpu_index=0, echo_config=None,
            musetalk_fp16=False, seed=42,
        )
        for case in ("20", "21", "22"):
            cmd, _ = suite.case_command(args, case, Path("out"), Path("out/case"))
            self.assertEqual(cmd[cmd.index("--source") + 1], str(args.assets_root / "portrait.png"))
            self.assertEqual(cmd[cmd.index("--drive") + 1], str(args.assets_root / "speech.wav"))

        args.video_source = Path("素材/成年男性.png")
        args.video_drive = Path("素材/P1_成年男性_reference_3-10s.wav")
        for case in ("20", "21", "22"):
            cmd, _ = suite.case_command(args, case, Path("out"), Path("out/case"))
            self.assertEqual(cmd[cmd.index("--source") + 1], str(args.video_source))
            self.assertEqual(cmd[cmd.index("--drive") + 1], str(args.video_drive))

    def test_video_runner_parser_and_ditto_backend_fallback(self):
        parsed = video_runner_parser().parse_args([
            "20", "--repo", "repo", "--source", "p.png", "--drive", "s.wav", "--output", "out.mp4",
        ])
        self.assertEqual(parsed.case, "20")
        self.assertEqual(parsed.seed, 42)
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            with patch("importlib.util.find_spec", return_value=None):
                data_root, cfg_pkl, backend = resolve_ditto_backend(repo, None, None)
            self.assertEqual(backend, "pytorch")
            self.assertTrue(data_root.as_posix().endswith("checkpoints/ditto_pytorch"))
            self.assertTrue(cfg_pkl.as_posix().endswith("checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"))


class NewVideoWorkerAndE2ETests(unittest.TestCase):
    def test_ditto_unicode_portrait_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "成年男性.png"
            image = np.full((32, 24, 3), 123, dtype=np.uint8)
            source.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            with sdk_portrait_path(source) as alias:
                if os.name == "nt":
                    self.assertTrue(alias.isascii())
                np.testing.assert_array_equal(cv2.imread(alias), image)
            self.assertTrue(source.exists())
            if os.name == "nt":
                self.assertFalse(Path(alias).exists())

    def test_worker_default_paths_and_ports(self):
        self.assertEqual(DEFAULT_WORKER_PORTS["flashhead_lite"], 9873)
        self.assertEqual(DEFAULT_WORKER_PORTS["flashhead_pro"], 9874)
        self.assertEqual(DEFAULT_WORKER_PORTS["ditto"], 9875)
        self.assertEqual(VIDEO_WORKERS["flashhead_lite"], 9873)
        self.assertEqual(VIDEO_WORKERS["flashhead_pro"], 9874)
        self.assertEqual(VIDEO_WORKERS["ditto"], 9875)

        checkout, portrait, ckpt, w2v = flashhead_resolve_paths(Path("resources"), None, None, None)
        self.assertTrue(checkout.as_posix().endswith("resources/local_models/repos/avatar_animation/SoulX-FlashHead"))
        self.assertTrue(portrait.as_posix().endswith("resources/test_assets/video/portrait.png"))
        self.assertIn("SoulX-FlashHead-1_3B", ckpt.as_posix())
        self.assertIn("wav2vec2-base-960h", w2v.as_posix())

        with patch("importlib.util.find_spec", return_value=None):
            d_checkout, d_portrait, d_root, d_cfg, backend = ditto_resolve_paths(Path("resources"), None, None, None)
        self.assertTrue(d_checkout.as_posix().endswith("resources/local_models/repos/avatar_animation/ditto-talkinghead"))
        self.assertTrue(d_portrait.as_posix().endswith("resources/test_assets/video/portrait.png"))
        self.assertEqual(backend, "pytorch")
        self.assertTrue(d_root.as_posix().endswith("checkpoints/ditto_pytorch"))
        self.assertTrue(d_cfg.as_posix().endswith("v0.4_hubert_cfg_pytorch.pkl"))

    def test_e2e_19_to_21_plan_and_routing(self):
        self.assertIn("E2E-19", E2E_CASES)
        self.assertIn("E2E-20", E2E_CASES)
        self.assertIn("E2E-21", E2E_CASES)
        config = json.loads((E2E_HERE / "e2e_cases.json").read_text(encoding="utf-8-sig"))

        expected = {
            "E2E-19": ("flashhead_lite", 9873),
            "E2E-20": ("flashhead_pro", 9874),
            "E2E-21": ("ditto", 9875),
        }
        for case, (model, worker_port) in expected.items():
            c, jobs = plan(case, config, "chat", "both", 2)
            self.assertEqual(c["stage"], "video_supplement")
            self.assertEqual(c["model"], model)
            self.assertEqual(c["avatar"], model)
            self.assertEqual(c["worker_port"], worker_port)
            self.assertEqual(c["tts"], "cosyvoice3")
            self.assertEqual(c["tts_server"], "http://127.0.0.1:9891")
            self.assertEqual(c["emotion"], "off")
            self.assertEqual(jobs, [("long", 210, 5), ("interrupt-01", 60, 2), ("interrupt-02", 60, 2)])

            transport, server = resolve_tts_transport(c["tts"], c["tts_server"])
            self.assertEqual(transport, "cosyvoice")
            self.assertEqual(server, "http://127.0.0.1:9891")

            cmd, _ = build_server_command(
                Path("resources"), model, c["avatar"], transport, server, 18014, "", "",
                portrait=Path("portrait.png"), worker_port=worker_port,
            )
            self.assertEqual(cmd[2:4], ["-m", "integrations.liveportrait.launcher"])
            self.assertEqual(cmd[cmd.index("--model") + 1], model)
            self.assertEqual(cmd[cmd.index("--worker-port") + 1], str(worker_port))
            self.assertEqual(cmd[cmd.index("--tts") + 1], "cosyvoice")
            self.assertEqual(cmd[cmd.index("--tts-server") + 1], "http://127.0.0.1:9891")

    def test_launcher_and_avatar_registration_for_flashhead_and_ditto(self):
        from tests import test_cosyvoice  # Sets the local LiveTalking import path.
        import integrations.liveportrait.avatar as avatar_mod
        import registry

        registered = registry.list_plugins("avatar")["avatar"]
        self.assertIn("flashhead_lite", registered)
        self.assertIn("flashhead_pro", registered)
        self.assertIn("ditto", registered)

        source = """def main():
    _avatar_modules = {
        'musetalk': 'avatars.musetalk_avatar',
    }
    if opt.model == 'musetalk':
        model = 'muse'
    else:
        model = 'other'
    return model, _avatar_modules
"""
        for model in ("flashhead_lite", "flashhead_pro", "ditto"):
            patched = add_backend(source, model)
            self.assertIn(f"{model!r}: 'integrations.liveportrait.avatar'", patched)
            self.assertIn(f"if opt.model == {model!r}:", patched)

        with tempfile.TemporaryDirectory() as folder:
            img_path = Path(folder) / "rect.png"
            img = np.zeros((400, 800, 3), dtype=np.uint8)
            cv2.imwrite(str(img_path), img)
            prev = {k: os.environ.get(k) for k in ("AVATAR_WORKER_PORTRAIT", "AVATAR_WORKER_MODEL")}
            try:
                os.environ["AVATAR_WORKER_PORTRAIT"] = str(img_path)
                for fh_model in ("flashhead_lite", "flashhead_pro"):
                    os.environ["AVATAR_WORKER_MODEL"] = fh_model
                    loaded_fh = avatar_mod.load_avatar(fh_model)
                    self.assertEqual(loaded_fh.shape[:2], (512, 512))

                os.environ["AVATAR_WORKER_MODEL"] = "ditto"
                loaded_ditto = avatar_mod.load_avatar("ditto")
                self.assertEqual(loaded_ditto.shape[:2], (256, 512))
            finally:
                for k, v in prev.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


class WorkbenchIntegrationTests(unittest.TestCase):
    def test_lite_realtime_launch_is_opt_in(self):
        from workbench import app as wb
        import wave

        def normalize(cmd, **kwargs):
            with wave.open(str(cmd[-1]), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", ""))
                out.writeframes(bytes(32000))
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(wb, "ROOT", Path(tmp)), \
                patch.object(wb, "python_for", return_value=Path("python.exe")), \
                patch.object(wb.subprocess, "run", side_effect=normalize), \
                patch.dict(os.environ, E2E_API_KEY="test", E2E_BASE_URL="test", E2E_MODEL="test"):
            for preset, enabled, mode in [("E2E-19", False, "standard"),
                                          ("FlashHead Lite 实时优化", True, "standard"),
                                          ("FlashHead Lite 实时优化", True, "audio")]:
                controller = wb.Controller(Path("ffmpeg.exe"), None)
                with patch.object(controller, "launch") as launch:
                    image = cv2.imencode(".png", np.zeros((128,128,3), np.uint8))[1].tobytes()
                    controller.start(preset, *wb.PRESETS[preset], image, b"test", "test", None, mode)
                    if enabled:
                        self.assertEqual(launch.call_args_list[0].kwargs["env"]["CIVAL_LITE_SHORT_START"], mode)
                    self.assertEqual(controller.state["phase"], "ready", controller.state)
                    tts, video, live = [call.args[2] for call in launch.call_args_list]
                    self.assertEqual("--realtime" in tts, enabled)
                    self.assertEqual("--lite-realtime" in video, enabled)
                    self.assertEqual("--smooth-chat" in live, enabled)
                    self.assertEqual(live[live.index("--model")+1], "flashhead_lite")

    def test_workbench_registers_e2e_19_to_21_and_matches_frontend(self):
        from workbench import app as wb

        self.assertEqual(wb.CONTROLLER_VERSION, 12)
        self.assertEqual(wb.PRESETS["FlashHead Lite 实时优化"], ("flashhead_lite_realtime", "cosyvoice3"))
        self.assertEqual(wb.PRESETS["E2E-19B"], ("flashhead_lite_inhale", "cosyvoice3"))
        self.assertIn("flashhead_lite_inhale", wb.VIDEO_MODELS)
        self.assertEqual(wb.WEB, Path(wb.__file__).resolve().parent / "web")
        self.assertEqual(wb.PRESETS["E2E-19"], ("flashhead_lite", "cosyvoice3"))
        self.assertEqual(wb.PRESETS["E2E-20"], ("flashhead_pro", "cosyvoice3"))
        self.assertEqual(wb.PRESETS["E2E-21"], ("ditto", "cosyvoice3"))
        for model in ("flashhead_lite", "flashhead_pro", "ditto"):
            self.assertIn(model, wb.VIDEO_MODELS)
        self.assertIn("cosyvoice3", wb.TTS_MODELS)
        self.assertIn("cosyvoice3", wb.STAGE_LABELS)

        html = (wb.WEB / "experiment.html").read_text(encoding="utf-8")
        js = (wb.WEB / "experiment.js").read_text(encoding="utf-8")
        self.assertIn("experiment.js?v=12", html)
        self.assertIn("EXPECTED_CONTROLLER_VERSION = 12", js)
        self.assertIn('value="flashhead_lite_realtime"', html)
        self.assertIn('video: "flashhead_lite_realtime", tts: "cosyvoice3"', js)
        self.assertIn('value="flashhead_lite_inhale"', html)
        self.assertIn('id: "E2E-19B"', js)
        for token in ('value="flashhead_lite"', 'value="flashhead_pro"', 'value="ditto"', 'value="cosyvoice3"'):
            self.assertIn(token, html)
        for token in ('id: "E2E-19"', 'id: "E2E-20"', 'id: "E2E-21"', "cosyvoice3:"):
            self.assertIn(token, js)


if __name__ == "__main__":
    unittest.main()
