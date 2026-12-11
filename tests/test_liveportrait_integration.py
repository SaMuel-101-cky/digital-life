import ast
from pathlib import Path
import tempfile
import unittest

class LaunchTests(unittest.TestCase):
    def test_combined_launcher_selects_current_cosyvoice(self):
        from run_liveportrait import launch_arguments
        argv = launch_arguments(Path("local/LiveTalking"), "cosyvoice", "http://127.0.0.1:9881", ["--listenport", "8012"])
        self.assertIn("cosyvoice", argv)
        self.assertIn("http://127.0.0.1:9881", argv)
        self.assertEqual(argv[-6:], ["--model", "liveportrait", "--fps", "25", "--max_session", "1"])

    def test_backend_runs_the_local_avatar_load_path(self):
        from run_liveportrait import add_backend
        source = """def main():
    _avatar_modules = {
        'musetalk': 'avatars.musetalk_avatar',
    }
    if opt.model == 'musetalk':
        model = 'muse'
    else:
        model = 'other'
    return model, global_avatars[opt.avatar_id], _avatar_modules['liveportrait']
"""
        from types import SimpleNamespace
        namespace = {"opt": SimpleNamespace(model="liveportrait", avatar_id="person"),
                     "global_avatars": {}, "load_model": lambda opt: "worker",
                     "load_avatar": lambda name: "portrait"}
        exec(compile(add_backend(source), "fixture", "exec"), namespace)
        self.assertEqual(namespace["main"](), ("worker", "portrait", "liveportrait_avatar"))

    def test_unknown_upstream_layout_is_rejected(self):
        from run_liveportrait import add_backend
        with self.assertRaises(RuntimeError):
            add_backend("def main(): pass")

    def test_eval_routes_liveportrait_with_cosyvoice(self):
        from eval.run_live_e2e_case import build_server_command
        command, _ = build_server_command(Path("resources"), "liveportrait", "person",
            "cosyvoice", "http://127.0.0.1:9881", 8014, "", "",
            portrait=Path("portrait.png"), worker_port=9873)
        self.assertTrue(command[2].endswith("run_liveportrait.py"))
        self.assertIn("--portrait", command)
        self.assertIn("portrait.png", command)
        self.assertIn("9873", command)
        self.assertIn("cosyvoice", command)

    def test_worker_defaults_keep_resources_in_selected_local_root(self):
        from liveportrait_worker import resolve_paths
        root, portrait, config = resolve_paths(Path("resources"), None, None, None)
        self.assertTrue(root.as_posix().endswith("resources/local_models/repos/avatar_animation/FasterLivePortrait"))
        self.assertTrue(portrait.as_posix().endswith("resources/test_assets/video/portrait.png"))
        self.assertTrue(config.is_file())
        self.assertEqual(config.name, "onnx_infer_opset20.yaml")
