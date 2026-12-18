"""Unit tests for supplement TTS benchmarking, quality scoring, PCM server, and E2E-08..18."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from eval.e2e.e2e_suite import HERE as E2E_HERE, plan
from eval.e2e.run_live_e2e_case import resolve_tts_transport
from eval.models import audio_bench, run_avatar_suite as suite
from eval.models.tts_quality import (
    compute_cer_pct,
    cosine_similarity,
    evaluate_case_dir,
    normalize_zh_text,
)
from integrations.tts.engines import NEW_TTS_CASES, NEW_TTS_SLUGS, TTS_SPECS, get_tts_spec
from integrations.tts.server import GenericPCMEngine, create_server


class SupplementCatalogTests(unittest.TestCase):
    def test_all_nine_models_registered_across_suite_and_audio_bench(self):
        self.assertEqual(len(TTS_SPECS), 9)
        for spec in TTS_SPECS:
            self.assertIn(spec.case, audio_bench.CASES)
            self.assertIn(spec.case, audio_bench.TTS_CASES)
            self.assertIn(spec.case, suite.MODELS)
            self.assertIn(spec.case, suite.AUDIO_ENVS)
            self.assertEqual(get_tts_spec(spec.case), spec)
            self.assertEqual(get_tts_spec(spec.slug), spec)
        self.assertIn("16", audio_bench.CPU_CASES)
        self.assertIn("16", suite.CPU_CASES)

    def test_expected_trials_and_p95_excel_column(self):
        with tempfile.TemporaryDirectory() as folder:
            texts = Path(folder) / "texts.txt"
            texts.write_text("1. 你好\n2. 今天天气不错\n", encoding="utf-8")
            args = SimpleNamespace(texts=texts, tts_rounds=3, emotion_runs=10, runs=2)
            for case in NEW_TTS_CASES:
                self.assertEqual(suite.expected_trials(args, case), 6)

        self.assertAlmostEqual(audio_bench.percentile([100, 200, 300, 400, 500], 95), 480.0)
        excel = suite.excel_values({"ttfa_ms": 210.5, "ttfa_ms_p95": 350.2, "rtf": 0.42, "load_s": 5.0}, {}, "ok")
        self.assertEqual(excel["O"], 210.5)
        self.assertEqual(excel["Z"], 350.2)
        self.assertEqual(excel["P"], 0.42)


class QualityMetricTests(unittest.TestCase):
    def test_zh_normalization_and_cer(self):
        self.assertEqual(normalize_zh_text("你好，世界！123 ABC。"), "你好世界123abc")
        self.assertEqual(compute_cer_pct("今天天气真好。", "今天天气真好"), 0.0)
        self.assertAlmostEqual(compute_cer_pct("今天天气", "今天大风"), 50.0)

    def test_cosine_similarity_and_case_evaluation(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

        with tempfile.TemporaryDirectory() as folder:
            case_dir = Path(folder) / "M4090-11"
            case_dir.mkdir()
            wav1 = case_dir / "round-01-request-01.wav"
            wav2 = case_dir / "round-01-request-02.wav"
            wav1.write_bytes(b"RIFF")
            wav2.write_bytes(b"RIFF")
            (case_dir / "trials.csv").write_text(
                "round,request,text,status,artifact\n"
                "1,1,你好世界,ok,round-01-request-01.wav\n"
                "1,2,测试失败,failed,\n"
                "1,3,今天天气,ok,round-01-request-02.wav\n",
                encoding="utf-8",
            )

            class FakeEmbedder:
                def embed(self, path: Path):
                    return np.array([1.0, 0.0]) if path.name.endswith("01.wav") else np.array([0.6, 0.8])

            def fake_asr(path: Path) -> str:
                return "你好世界" if path.name.endswith("01.wav") else "今天大风"

            rows, summary = evaluate_case_dir(
                case_dir,
                reference_wav=Path("ref.wav"),
                embedder=FakeEmbedder(),
                ref_embedding=np.array([1.0, 0.0]),
                transcribe=fake_asr,
            )
            self.assertEqual(len(rows), 2)
            self.assertEqual(summary["scored_files"], 2)
            self.assertAlmostEqual(summary["W"], 25.0)
            self.assertAlmostEqual(summary["X"], 0.8)


class GenericPCMServerTests(unittest.TestCase):
    def _start_server(self, engine):
        server = create_server(engine, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{port}"

    def test_health_stream_resample_and_adapter_compatibility(self):
        # Yield 24 kHz sine/constant chunks and verify 16 kHz mono s16le output.
        def fake_synth(_text: str):
            yield 24000, np.full(2400, 0.25, dtype=np.float32)
            yield 24000, np.full(2400, 0.25, dtype=np.float32)

        engine = GenericPCMEngine("cosyvoice3", fake_synth)
        base = self._start_server(engine)

        with urlopen(base + "/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(health["ready"])
        self.assertEqual(health["sample_rate"], 16000)
        self.assertEqual(health["mode"], "cosyvoice3")

        req = Request(
            base + "/tts",
            data=urlencode({"text": "你好"}).encode("ascii"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        with urlopen(req, timeout=20) as resp:
            self.assertEqual(resp.headers["X-Audio-Format"], "s16le")
            self.assertEqual(resp.headers["X-Audio-Sample-Rate"], "16000")
            pcm = resp.read()
        samples = np.frombuffer(pcm, dtype="<i2")
        # 4800 samples @ 24 kHz == 0.2 s == 3200 samples @ 16 kHz.
        self.assertEqual(len(samples), 3200)
        self.assertFalse(engine.lock.locked())

    def test_blank_text_busy_and_error_release_lock(self):
        def failing_synth(_text: str):
            raise RuntimeError("boom")
            yield  # pragma: no cover

        engine = GenericPCMEngine("voxcpm2", failing_synth)
        base = self._start_server(engine)

        with self.assertRaises(HTTPError) as ctx:
            urlopen(Request(base + "/tts", data=b"text=   "), timeout=5)
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()

        engine.lock.acquire()
        try:
            with self.assertRaises(HTTPError) as ctx:
                urlopen(Request(base + "/tts", data=b"text=hi"), timeout=5)
            self.assertEqual(ctx.exception.code, 409)
            ctx.exception.close()
        finally:
            engine.lock.release()

        with self.assertRaises(HTTPError) as ctx:
            urlopen(Request(base + "/tts", data=b"text=hi"), timeout=5)
        self.assertEqual(ctx.exception.code, 502)
        ctx.exception.close()
        self.assertFalse(engine.lock.locked())


class E2ESupplementPlanTests(unittest.TestCase):
    def test_e2e_08_to_18_matrix_and_transport_routing(self):
        config = json.loads((E2E_HERE / "e2e_cases.json").read_text(encoding="utf-8-sig"))
        for idx in range(8, 19):
            case = f"E2E-{idx:02d}"
            c, jobs = plan(case, config, "chat", "both", 2)
            self.assertEqual(c["model"], "musetalk")
            self.assertEqual(c["avatar"], "musetalk_e2e")
            self.assertEqual(c["emotion"], "off")
            self.assertEqual(c["stage"], "tts_supplement")
            self.assertEqual(jobs, [("long", 210, 5), ("interrupt-01", 60, 2), ("interrupt-02", 60, 2)])
            transport, server = resolve_tts_transport(c["tts"], c["tts_server"])
            self.assertEqual(transport, "cosyvoice")
            self.assertTrue(server.startswith("http://127.0.0.1:"))

        for slug in NEW_TTS_SLUGS:
            transport, default_server = resolve_tts_transport(slug, "")
            self.assertEqual(transport, "cosyvoice")
            self.assertIn(str(get_tts_spec(slug).default_port), default_server)


if __name__ == "__main__":
    unittest.main()
