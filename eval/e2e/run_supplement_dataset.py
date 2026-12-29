"""Run the supplement TTS models with the paired male and female assets."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "test_assets/video/man_and_woman"
TEMP = ROOT / "local_models/tmp/tts-references"
DATASET = ROOT / "test_assets/e2e_testset/performance_testset.json"
MODELS = {
    "E2E-08": ("08", "cosyvoice", "cosyvoice"),
    "E2E-10": ("11", "cosyvoice3", "cosyvoice3"),
    "E2E-11": ("12", "cosyvoice3", "cosyvoice3-rl"),
    "E2E-13": ("14", "dots-tts", "dots-tts"),
    "E2E-14": ("15", "voxcpm", "voxcpm2"),
}


def tts_service_command(case, number, envname, voice, port):
    python = str(ROOT / f"local_models/envs/{envname}/python.exe")
    wav, txt = str(TEMP / f"{voice}.wav"), str(TEMP / f"{voice}.txt")
    if case == "E2E-08":
        # CosyVoice 2 has its own server and takes a reference at startup.
        return [python, "-B", "-u", "-m", "integrations.cosyvoice.server",
                "--mode", "zero-shot", "--prompt-wav", wav, "--prompt-text-file", txt,
                "--cache-voice", "--port", str(port)], "zero-shot"
    return [python, "-B", "-u", "-m", "integrations.tts.server", "--tts", number,
            "--reference", wav, "--transcript", txt, "--port", str(port)], MODELS[case][2]


def one_file(pattern):
    matches = sorted(ASSETS.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one {pattern} in {ASSETS}, found {len(matches)}")
    return matches[0]


def transcript(voice):
    files = list(ASSETS.glob(f"{voice.upper()}*.txt"))
    if files:
        return one_file(f"{voice.upper()}*.txt").read_text(encoding="utf-8-sig").strip()
    # The supplied reference sheet contains the verbatim texts when no TXT is present.
    sheet = (ASSETS / "两条E2E参考音频与文本.md").read_text(encoding="utf-8-sig")
    for line in sheet.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0] == voice.upper():
            return cells[4]
    raise ValueError(f"Missing transcript for {voice}")


def prepare(voice):
    TEMP.mkdir(parents=True, exist_ok=True)
    wav = one_file(f"{voice.upper()}*.wav")
    portrait = one_file("man.png" if voice == "p1" else "woman.png")
    shutil.copy2(wav, TEMP / f"{voice}.wav")
    shutil.copy2(portrait, TEMP / f"{voice}.png")
    (TEMP / f"{voice}.txt").write_text(transcript(voice), encoding="utf-8")
    avatar = f"musetalk_{voice}_photo_v1"
    folder = ROOT / "LiveTalking/data/avatars" / avatar
    if not all((folder / name).exists() for name in ("latents.pt", "coords.pkl", "full_imgs")):
        subprocess.run([
            str(ROOT / "local_models/envs/livetalking/python.exe"), "-B",
            str(ROOT / "workbench/prepare_avatar.py"), "musetalk", str(TEMP / f"{voice}.png"), avatar,
        ], cwd=ROOT / "LiveTalking", check=True)
    return avatar


def dataset_plan(selected=None, repeats=None, guided=False, step="both", rounds=0):
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    all_cases = {case["id"]: case for case in data["cases"]}
    if selected:
        available = {case["id"] for case in data["cases"]}
        unknown = set(selected) - available
        if unknown:
            raise ValueError(f"Unknown dataset cases: {', '.join(sorted(unknown))}")
        data["cases"] = [case for case in data["cases"] if case["id"] in selected]
    for case in data["cases"]:
        if repeats is not None:
            case["recommended_repeats"] = repeats
        elif rounds and case["type"] == "interrupt":
            case["recommended_repeats"] = rounds
        if guided:
            def guide(text, length):
                low, high = length.split("-")
                return f"{text} 请将回答控制在{low}至{high}字之间。"
            if case["type"] == "interrupt":
                base = all_cases.get(case.get("base_case_id"), {})
                case["trigger_text"] = guide(case["trigger_text"], base.get("expected_reply_chars", "350-500"))
                case["interrupt_text"] = guide(case["interrupt_text"], case["expected_reply_chars"])
                case["text"] = case["interrupt_text"]
            else:
                case["text"] = guide(case["text"], case["expected_reply_chars"])
    if step != "both":
        data["cases"] = [c for c in data["cases"] if (c["type"] == "interrupt") == (step == "interrupt")]
    if not data["cases"]:
        raise ValueError("No dataset cases match the requested step")
    data["summary"] = {"total_cases": len(data["cases"]), **{
        kind + "_cases": sum(c["type"] == kind for c in data["cases"])
        for kind in ("short", "long", "interrupt")}}
    return data


def select_dataset(out, selected, repeats, guided):
    if not selected and repeats is None and not guided:
        return DATASET
    data = dataset_plan(selected, repeats, guided)
    path = out / "selected_dataset.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def wait_with_progress(command, root, env):
    process = subprocess.Popen(command, cwd=ROOT, env=env)
    next_report = time.monotonic()
    try:
        while process.poll() is None:
            if time.monotonic() >= next_report:
                files = list(root.rglob("client_metrics.json"))
                if files:
                    try:
                        report = json.loads(files[0].read_text(encoding="utf-8"))
                        last = (report.get("metrics") or [{}])[-1]
                        print("PROGRESS", f"{report.get('request_count', 0)}/{report.get('total_trials', '?')}", "trials,",
                              report.get("completed_reply_count", 0), "successful,",
                              len(report.get("failures", [])), "failures,",
                              last.get("dataset_case", "-"), last.get("repeat", "-"), flush=True)
                    except (OSError, json.JSONDecodeError):
                        pass
                else:
                    print("PROGRESS starting server", flush=True)
                next_report = time.monotonic() + 30
            time.sleep(2)
    except KeyboardInterrupt:
        # The child also receives the console interrupt on Windows.
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait()
        raise
    return process.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *MODELS], default="all")
    parser.add_argument("--voice", choices=["both", "p1", "p2"], default="both")
    parser.add_argument("--mode", choices=["both", "chat", "echo"], default="both")
    parser.add_argument("--dataset-case", action="append", help="Select a dataset ID; may be repeated")
    parser.add_argument("--repeats", type=int, help="Override repeats for selected cases")
    parser.add_argument("--guided-length", action="store_true",
                        help="Add a length instruction to chat prompts; changes the original prompts")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.guided_length and args.mode == "echo":
        parser.error("--guided-length applies to chat prompts")
    cases = list(MODELS) if args.case == "all" else [args.case]
    voices = ["p1", "p2"] if args.voice == "both" else [args.voice]
    modes = ["chat", "echo"] if args.mode == "both" else [args.mode]
    for voice in voices:
        one_file(f"{voice.upper()}*.wav")
        one_file("man.png" if voice == "p1" else "woman.png")
        if not transcript(voice):
            parser.error(f"Empty transcript for {voice}")
    output_root = ROOT / "outputs/e2e/man-woman-dataset"
    if args.dry_run:
        print("Output root:", output_root, flush=True)
        for case in cases:
            for voice in voices:
                for mode in modes:
                    print(case, voice, mode)
        return 0

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1",
               HF_HUB_OFFLINE="1", CIVAL_TTS_BUSY_RETRY_S="120")
    model = ""
    if "chat" in modes:
        from dotenv import dotenv_values
        settings = dotenv_values(ROOT / "eval/.env", encoding="utf-8-sig", interpolate=False)
        for key in ("E2E_API_KEY", "E2E_BASE_URL", "E2E_MODEL"):
            env[key] = os.environ.get(key) or settings.get(key) or ""
            if not env[key]:
                parser.error(f"Set {key} in eval/.env or the environment")
        model = env["E2E_MODEL"]
    avatars = {voice: prepare(voice) for voice in voices}
    out = output_root / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    try:
        dataset = select_dataset(out, args.dataset_case, args.repeats, args.guided_length)
    except ValueError as exc:
        parser.error(str(exc))
    records = []
    for case in cases:
        number, envname, slug = MODELS[case]
        for voice in voices:
            port = 28991 + int(number)
            # Fail promptly if another test is using the service port.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
            with (out / f"{case}-{voice}-tts.log").open("wb") as log:
                service_command, health_mode = tts_service_command(case, number, envname, voice, port)
                service = subprocess.Popen(service_command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    deadline = time.monotonic() + 600
                    while time.monotonic() < deadline:
                        if service.poll() is not None:
                            raise RuntimeError(f"TTS exited {service.returncode}; see {log.name}")
                        try:
                            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                                health = json.load(response)
                                if health.get("ready") and health.get("mode") == health_mode:
                                    break
                        except OSError:
                            pass
                        time.sleep(1)
                    else:
                        raise RuntimeError(f"TTS startup timeout; see {log.name}")
                    for mode in modes:
                        command = [
                            sys.executable, "-B", str(ROOT / "eval/e2e/run_live_e2e_case.py"),
                            "--case", case, "--model", "musetalk", "--avatar", avatars[voice],
                            "--tts", slug, "--tts-server", f"http://127.0.0.1:{port}",
                            "--port", "28014", "--mode", mode, "--dataset", str(dataset),
                            "--duration", "1", "--min-requests", "1", "--reply-timeout", "300",
                            "--output-root", str(out / case / voice / mode),
                        ]
                        if mode == "chat":
                            command += ["--llm-provider", "dashscope", "--llm-model", model]
                        print("START", case, voice, mode, flush=True)
                        code = wait_with_progress(command, out / case / voice / mode, env)
                        records.append(dict(case=case, voice=voice, mode=mode, exit_code=code))
                        (out / "progress.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
                        print("DONE", case, voice, mode, code, flush=True)
                finally:
                    if service.poll() is None:
                        service.terminate()
                        try:
                            service.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            service.kill()
                            service.wait()
    print("Results:", out, flush=True)
    return int(any(r["exit_code"] for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
