"""Add request-scoped LLM and TTS timing to the verified LiveTalking source."""

import argparse
import ast
import re
import shutil
import tempfile
from pathlib import Path


HELPER = '''import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path


def record_stage(event, started, observed, metadata):
    run_dir = os.environ.get("CIVAL_E2E_RUN_DIR")
    run_id = os.environ.get("CIVAL_E2E_REQUEST_ID")
    if not run_dir or not run_id:
        return
    request_id = (metadata or {}).get("request_id") or run_id
    item = {
        "request_id": request_id,
        "case_id": os.environ.get("CIVAL_E2E_CASE"),
        "event": event,
        "elapsed_ms": round((observed - started) * 1000, 3),
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with (Path(run_dir) / "service_events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(item) + "\\n")
    except OSError:
        logging.getLogger(__name__).exception("Failed to save E2E timing event")
'''


def insert_before(source, anchor, lines):
    pattern = re.compile(r"^([ \t]*)" + anchor, re.MULTILINE)
    matches = list(pattern.finditer(source))
    if len(matches) != 1:
        raise ValueError(f"Expected one source anchor, found {len(matches)}: {anchor}")
    match = matches[0]
    indent = match.group(1)
    prefix = "".join(indent + line + "\n" for line in lines)
    return source[:match.start()] + prefix + source[match.start():]


def patch_llm(source):
    if 'record_stage("llm_first_text"' in source:
        return source
    source = insert_before(source, r"completion\s*=\s*client\.chat\.completions\.create\(",
                           ["from cival_e2e_events import record_stage",
                            "_cival_llm_started = time.perf_counter()",
                            "_cival_text_seen = False"])
    return insert_before(source, r"if msg is None\s*:",
                         ["if msg and msg.strip() and not _cival_text_seen:",
                          '    record_stage("llm_first_text", _cival_llm_started, time.perf_counter(), datainfo)',
                          "    _cival_text_seen = True"])


def patch_tts(source):
    if 'record_stage("tts_first_pcm"' in source:
        return source
    return insert_before(source, r"frame\s*=\s*np\.frombuffer\(",
                         ["if first:",
                          "    from cival_e2e_events import record_stage",
                          '    record_stage("tts_first_pcm", started, perf_counter(), metadata)'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    llm = repo / "llm.py"
    tts = repo / "tts" / "cosyvoice.py"
    helper = repo / "cival_e2e_events.py"
    if helper.exists() and helper.read_text(encoding="utf-8") != HELPER:
        raise ValueError(f"Refusing to overwrite an existing helper: {helper}")

    originals = {path: path.read_text(encoding="utf-8-sig") for path in (llm, tts)}
    replacements = {llm: patch_llm(originals[llm]), tts: patch_tts(originals[tts])}
    for path, source in {helper: HELPER, **replacements}.items():
        ast.parse(source, filename=str(path))

    changed = {path: source for path, source in replacements.items() if source != originals[path]}
    if not helper.exists():
        changed[helper] = HELPER
    if not changed:
        print("E2E timing already installed.")
        return

    with tempfile.TemporaryDirectory(prefix="cival-e2e-stage-") as staging:
        staged = {}
        for path, source in changed.items():
            target = Path(staging) / path.name
            target.write_text(source, encoding="utf-8")
            staged[path] = target
        backup = Path(tempfile.mkdtemp(prefix="cival-e2e-timing-backup-"))
        applied = []
        try:
            for path, target in staged.items():
                if path.exists():
                    shutil.copy2(path, backup / path.name)
                applied.append(path)
                shutil.copyfile(target, path)
        except OSError:
            for path in reversed(applied):
                original = backup / path.name
                if original.exists():
                    shutil.copyfile(original, path)
                elif path.exists():
                    path.unlink()
            raise
    print(f"E2E service timing installed. Original files: {backup}")


if __name__ == "__main__":
    main()
