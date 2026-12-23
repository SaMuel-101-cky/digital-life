"""Excel E2E-01..21 repeatable local experiments."""
import argparse
import csv
from statistics import mean
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
E2E_CASES = tuple(f"E2E-{i:02d}" for i in range(1, 22))
VIDEO_SUPPLEMENT_CASES = ("E2E-19", "E2E-20", "E2E-21")


def workbook_tts(path):
    """Read the saved shortlist dropdown without Excel or openpyxl."""
    from zipfile import ZipFile
    from xml.etree import ElementTree as ET
    from posixpath import normpath
    with ZipFile(path) as z:
        book = ET.fromstring(z.read("xl/workbook.xml"))
        sheet = book.find(".//{*}sheet[@name='5_选型汇报']")
        if sheet is None:
            raise ValueError("Missing selection sheet")
        rid = next(v for k,v in sheet.attrib.items() if k.endswith("}id"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(x.get("Target") for x in rels if x.get("Id") == rid)
        root = ET.fromstring(z.read(normpath("xl/"+target) if not target.startswith("/") else target[1:]))
        cell = root.find(".//{*}c[@r='B4']")
        if cell is None:
            return ""
        value = cell.findtext("{*}v", "")
        if cell.get("t") == "s":
            value = "".join(list(ET.fromstring(z.read("xl/sharedStrings.xml")))[int(value)].itertext())
        elif cell.get("t") == "inlineStr":
            value = "".join(cell.itertext())
        return {"E2E-03":"cosyvoice","E2E-04":"gpt-sovits","E2E-07":"openvoice"}.get(value.strip(),"")


def plan(case, config, mode, step, rounds):
    c = {**config["common"], **config[case]}
    c["stage"] = ("baseline" if case in ("E2E-01","E2E-02") else
                  "video" if case in ("E2E-05","E2E-06") else
                  "video_supplement" if case in VIDEO_SUPPLEMENT_CASES else
                  "tts_supplement" if case in E2E_CASES[7:] else "voice")
    if c["stage"] == "video":
        selected = config.get("selected_tts")
        source = {"cosyvoice":"E2E-03","gpt-sovits":"E2E-04","openvoice":"E2E-07"}.get(selected)
        if not source:
            raise ValueError("Set selected_tts in e2e_cases.json: cosyvoice / gpt-sovits / openvoice")
        baseline = {**config["common"], **config[source]}
        if baseline["tts"] != selected:
            raise ValueError("selected_tts does not match " + source)
        c["baseline"] = source
        for k in ("tts","tts_server","ref_file","ref_text_file"):
            c.pop(k,None)
            if k in baseline:
                c[k] = baseline[k]
    if c.get("emotion_device","cpu") != "cpu":
        raise ValueError("This experiment uses CPU emotion2vec")
    if mode == "echo":
        c["emotion"] = "off"
    if c["emotion"] not in ("off", "emotion2vec"):
        raise ValueError("Unsupported emotion backend")
    jobs = []
    if step != "interrupt":
        jobs.append(("long", c["long_seconds"], c["min_requests"]))
    if step != "long":
        count = rounds or c["rounds"]
        if not 1 <= count <= 100:
            raise ValueError("Invalid round count")
        jobs.extend((f"interrupt-{i:02}", c["interrupt_seconds"], 2) for i in range(1,count+1))
    return c, jobs


def report_row(job, record):
    metrics = record.get("client_metrics", {})
    requests = [r for r in metrics.get("metrics", []) if not r.get("interruption_recovery")]
    recovery = next(iter(metrics.get("interruptions", [])), {})
    peak = record.get("gpu_sampling", {}).get("gpu_total_dedicated_peak_mib")
    row = dict(job=job, status=record.get("status","no_record"), requests=metrics.get("request_count"),
               completed_reply_count=metrics.get("completed_reply_count"),
               fps=metrics.get("session_received_video_fps"), peak_gib=peak/1024 if peak is not None else None,
               recovery_audio_s=recovery.get("interrupt_to_first_audio_s"),
               recovery_video_s=recovery.get("interrupt_to_first_video_frame_s"),
               failures="|".join(f["event"] for f in metrics.get("failures",[])))
    for key in ("emotion_s","llm_first_text_s","tts_first_server_audio_s","video_after_audio_s",
                "server_video_s","client_first_non_silent_audio_s","client_first_reply_video_frame_s"):
        values = [r.get(key) for r in requests]
        row[key] = round(mean(values),6) if values and None not in values else None
    # Compute max per request before averaging; missing media never counts as zero.
    pairs = [(r.get("client_first_non_silent_audio_s"),r.get("client_first_reply_video_frame_s")) for r in requests]
    row["client_av_ready_s"] = (round(mean(max(pair) for pair in pairs),6)
                                 if pairs and all(None not in pair for pair in pairs) else None)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, choices=E2E_CASES)
    p.add_argument("--mode", choices=["chat","echo"], default="chat")
    p.add_argument("--step", choices=["long","interrupt","both"], default="both")
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--config", type=Path, default=HERE/"e2e_cases.json")
    p.add_argument("--selected-tts", choices=("cosyvoice", "gpt-sovits", "openvoice"),
                   help="Override the selected voice baseline for E2E-05 or E2E-06")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    try:
        config = json.loads(a.config.read_text(encoding="utf-8-sig"))
        if a.selected_tts:
            if a.case not in ("E2E-05", "E2E-06"):
                p.error("--selected-tts is for E2E-05 or E2E-06")
            config["selected_tts"] = a.selected_tts
        if a.case in ("E2E-05","E2E-06") and not config.get("selected_tts"):
            config["selected_tts"] = workbook_tts(ROOT/"experiments_results/experiments_results.xlsx")
            if not config["selected_tts"]:
                p.error("Select E2E-03 / E2E-04 / E2E-07 in Excel B4 (sheet 5) and save first")
        c, jobs = plan(a.case, config, a.mode, a.step, a.rounds)
    except ValueError as exc:
        p.error(str(exc))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CIVAL_INTERRUPT_TEXT=c["interrupt_text"])
    args = [sys.executable, "-B", str(HERE/"run_live_e2e_case.py"), "--case", a.case, "--mode", a.mode]
    for key in ("model","avatar","tts","tts_server","port","gpu_index","batch_size","worker_port"):
        if key in c and c[key] != "":
            args += ["--"+key.replace("_","-"), str(c[key])]
    for key in ("launcher","portrait","ref_file","ref_text_file","prompt_file"):
        if c.get(key):
            f = (ROOT/c[key]).resolve()
            if not f.is_file():
                p.error(f"Missing {key}: {f}")
            args += ["--"+key.replace("_","-"),str(f)]
    if a.mode == "chat":
        from dotenv import dotenv_values
        env_file = HERE / ".env"
        if not env_file.is_file():
            env_file = HERE.parent / ".env"
        settings = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
        url, model, key = [os.getenv(k) or settings.get(k) or "" for k in ("E2E_BASE_URL","E2E_MODEL","E2E_API_KEY")]
        u = urlsplit(url)
        if not u.hostname or u.username or u.password or u.query or u.fragment or (u.scheme != "https" and not (u.scheme == "http" and u.hostname in ("localhost","127.0.0.1"))):
            p.error("Check E2E_BASE_URL in the E2E .env")
        if not model or (not key.strip() and not a.dry_run):
            p.error("Set E2E_API_KEY and E2E_MODEL in the E2E .env")
        args += ["--llm-provider","dashscope","--llm-model",model]
        env.update(E2E_API_KEY=key, E2E_BASE_URL=url)
        c["llm_model"], c["llm_host"] = model, u.hostname
    if c["emotion"] == "emotion2vec":
        files = [ROOT/"local_models/envs/emotion/python.exe", HERE/"emotion_worker.py",ROOT/c["emotion_model"],ROOT/c["emotion_audio"]]
        for f in files:
            if not f.exists():
                p.error(f"Missing emotion dependency: {f}")
        env["CIVAL_EMOTION_COMMAND"] = json.dumps(list(map(str,files)))
    else:
        env.pop("CIVAL_EMOTION_COMMAND", None)
    base = ROOT/"local_models/results/e2e"/a.case/(a.mode+"-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    print(base, flush=True)
    summary = {"case":a.case,"mode":a.mode,"settings":c,"jobs":[]}
    rows = []
    for job, seconds, minimum in jobs:
        folder = base/job
        cmd = args + ["--duration",str(seconds),"--min-requests",str(minimum),"--output-root",str(folder)]
        if job == "long":
            cmd.append("--skip-interruption")
        if a.dry_run:
            cmd.append("--dry-run")
        print(job, seconds, "seconds", c["emotion"], flush=True)
        result = subprocess.run(cmd, cwd=ROOT, env=env)
        paths = list(folder.glob("*/run.json"))
        record = json.loads(paths[0].read_text(encoding="utf8")) if paths else {}
        metrics = record.get("client_metrics",{})
        summary["jobs"].append(dict(job=job, exit_code=result.returncode, status=record.get("status","no_record"),
            path=str(paths[0].parent) if paths else None, requests=metrics.get("request_count"),
            completed_reply_count=metrics.get("completed_reply_count"),
            fps=metrics.get("session_received_video_fps"), failures=metrics.get("failures"), interruptions=metrics.get("interruptions")))
        if not a.dry_run:
            base.mkdir(parents=True,exist_ok=True)
            rows.append(dict(case=a.case,stage=c["stage"],model=c["model"],tts=c["tts"],
                             mode=a.mode,**report_row(job,record)))
            trials = [r for r in rows if r["job"].startswith("interrupt-")]
            ok = [r for r in trials if r["status"]=="completed" and r["recovery_audio_s"] is not None
                  and r["recovery_video_s"] is not None]
            summary["recovery"] = dict(completed=len(ok), attempted=len(trials),
                mean_audio_s=round(mean(r["recovery_audio_s"] for r in ok),6) if ok else None)
            long = next((r for r in rows if r["job"]=="long" and r["status"]=="completed"),{})
            summary["excel"] = dict(J=long.get("fps"),K=long.get("llm_first_text_s"),
                L=long.get("tts_first_server_audio_s"),M=long.get("video_after_audio_s"),
                N=long.get("client_av_ready_s"),O=summary["recovery"]["mean_audio_s"],P=long.get("peak_gib"))
            with (base/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (base/"suite.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
        if result.returncode and not paths:
            break
    return int(any(j["exit_code"] for j in summary["jobs"]))


if __name__ == "__main__":
    sys.exit(main())
