"""Record machine identity, inputs, GPU samples and timer evidence."""
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
from threading import Event, Thread
import time


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def file_record(path):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def revision(directory):
    if not shutil.which("git"):
        return None
    args = ["git", "-C", str(directory)]
    head = subprocess.run([*args, "rev-parse", "HEAD"], capture_output=True)
    if head.returncode:
        return None
    changes = subprocess.run([*args, "diff", "HEAD", "--binary"], capture_output=True, check=True)
    return {"head": head.stdout.decode().strip(), "tracked_diff_sha256": hashlib.sha256(changes.stdout).hexdigest()}


def gpu_query(index, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=" + fields,
         "--format=csv,noheader,nounits"], text=True, timeout=8
    ).strip()


def gpu_identity(index):
    name, uuid, driver, total = (part.strip() for part in gpu_query(index, "name,uuid,driver_version,memory.total").split(","))
    return {"index": index, "name": name, "uuid": uuid, "driver": driver, "total_mib": int(total)}


@contextmanager
def gpu_samples(path, index):
    """Sample the whole card, including background processes."""
    result = {}
    if index is None:
        yield result
        return
    stop = Event()
    samples = []
    errors = []
    start = time.perf_counter()
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s", "gpu_memory_used_mib", "gpu_util_pct"])

        def sample():
            elapsed = time.perf_counter() - start
            used, util = (int(part.strip()) for part in gpu_query(index, "memory.used,utilization.gpu").split(","))
            samples.append((used, util))
            writer.writerow([round(elapsed, 6), used, util])
            stream.flush()

        def poll():
            while not stop.wait(0.25):
                try:
                    sample()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    errors.append(str(error))
                    return

        sample()
        monitor = Thread(target=poll)
        monitor.start()
        try:
            yield result
        finally:
            stop.set()
            monitor.join()
            result.update(samples=len(samples), baseline_mib=samples[0][0],
                          peak_mib=max(row[0] for row in samples),
                          util_mean_pct=mean(row[1] for row in samples), sampling_error=errors[0] if errors else None)


def stage_metrics(path):
    """Aggregate paired CIVAL phases. Missing markers remain absent."""
    active = {}
    durations = {}
    counts = {}
    frames = 0
    unpaired = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        marker = line.partition("[CIVAL_METRIC] ")[2].split()
        if not marker or marker[0] not in ("load_start", "load_end", "generate_start", "generate_end"):
            continue
        phase, edge = marker[0].split("_")
        try:
            timestamp = float(marker[1])
            count = int(marker[2]) if marker[0] == "generate_end" else 0
            if not math.isfinite(timestamp) or (marker[0] == "generate_end" and count <= 0):
                raise ValueError
        except (IndexError, ValueError):
            unpaired += 1
            active.pop(phase, None)
            continue
        if edge == "start":
            unpaired += int(phase in active)
            active[phase] = timestamp
        elif phase in active:
            elapsed = timestamp - active.pop(phase)
            if elapsed > 0:
                durations[phase] = durations.get(phase, 0) + elapsed
                counts[phase] = counts.get(phase, 0) + 1
                if phase == "generate":
                    frames += count
            else:
                unpaired += 1
        else:
            unpaired += 1
    result = {phase + "_s": value for phase, value in durations.items()}
    result.update({phase + "_windows": count for phase, count in counts.items()})
    if unpaired or active:
        result["unpaired_markers"] = unpaired + len(active)
    if frames:
        result.update(generated_frames=frames, generate_fps=frames / durations["generate"])
    result["timing_status"] = ("complete" if frames and "load_s" in result
                               and not result.get("unpaired_markers") else "incomplete")
    return result
