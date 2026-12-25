"""Local Windows /frames endpoint with a private, single-request WSL pipe."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def send(out, obj, payload=b""):
    out.write(json.dumps(obj).encode() + b"\n")
    out.write(payload)
    out.flush()


def receive(stream):
    line = stream.readline(8192)
    if not line.endswith(b"\n"):
        raise EOFError("WSL FlashHead pipe closed")
    return json.loads(line)


def serve_pipe(source, output, settings, render):
    send(output, settings)
    while True:
        try:
            length, stream, seq = receive(source)
        except EOFError:
            return
        if not 0 < length <= settings["slice_len"] * 1280:
            raise ValueError("Invalid request length")
        data = source.read(length)
        if len(data) != length:
            return
        try:
            rgb, w, h, n = render(data, stream, seq)
        except ValueError as exc:
            send(output, {"error": str(exc)})
            continue
        send(output, [w,h,n], rgb)


def exchange(proc, pcm, stream, seq):
    send(proc.stdin, [len(pcm), stream, seq], pcm)
    response = receive(proc.stdout)
    if isinstance(response, dict):
        raise ValueError(response["error"])
    w,h,n = response
    if (w,h) != (448,448) or not 1 <= n <= 28:
        raise ValueError("Invalid Pro frame shape")
    rgb = proc.stdout.read(w*h*n*3)
    if len(rgb) != w*h*n*3:
        raise EOFError("Incomplete WSL frames")
    return rgb,w,h,n


def main():
    from integrations.avatar.render_service import serve_renderer
    parser = argparse.ArgumentParser()
    parser.add_argument("--portrait", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    portrait = args.portrait.resolve(strict=True)
    cmd = [str(Path(os.environ["SystemRoot"])/"System32/wsl.exe"), "-d", "Ubuntu",
           "--exec", "/bin/bash", "integrations/flashhead/wsl.sh", "worker",
           "--pro-realtime", "--stdio", "--portrait", portrait.relative_to(ROOT).as_posix()]
    with subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        settings = receive(proc.stdout)
        def render_frames(pcm, stream, seq):
            return exchange(proc, pcm, stream, seq)
        def unsupported(*args):
            raise ValueError("Use /frames for realtime Pro")
        serve_renderer(args.port, "flashhead_pro", portrait, 8, unsupported,
                       renderer="pro", settings=settings, render_frames=render_frames)


if __name__ == "__main__":
    main()
