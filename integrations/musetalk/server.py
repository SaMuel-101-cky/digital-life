"""Local persistent MuseTalk service for LivePortrait mouth fusion."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--port", type=int, default=9873)
    parser.add_argument("--box", nargs=4, type=int, required=True)
    parser.add_argument("--mouth", nargs=4, type=int, required=True)
    parser.add_argument("--feather", type=float, default=0.2)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    if not 0 < args.feather <= 1 or min(args.mouth[2:]) <= 0 or args.batch < 1:
        parser.error("Invalid fusion settings")
    repo = args.repo.resolve()
    sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(repo)]
    os.chdir(repo)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from integrations.musetalk.fusion import MouthFusion

    fusion = MouthFusion(args.box, args.mouth, args.feather, args.ffmpeg, args.batch)
    lock = Lock()
    settings = {"box": args.box, "mouth": args.mouth, "feather": args.feather, "batch": args.batch}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            payload = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.reply(200, {"ready": True, "busy": lock.locked(), "model": "musetalk_fusion",
                             "settings": settings})

        def do_POST(self):
            if self.path != "/render":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 8192:
                    raise ValueError("Invalid request length")
                request = json.loads(self.rfile.read(size))
                video, audio, output = (Path(request[k]).resolve() for k in ("video", "audio", "output"))
                if (not video.is_file() or not audio.is_file() or video.parent != audio.parent
                        or output.parent != audio.parent or output.name != "fused.mp4"):
                    raise ValueError("Inputs and fused.mp4 must share a working directory")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            if not lock.acquire(blocking=False):
                self.reply(409, {"error": "Fusion worker busy"})
                return
            try:
                start = perf_counter()
                fusion.render(video, audio, output)
                self.reply(200, {"seconds": perf_counter() - start})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.reply(500, {"error": str(exc)})
            finally:
                lock.release()

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"MuseTalk fusion ready on {args.port}: {settings}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
