import json
import subprocess
from pathlib import Path

root = Path("outputs/experiment_acceptance")
ffmpeg = Path(r"D:\HKUST\Fumage\ffmpeg-7.1-full_build\bin\ffmpeg.exe")
ffprobe = ffmpeg.with_name("ffprobe.exe")
inputs = list(root.glob("browser_fusion_reply.*"))
assert len(inputs) == 1, inputs
source = inputs[0]
data = json.loads(subprocess.check_output([str(ffprobe), "-v", "error", "-show_streams",
                                          "-show_format", "-of", "json", str(source)]))
assert {"video", "audio"} <= {track["codec_type"] for track in data["streams"]}
assert float(data["format"]["duration"]) > 2
subprocess.run([str(ffmpeg), "-v", "error", "-xerror", "-i", str(source),
                "-map", "0:v", "-map", "0:a", "-f", "null", "-"], check=True)
result = subprocess.run([str(ffmpeg), "-hide_banner", "-i", str(source), "-af",
                         "silencedetect=noise=-45dB:d=0.3", "-vn", "-f", "null", "-"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)
import re
first = re.search(r"silence_end: ([0-9.]+)", result.stderr)
assert first, "No audible reply found"
start = max(0, float(first.group(1)) - 0.5)
target = root / "browser_fusion_preview.mp4"
subprocess.run([str(ffmpeg), "-y", "-v", "error", "-ss", str(start), "-i", str(source),
                "-t", "6", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(target)], check=True)
print("Decoded browser video and audio successfully.", round(float(data["format"]["duration"]), 2), "seconds")
