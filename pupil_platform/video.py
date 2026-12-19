"""Video probing and frame reading through ffmpeg.

ffmpeg is used (not OpenCV) because the lab's eye videos are Motion
JPEG 2000 (``.mj2``), which OpenCV builds usually cannot decode. Every mj2
frame is an independent image, so seeking with ``-ss`` is frame-exact.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np

VIDEO_SUFFIXES = (".mj2", ".avi", ".mp4", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv")


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    container_fps: float
    frame_count: int
    codec: str
    frame_count_method: str


def _ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe not found. Install ffmpeg (it is included in the Docker image).")
    return exe


def probe(path: str | Path, count_frames: bool = True) -> VideoInfo:
    path = Path(path)
    cmd = [_ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,codec_name", "-of", "json", str(path)]
    st = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)["streams"][0]
    rate = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1"
    try:
        fps = float(Fraction(rate)) if rate != "0/0" else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0
    n = st.get("nb_frames")
    method = "header"
    if (not n or n == "N/A") and count_frames:
        cmd = [_ffprobe(), "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
               "stream=nb_read_packets", "-of", "csv=p=0", str(path)]
        n = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().split(",")[0]
        method = "packet count"
    return VideoInfo(path=str(path), width=int(st["width"]), height=int(st["height"]), container_fps=fps,
                     frame_count=int(n) if n and n != "N/A" else -1, codec=st.get("codec_name", "?"),
                     frame_count_method=method)


def read_frames(path: str | Path, start: int, count: int, info: VideoInfo,
                crop: tuple[int, int, int, int] | None = None) -> Iterator[np.ndarray]:
    """Yield greyscale uint8 frames (H, W) for frames [start, start+count)."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found")
    w, h = info.width, info.height
    vf = []
    if crop:
        cx, cy, cw, ch = crop
        vf = ["-vf", f"crop={cw}:{ch}:{cx}:{cy}"]
        w, h = cw, ch
    fps = info.container_fps or 1.0
    cmd = [exe, "-v", "error", "-nostdin"]
    if start > 0:
        cmd += ["-ss", f"{start / fps:.6f}"]
    cmd += ["-i", str(path), *vf, "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=w * h * 8)
    size = w * h
    try:
        for _ in range(count):
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def grab_frame(path: str | Path, index: int, info: VideoInfo | None = None) -> np.ndarray | None:
    info = info or probe(path, count_frames=False)
    for f in read_frames(path, index, 1, info):
        return f
    return None
