"""Video container probing.

`probe_video` tries ffprobe first: it reads the container's own index without decoding a
frame, so it works for every format ffmpeg knows, including the JPEG2000 .mj2 files that
OpenCV cannot open (Claudius 2026-10-19). OpenCV is the fallback when ffprobe is missing.

The numbers are the *container's*: `container_fps` is how the file is indexed (40 for the
Claudius .mj2) and is NOT the camera rate, which comes from the camera timestamps
(eyeTimes, 30.03 Hz there). The analysis compares frame_count with len(eyeTimes).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class VideoInfo:
    frame_count: int
    container_fps: float
    width: int
    height: int
    codec: str
    source: str = ""  # which tool produced the numbers


class FfprobeVideoProbe:
    def __init__(self, path: str | Path, ffprobe: str = "ffprobe", runner=subprocess.run):
        self.path, self.ffprobe, self.runner = Path(path), ffprobe, runner

    def _run(self, *args: str) -> str:
        r = self.runner([self.ffprobe, "-v", "error", "-select_streams", "v:0", *args, str(self.path)], capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"ffprobe failed on {self.path.name}: {r.stderr.strip()[:300]}")
        return r.stdout

    def probe(self) -> VideoInfo:
        info = json.loads(self._run("-show_entries", "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames", "-of", "json"))
        streams = info.get("streams") or []
        if not streams:
            raise RuntimeError(f"{self.path.name} has no video stream")
        s = streams[0]
        rate = s.get("avg_frame_rate") if s.get("avg_frame_rate") not in (None, "0/0") else s.get("r_frame_rate", "0/1")
        fps = float(Fraction(rate)) if rate and rate != "0/0" else 0.0
        n = s.get("nb_frames")
        if not (n and str(n).isdigit()):
            # Container without a frame count in its header: count packets (reads the index, no decoding).
            n = self._run("-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0").strip().split(",")[0]
        return VideoInfo(frame_count=int(n), container_fps=fps, width=int(s["width"]), height=int(s["height"]), codec=s.get("codec_name", ""), source="ffprobe")


class OpenCvVideoProbe:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def probe(self) -> VideoInfo:
        try:
            import cv2
        except ImportError as e:  # pragma: no cover - environment specific
            raise RuntimeError("opencv-python-headless is required to read video files (pip install '.[video]').") from e
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {self.path}")
        try:
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            return VideoInfo(
                frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                container_fps=float(cap.get(cv2.CAP_PROP_FPS)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                codec=fourcc.to_bytes(4, "little").decode("ascii", "replace").strip("\x00"),
                source="opencv",
            )
        finally:
            cap.release()


def probe_video(path: str | Path, ffprobe: str = "ffprobe") -> VideoInfo:
    """ffprobe when available, else OpenCV. Raises RuntimeError naming both failures."""

    errors = []
    if shutil.which(ffprobe):
        try:
            return FfprobeVideoProbe(path, ffprobe).probe()
        except Exception as e:  # fall through to OpenCV
            errors.append(f"ffprobe: {e}")
    else:
        errors.append("ffprobe: not installed")
    try:
        return OpenCvVideoProbe(path).probe()
    except Exception as e:
        errors.append(f"opencv: {e}")
    raise RuntimeError("; ".join(errors))


class StaticVideoProbe:
    """For synthetic sessions and tests: returns the values it was given."""

    def __init__(self, info: VideoInfo):
        self.info = info

    def probe(self) -> VideoInfo:
        return self.info
