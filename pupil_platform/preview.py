"""Browser-playable preview of an eye/face video.

Lab videos are Motion JPEG 2000 (``.mj2``), which no browser can play and OpenCV
(used by Facemap) often cannot read. Intake therefore writes one H.264 MP4 per
eye that keeps every frame in order and at the container rate. Frame ``i`` of the
preview is frame ``i`` of the original, so the viewer and Facemap can use the
same frame index as the landmarks and the ``eyeTimes`` clock.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .video import VideoInfo, probe


def preview_path(out_eye_dir: Path) -> Path:
    return Path(out_eye_dir) / "preview.mp4"


def make_preview(video: str | Path, out: str | Path, info: VideoInfo | None = None, max_width: int = 960,
                 crf: int = 26, gop: int = 15, overwrite: bool = False) -> Path:
    """Write an H.264 MP4 with exactly one output frame per input frame.

    ``gop`` (keyframe interval) is short so that seeking in the browser is fast.
    Frames are scaled down to ``max_width`` if wider (the viewer scales the
    landmark coordinates by the same factor). Returns the path to the MP4.
    """
    out = Path(out)
    if out.exists() and not overwrite and out.stat().st_size > 0:
        return out
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found (it is included in the Docker image)")
    info = info or probe(video)
    fps = info.container_fps or 30.0
    # yuv420p needs even dimensions; keep the aspect ratio.
    scale = "scale='min(iw,{w})':-2:flags=area".format(w=int(max_width))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    # "-r" before "-i" re-stamps every input frame at the container rate, and passthrough
    # stops ffmpeg from dropping or duplicating frames: output frame i == input frame i.
    cmd = [exe, "-v", "error", "-nostdin", "-y", "-r", f"{fps:.6f}", "-i", str(video), "-an",
           "-vf", f"{scale},format=yuv420p", "-fps_mode", "passthrough",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-g", str(gop),
           "-movflags", "+faststart", str(tmp)]
    subprocess.run(cmd, check=True, capture_output=True)
    tmp.replace(out)
    return out
