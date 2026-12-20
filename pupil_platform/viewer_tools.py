"""Add the viewer (preview video + packed traces) to sessions analysed before it existed."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from . import viewer_data
from .io_landmarks import read_landmarks
from .session import load_session


def rebuild(inbox: Path, outputs: Path, only: str | None = None, max_width: int = 960) -> Iterator[str]:
    from .preview import make_preview
    from .video import probe

    names = [only] if only else sorted(p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))
    for name in names:
        sess = None
        if (inbox / name).is_dir():
            try:
                sess = load_session(inbox / name)
            except Exception as e:  # noqa: BLE001
                yield f"{name}: session inputs not readable ({e}); using outputs only"
        for eye in ("left", "right"):
            out = outputs / name / eye
            if not (out / "frames.csv.gz").exists():
                continue
            ei = sess.eyes.get(eye) if sess else None
            if not (out / "landmarks.csv.gz").exists():
                src = out / "landmarks.csv" if (out / "landmarks.csv").exists() else (ei.landmarks if ei else None)
                if src and Path(src).exists():
                    read_landmarks(src).to_csv(out / "landmarks.csv.gz", index=False)
            size, scale, fps = None, 1.0, None
            if ei and ei.video and ei.video.exists():
                info = probe(ei.video)
                size, fps = (info.width, info.height), info.container_fps or None
                prev = make_preview(ei.video, out / "preview.mp4", info, max_width=max_width)
                scale = probe(prev, count_frames=False).width / float(info.width)
            viewer_data.build(out, eye, size, scale, fps)
            yield f"{name}/{eye}: viewer ready" + (" (with video)" if (out / "preview.mp4").exists() else " (no video)")
