"""Small web server for the synced video viewer.

Streamlit cannot stream a video with seeking (HTTP Range requests), so the viewer
page, the MP4 previews and the packed traces are served by Tornado (already
installed with Streamlit) on a second port, ``PUPIL_VIEWER_PORT`` (default 8502).
Only ``data/outputs`` and the viewer's own page are served, read-only.

    pupil-platform viewer            # standalone
    (the dashboard starts it automatically)
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path

import tornado.web

HERE = Path(__file__).parent / "viewer"


def viewer_port() -> int:
    return int(os.environ.get("PUPIL_VIEWER_PORT", "8502"))


class _Sessions(tornado.web.RequestHandler):
    def initialize(self, outputs: Path):
        self.outputs = outputs

    def get(self):
        res = []
        for d in sorted(p for p in self.outputs.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            eyes = [e for e in ("left", "right") if (d / e / "viewer" / "meta.json").exists()]
            if eyes:
                res.append(dict(session=d.name, eyes=eyes))
        self.set_header("Content-Type", "application/json")
        self.set_header("Cache-Control", "no-store")
        self.write(json.dumps(res))


class _Data(tornado.web.StaticFileHandler):
    def set_extra_headers(self, path):
        self.set_header("Cache-Control", "no-cache")


def make_app(outputs: Path) -> tornado.web.Application:
    return tornado.web.Application([
        (r"/api/sessions", _Sessions, dict(outputs=outputs)),
        (r"/data/(.*)", _Data, dict(path=str(outputs))),
        (r"/()", tornado.web.StaticFileHandler, dict(path=str(HERE), default_filename="index.html")),
        (r"/(.*)", tornado.web.StaticFileHandler, dict(path=str(HERE))),
    ])


def serve(outputs: str | Path, port: int | None = None, address: str = "0.0.0.0") -> None:
    """Blocking: run the viewer server in the current thread."""
    async def main():
        make_app(Path(outputs)).listen(port or viewer_port(), address=address)
        await asyncio.Event().wait()
    asyncio.run(main())


_started: dict[int, threading.Thread] = {}


def start_background(outputs: str | Path, port: int | None = None) -> int:
    """Start the server once per process in a daemon thread; return its port."""
    port = port or viewer_port()
    if port in _started and _started[port].is_alive():
        return port
    t = threading.Thread(target=serve, args=(outputs, port), daemon=True, name=f"pupil-viewer-{port}")
    t.start()
    _started[port] = t
    return port
