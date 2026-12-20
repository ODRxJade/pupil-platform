"""Command line: ``pupil-platform <command>`` (or ``python -m pupil_platform.cli``).

    validate <session>          check a session's input files
    run <session> [options]     analyse one session (or --all)
    demo                        create a SYNTHETIC demo session to try things out
    list                        list analysed sessions
    reindex                     rebuild the session registry from the output folders
    dashboard                   start the web dashboard
    viewer                      synced video + traces viewer only (port 8502)
    build-viewer [session]      add the viewer to sessions analysed before it existed
    get-model [--list]          download the Schroeder Lab DeepLabCut model into data/models

<session> is a folder name inside the inbox (data/inbox) or a path.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("PUPIL_DATA", Path.cwd() / "data")).resolve()


def paths() -> dict[str, Path]:
    root = data_root()
    p = dict(root=root, inbox=root / "inbox", outputs=root / "outputs", models=root / "models",
             db=root / "platform.db")
    for k in ("inbox", "outputs", "models"):
        p[k].mkdir(parents=True, exist_ok=True)
    return p


def resolve_session(name: str) -> Path:
    p = Path(name)
    if p.is_dir():
        return p.resolve()
    q = paths()["inbox"] / name
    if q.is_dir():
        return q
    raise SystemExit(f"Session not found: {name} (looked for a folder and for {q})")


def default_model_dir() -> Path | None:
    env = os.environ.get("PUPIL_MODEL")
    if env:
        return Path(env)
    models = paths()["models"]
    found = sorted({p.parent.parent if p.parent.name == "test" else p.parent for p in models.rglob("pose_cfg.yaml")})
    return found[0] if found else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pupil-platform", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("session")
    r = sub.add_parser("run")
    r.add_argument("session", nargs="?")
    r.add_argument("--all", action="store_true", help="every session in the inbox")
    r.add_argument("--eye", choices=["left", "right"], action="append", help="only this eye (repeatable)")
    r.add_argument("--device", choices=["auto", "gpu", "cpu"])
    r.add_argument("--model", help="DeepLabCut model folder (default: the one in data/models)")
    r.add_argument("--settings", help="JSON string or file with setting overrides")
    dm = sub.add_parser("demo", help="create a SYNTHETIC demo session in the inbox")
    dm.add_argument("--name", default="DEMO_synthetic")
    sub.add_parser("list")
    sub.add_parser("reindex")
    d = sub.add_parser("dashboard")
    d.add_argument("--port", default="8501")
    vw = sub.add_parser("viewer", help="serve the synced video viewer on its own (the dashboard starts it too)")
    vw.add_argument("--port", type=int, default=None)
    bv = sub.add_parser("build-viewer", help="(re)write viewer data and the video preview for analysed sessions")
    bv.add_argument("session", nargs="?", help="session name (default: all analysed sessions)")
    gm = sub.add_parser("get-model", help="download the Schroeder Lab DeepLabCut model (CC BY 4.0)")
    gm.add_argument("--list", action="store_true", help="only list the files, download nothing")
    a = ap.parse_args(argv)
    P = paths()

    if a.cmd == "validate":
        from .session import load_session, validate_session
        rep = validate_session(load_session(resolve_session(a.session)))
        print(json.dumps(rep, indent=1, default=str))
        return 0 if rep["ok"] else 1

    if a.cmd == "run":
        from .pipeline import run_session
        overrides = {}
        if a.settings:
            overrides = json.loads(Path(a.settings).read_text() if Path(a.settings).exists() else a.settings)
        if a.device:
            overrides["device"] = a.device
        model = Path(a.model) if a.model else default_model_dir()
        targets = [p for p in sorted(P["inbox"].iterdir()) if p.is_dir()] if a.all else [resolve_session(a.session)]
        rc = 0
        for t in targets:
            print(f"== {t.name}", flush=True)
            try:
                out = run_session(t, P["outputs"], model, overrides, eyes=a.eye, registry=P["db"])
                print(f"   results: {out}")
            except Exception as e:  # noqa: BLE001
                print(f"   FAILED: {e}", file=sys.stderr)
                rc = 1
        return rc

    if a.cmd == "demo":
        from .synthetic import make_demo_session
        f = make_demo_session(P["inbox"] / a.name)
        print(f"SYNTHETIC demo session written to {f}. Run it with: pupil-platform run {a.name}")
        return 0

    if a.cmd == "list":
        from .store import list_sessions
        print(list_sessions(P["db"]).to_string(index=False))
        return 0

    if a.cmd == "reindex":
        from .store import reindex
        print(f"indexed {reindex(P['db'], P['outputs'])} sessions")
        return 0

    if a.cmd == "viewer":
        from .viewer_server import serve, viewer_port
        port = a.port or viewer_port()
        print(f"Viewer on http://localhost:{port}/  (outputs: {P['outputs']})")
        serve(P["outputs"], port)
        return 0

    if a.cmd == "build-viewer":
        from .viewer_tools import rebuild
        for line in rebuild(P["inbox"], P["outputs"], a.session):
            print(line)
        return 0

    if a.cmd == "get-model":
        from .get_model import get_model
        get_model(P["models"], a.list)
        return 0

    if a.cmd == "dashboard":
        app = Path(__file__).resolve().parent / "dashboard.py"
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", a.port,
                                "--server.address", "0.0.0.0", "--server.maxUploadSize", "4096",
                                "--browser.gatherUsageStats", "false"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
