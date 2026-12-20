"""Video preview, viewer data, viewer server and the Facemap stage."""

import json
import shutil
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml

from pupil_platform.face import FaceSettings, facemap_available
from pupil_platform.pipeline import run_session
from pupil_platform.synthetic import make_demo_session, write_demo_video
from pupil_platform.video import probe

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _session_with_video(tmp_path: Path, face: dict | None = None) -> Path:
    import pandas as pd
    f = make_demo_session(tmp_path / "inbox" / "S", n_trials=3)
    cfg = yaml.safe_load((f / "session.yaml").read_text())
    lm = pd.read_csv(f / cfg["eyes"]["left"]["landmarks"])
    px = [c for c in lm.columns if "pupil" in c and c.endswith("_x")]
    py = [c.replace("_x", "_y") for c in px]
    cx, cy = lm[px].mean(1).to_numpy(), lm[py].mean(1).to_numpy()
    r = ((lm[py].max(1) - lm[py].min(1)) / 2).to_numpy()
    write_demo_video(f / "left_eye.avi", np.nan_to_num(cx, nan=300), np.nan_to_num(cy, nan=250),
                     np.nan_to_num(r, nan=10), size=(480, 400))
    cfg["eyes"]["left"]["video"] = "left_eye.avi"
    if face:
        cfg["face"] = face
    (f / "session.yaml").write_text(yaml.safe_dump(cfg))
    return f


def test_face_settings_parse():
    fs = FaceSettings.from_dict({"enabled": True, "rois": [{"name": "whisker_pad", "x": "10", "y": 2, "w": 30, "h": 40}],
                                 "unknown_key": 1})
    assert fs.enabled and fs.rois[0].name == "whisker_pad" and fs.rois[0].x == 10
    assert FaceSettings.from_dict(None).enabled is False


@needs_ffmpeg
def test_preview_keeps_every_frame(tmp_path):
    from pupil_platform.preview import make_preview
    n = 157
    v = write_demo_video(tmp_path / "v.avi", np.full(n, 100.0), np.full(n, 80.0), np.full(n, 10.0), size=(1280, 240))
    out = make_preview(v, tmp_path / "p.mp4", max_width=640)
    info = probe(out)
    assert info.frame_count == n and info.width == 640
    assert abs(info.container_fps - probe(v).container_fps) < 1e-3


@needs_ffmpeg
def test_viewer_data_and_server(tmp_path):
    f = _session_with_video(tmp_path)
    out = run_session(f, tmp_path / "outputs")
    meta = json.loads((out / "left" / "viewer" / "meta.json").read_text())
    data = np.fromfile(out / "left" / "viewer" / "data.bin", "<f4").reshape(len(meta["columns"]), meta["frames"])
    frames = __import__("pandas").read_csv(out / "left" / "frames.csv.gz")
    assert meta["has_video"] and meta["frames"] == len(frames)
    np.testing.assert_allclose(data[meta["columns"].index("t_s")], frames.t_s.to_numpy(), rtol=1e-6)
    assert any(c.startswith("lm_") for c in meta["columns"]) and meta["trials"]
    assert probe(out / "left" / "preview.mp4").frame_count == len(frames)
    assert (out / "right" / "viewer" / "meta.json").exists()  # landmarks only: viewer without video

    from pupil_platform.viewer_server import start_background
    port = start_background(tmp_path / "outputs", 18765)
    for _ in range(50):
        try:
            sessions = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sessions", timeout=1).read())
            break
        except OSError:
            time.sleep(0.1)
    assert sessions == [{"session": "S", "eyes": ["left", "right"]}]
    req = urllib.request.Request(f"http://127.0.0.1:{port}/data/S/left/preview.mp4", headers={"Range": "bytes=0-99"})
    with urllib.request.urlopen(req, timeout=2) as r:
        assert r.status == 206 and len(r.read()) == 100  # seeking in the browser needs Range support
    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2).read().decode()
    assert "Viewer" in page


@needs_ffmpeg
@pytest.mark.skipif(not facemap_available(), reason="Facemap not installed")
def test_facemap_stage(tmp_path):
    f = _session_with_video(tmp_path, {"enabled": True, "svd_components": 3, "sbin": 4,
                                       "rois": [{"name": "eye_region", "x": 200, "y": 150, "w": 200, "h": 160}]})
    out = run_session(f, tmp_path / "outputs", eyes=["left"])
    import pandas as pd
    face = pd.read_csv(out / "left" / "face" / "face_features.csv.gz")
    frames = pd.read_csv(out / "left" / "frames.csv.gz")
    assert len(face) == len(frames)
    assert {"motion_eye_region", "motsvd_eye_region_1"} <= set(face.columns)
    assert face.motion_eye_region.iloc[1:].gt(0).mean() > 0.5  # the pupil moves inside the region
    meta = json.loads((out / "left" / "viewer" / "meta.json").read_text())
    assert "motion_eye_region" in meta["face_columns"]
    assert "face" in pd.ExcelFile(out / "left" / "S_left_pupil.xlsx").sheet_names
    assert list((out / "left" / "face").glob("*_proc.npy"))  # opens in the Facemap GUI
