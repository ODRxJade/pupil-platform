"""Chunking / resume / merge around the backbone's pd_pose_job, with TensorFlow mocked out."""
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pupil_platform import inference
from pupil_platform.backbone import pd_pose_job
from pupil_platform.video import VideoInfo


def _model(tmp_path):
    m = tmp_path / "model"
    (m / "test").mkdir(parents=True)
    (m / "train").mkdir()
    (m / "test" / "pose_cfg.yaml").write_text("all_joints_names: [a]\n")
    for it in (1000, 440000):
        (m / "train" / f"snapshot-{it}.index").write_text("")
    return m


def test_find_model_picks_latest_snapshot(tmp_path):
    cfg, snap = inference.find_model(_model(tmp_path))
    assert cfg.name == "pose_cfg.yaml" and snap.name == "snapshot-440000"


def test_chunks_resume_and_merge(tmp_path, monkeypatch):
    calls = []

    def fake_chunk(a):
        calls.append((a.start, a.frames, a.crop))
        f = np.arange(a.start, a.start + a.frames)
        pd.DataFrame({"frame": f, "a_x": f * 1.0, "a_y": f * 2.0, "a_likelihood": 1.0}).to_csv(a.out, index=False)

    monkeypatch.setattr(pd_pose_job, "chunk", fake_chunk)
    monkeypatch.setattr(inference, "_tensorflow", lambda d: (types.SimpleNamespace(__version__="fake"), "cpu"))
    monkeypatch.setattr(inference, "CHUNK", 40)
    info = VideoInfo(path="v.mj2", width=64, height=48, container_fps=40.0, frame_count=100, codec="jpeg2000",
                     frame_count_method="header")
    out = tmp_path / "eye" / "landmarks.csv"
    out.parent.mkdir()
    # first chunk already done from an earlier, interrupted run
    (out.parent / "dlc_chunks").mkdir()
    fake_chunk(types.SimpleNamespace(start=0, frames=40, crop="none",
                                     out=str(out.parent / "dlc_chunks" / "chunk_0000000.csv")))
    calls.clear()
    res = inference.run_inference("v.mj2", _model(tmp_path), out, info=info, crop=(1, 2, 30, 20))
    assert calls == [(40, 40, "1,2,30,20"), (80, 20, "1,2,30,20")]
    df = pd.read_csv(out)
    assert len(df) == 100 and df.frame.tolist() == list(range(100))
    assert res["frames"] == 100 and res["device"] == "cpu"
