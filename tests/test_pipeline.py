import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pupil_platform.pipeline import run_session
from pupil_platform.store import list_sessions
from pupil_platform.synthetic import make_demo_session, write_demo_video
from pupil_platform.video import probe, read_frames


def test_end_to_end_two_eyes(tmp_path):
    f = make_demo_session(tmp_path / "inbox" / "demo")
    out = run_session(f, tmp_path / "outputs", registry=tmp_path / "platform.db")
    for eye in ("left", "right"):
        d = out / eye
        assert (d / f"demo_{eye}_pupil.xlsx").exists()
        for p in ("01_overview_centre_diameter", "02_raster_diameter", "03_psth_by_stimulus",
                  "04_raster_fast_movements_blinks", "05_stats_response_by_stimulus", "qc_likelihood"):
            assert (d / "plots" / f"{p}.png").exists()
        xl = pd.ExcelFile(d / f"demo_{eye}_pupil.xlsx")
        assert {"frames", "landmarks", "trials", "stimulus_stats", "tests", "events"} <= set(xl.sheet_names)
        stats = pd.read_csv(d / "stimulus_stats.csv").set_index("stimulus_id")
        # simulated: strong > weak > none
        assert stats.loc["strong", "mean_pct_change"] > stats.loc["weak", "mean_pct_change"] > \
            stats.loc["none", "mean_pct_change"]
        assert abs(stats.loc["none", "mean_pct_change"]) < 3
    assert (out / "left_vs_right.csv").exists()
    lr = pd.read_csv(out / "left_vs_right.csv")
    assert lr.loc[lr.test.str.contains("Pearson"), "statistic"].iloc[0] > 0.9
    man = json.loads((out / "manifest.json").read_text())
    assert man["state"] == "succeeded"
    assert len(list_sessions(tmp_path / "platform.db")) == 1
    assert (out / "demo_results.zip").exists()


def test_tracking_only_session_without_stimulus(tmp_path):
    """A recording with no stimulus file (e.g. Tiberius) still gets pupil measures, plots and the workbook."""
    f = make_demo_session(tmp_path / "inbox" / "demo")
    import yaml
    cfg = yaml.safe_load((f / "session.yaml").read_text())
    for k in [k for k in cfg if k.startswith("stimulus")]:
        cfg.pop(k)
    for p in f.glob("*.mat"):
        p.unlink()
    cfg.setdefault("settings", {})["fps_fallback"] = 30
    (f / "session.yaml").write_text(yaml.safe_dump(cfg))
    out = run_session(f, tmp_path / "outputs", registry=tmp_path / "platform.db")
    man = json.loads((out / "manifest.json").read_text())
    assert man["state"] == "succeeded"
    s = json.loads((out / "right" / "summary.json").read_text())["summary"]
    assert s["trials"] == 0 and s["median_diameter_mean_axes_px"] > 0
    assert (out / "right" / "plots" / "01_overview_centre_diameter.png").exists()
    assert (out / "right" / "demo_right_pupil.xlsx").exists()


def test_video_probe_and_read(tmp_path):
    p = write_demo_video(tmp_path / "v.avi", np.full(12, 100.0), np.full(12, 80.0), np.full(12, 10.0))
    info = probe(p)
    assert info.frame_count == 12 and info.width == 720
    frames = list(read_frames(p, 4, 5, info, crop=(50, 30, 100, 100)))
    assert len(frames) == 5 and frames[0].shape == (100, 100)
    assert frames[0][50, 50] < 80  # pupil (dark) at the crop centre


REF = os.environ.get("PUPIL_REFERENCE_SESSION")


@pytest.mark.skipif(not REF, reason="set PUPIL_REFERENCE_SESSION to a real session folder (e.g. Claudius)")
def test_reference_session_matches_previous_analysis(tmp_path):
    """Claudius 2026-10-19, full-frame Schroeder model: values from the earlier platform run and measure_pupil.py."""
    out = run_session(Path(REF), tmp_path)
    s = json.loads((out / "left" / "summary.json").read_text())
    assert s["threshold"]["threshold"] == pytest.approx(27.2408, abs=1e-3)
    assert s["summary"]["fast_movement_candidate_events"] == 170
    assert s["summary"]["fast_movement_candidate_samples"] == 469
    assert s["quality"]["originally_missing"] == 24
    assert s["summary"]["median_diameter_mean_axes_px"] == pytest.approx(22.30, abs=0.01)
    assert s["summary"]["median_diameter_lab_px"] == pytest.approx(19.8, abs=0.05)
    assert s["quality"]["frames_with_low_confidence_points"] == 3541
