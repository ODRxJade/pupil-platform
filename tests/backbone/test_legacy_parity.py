"""Parity with the existing slow_eye_movements outputs on the real Caligula recording.

Recomputes the legacy pipeline through the platform's science modules and adapters with
AnalysisSettings.legacy_parity() and compares against the CSVs the original script wrote.
Skipped when the recording is not on this machine.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pupil_platform.backbone.adapters.metadata import MatlabPackedMetadata
from pupil_platform.backbone.adapters.pose import LegacyExcelPoseSource
from pupil_platform.backbone.science.pipeline import AnalysisSettings, run_offline_analysis

DATA = Path(os.environ.get("PD_LEGACY_DATA_DIR", Path(__file__).resolve().parents[3] / "ProcessedData" / "daisuke_dataset_28_08_26" / "slow_eye_movements"))
OUT = DATA / "stimulus_videos"

pytestmark = [pytest.mark.realdata, pytest.mark.skipif(not (DATA / "Caligula_2026-08-26_1_1.mat").exists(), reason="Caligula recording not present")]

# Values read from overlay_t1.avi with OpenCV (verified): the container says 40 FPS.
CONTAINER_FPS = 40.0
VIDEO_FRAMES = 92654


@pytest.fixture(scope="module")
def legacy_result():
    meta = MatlabPackedMetadata(DATA / "Caligula_2026-08-26_1_1.mat").load()
    pose = LegacyExcelPoseSource(DATA / "eye.xyPos - Copy.xlsx").load()
    result = run_offline_analysis(pose, meta.eye_timestamps, meta.stimuli, AnalysisSettings.legacy_parity(), container_fps=CONTAINER_FPS, frame_count_video=VIDEO_FRAMES)
    return meta, result


def test_timing_table_matches(legacy_result):
    _, r = legacy_result
    old = pd.read_csv(OUT / "stimulus_clip_timings.csv")
    cols = ["trial_number", "stimulus_id", "stim_onset", "stim_offset", "onset_frame", "offset_frame", "clip_start_frame", "clip_end_frame"]
    pd.testing.assert_frame_equal(r.timing[cols].reset_index(drop=True), old[cols], check_dtype=False)


def test_trial_summaries_match(legacy_result):
    _, r = legacy_result
    old = pd.read_csv(OUT / "analysis" / "all_trial_summaries.csv")
    new = r.trial_summaries
    assert list(new["trial_number"]) == list(old["trial_number"])
    for col in [c for c in old.columns if c not in ("video_file", "video_frames", "video_fps")]:
        np.testing.assert_allclose(new[col].to_numpy(float), old[col].to_numpy(float), rtol=1e-9, atol=1e-9, err_msg=col)


def test_stimulus_summaries_match(legacy_result):
    _, r = legacy_result
    old = pd.read_csv(OUT / "analysis" / "all_stimulus_summaries.csv")
    for col in old.columns:
        np.testing.assert_allclose(r.stimulus_summaries[col].to_numpy(float), old[col].to_numpy(float), rtol=1e-9, atol=1e-9, err_msg=col)


def test_frame_metrics_match_one_trial(legacy_result):
    _, r = legacy_result
    old = pd.read_csv(OUT / "analysis" / "stimulus_1" / "trial_015_frame_metrics.csv")
    new = r.trial_frames[15]
    for col in old.columns:
        a, b = new[col].to_numpy(), old[col].to_numpy()
        if a.dtype == bool or b.dtype == bool:
            assert (a.astype(bool) == b.astype(bool)).all(), col
        else:
            np.testing.assert_allclose(a.astype(float), b.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=col)


def test_timestamp_rate_and_scaling_warning(legacy_result):
    meta, r = legacy_result
    assert abs(r.quality["timestamp_rate_hz"] - 60.06) < 0.05
    assert any("timestamp-based values are 1.502x larger" in w for w in r.warnings)
    assert any("92654 frames but there are 92653 camera timestamps" in w for w in r.warnings)
    assert meta.provenance["xfile"] == "vmovie3sequentialGrating.x"


def test_timestamp_mode_only_rescales_velocity(legacy_result):
    """Default (timestamp dt) changes px/s by the 60.06/40 ratio but not the detections."""
    meta, legacy = legacy_result
    pose = LegacyExcelPoseSource(DATA / "eye.xyPos - Copy.xlsx").load()
    new = run_offline_analysis(pose, meta.eye_timestamps, meta.stimuli, AnalysisSettings(kinematics=AnalysisSettings.legacy_parity().kinematics), container_fps=CONTAINER_FPS, frame_count_video=VIDEO_FRAMES)
    ratio = new.threshold["threshold"] / legacy.threshold["threshold"]
    assert abs(ratio - (1 / new.dt_s) / CONTAINER_FPS) < 1e-9
    assert (new.frames["fast_movement_candidate"] == legacy.frames["fast_movement_candidate"]).all()
