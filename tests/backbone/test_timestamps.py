"""Timestamp alignment: nearest-sample mapping, errors, flags and count mismatches."""

import numpy as np
import pytest

from pupil_platform.backbone.adapters.metadata import ManualStimulusTable
from pupil_platform.backbone.science.timestamps import LEGACY_FALLBACK_FPS, align_stimuli, inspect_timestamps, nearest_frame_indices, resolve_dt, trial_windows


def test_nearest_frame_ties_go_to_earlier_sample():
    eye = np.array([0.0, 1.0, 2.0, 3.0])
    assert nearest_frame_indices(eye, [0.5, 1.49, 1.51, 2.5]).tolist() == [0, 1, 2, 2]


def test_nearest_frame_clamps_outside_range():
    eye = np.array([1.0, 2.0, 3.0])
    assert nearest_frame_indices(eye, [-5, 99]).tolist() == [0, 2]


def test_nearest_frame_rejects_unsorted_or_empty():
    with pytest.raises(ValueError):
        nearest_frame_indices([0, 2, 1], [1])
    with pytest.raises(ValueError):
        nearest_frame_indices([], [1])


def test_inspect_timestamps_rate_and_gaps():
    ts = np.arange(0, 10, 1 / 60)
    ts = np.delete(ts, range(100, 110))  # 10 dropped frames
    rep = inspect_timestamps(ts)
    assert abs(rep.estimated_rate_hz - 60) < 1e-6
    assert rep.gap_indices == [99]
    assert rep.is_monotonic


def test_alignment_errors_are_recorded_in_seconds():
    eye = np.arange(0, 20, 1 / 60)  # 60 Hz from t=0
    on = np.array([1.004, 5.0])  # 1.004 lands 4 ms from frame 60 (t=1.0)
    off = on + 2
    res = align_stimuli(eye, on, off, [1, 2])
    t0 = res.trials[0]
    assert t0.onset_frame == 60
    assert t0.onset_error_s == pytest.approx(1.0 - 1.004)
    assert res.max_abs_error_s < 1 / 120 + 1e-9
    assert all(not t.flags for t in res.trials)


def test_alignment_flags_events_outside_recording_and_count_mismatch():
    eye = np.arange(0, 10, 1 / 60)
    res = align_stimuli(eye, [2.0, 12.0], [3.0, 13.0], ["a", "b"], frame_count_video=len(eye) + 1, frame_count_pose=len(eye))
    assert "outside_recording" in res.trials[1].flags
    assert "onset_error_exceeds_tolerance" in res.trials[1].flags
    assert any("video has 601 frames but there are 600 camera timestamps (difference +1)" in w for w in res.warnings)
    assert not any("pose table" in w for w in res.warnings)


def test_alignment_flags_offset_before_onset_and_length_mismatch():
    eye = np.arange(0, 10, 0.01)
    assert "offset_before_onset" in align_stimuli(eye, [5.0], [4.0], [1]).trials[0].flags
    with pytest.raises(ValueError):
        align_stimuli(eye, [1.0, 2.0], [1.5], [1, 2])


def test_resolve_dt_modes():
    ts = np.arange(0, 5, 1 / 60.06)
    dt, src = resolve_dt("timestamps", ts)
    assert dt == pytest.approx(1 / 60.06)
    assert "60.060 Hz" in src
    assert resolve_dt("container_fps", None, 40.0)[0] == pytest.approx(1 / 40)
    assert resolve_dt("container_fps", None, 0.0)[0] == pytest.approx(1 / LEGACY_FALLBACK_FPS)
    with pytest.raises(ValueError):
        resolve_dt("timestamps", None)


def test_trial_windows_match_legacy_clamping():
    s, e = trial_windows([5, 100], [50, 199], fps=40, frame_count=200, pre_seconds=0.25, post_seconds=0.25)
    assert s.tolist() == [0, 90] and e.tolist() == [60, 199]


def test_manual_stimulus_table_validates_columns(tmp_path):
    p = tmp_path / "stim.csv"
    p.write_text("onset_s,offset_s\n1,2\n")
    with pytest.raises(KeyError):
        ManualStimulusTable(p).load()
    p.write_text("onset_s,offset_s,stimulus_id\n1,2,A\n3,4,B\n")
    meta = ManualStimulusTable(p, eye_timestamps=np.arange(0, 5, 0.1)).load()
    assert meta.source == "manual_table" and len(meta.stimuli) == 2
