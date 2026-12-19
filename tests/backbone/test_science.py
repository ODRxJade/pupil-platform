"""Scientific calculations against values known in closed form."""

import math

import numpy as np
import pandas as pd
import pytest

from pupil_platform.backbone.science.blinks import BlinkSettings, EyeState, LiveBlinkStateMachine, detect_blinks_offline, tracking_loss_intervals
from pupil_platform.backbone.science.causal import CausalPupilFilter, CausalSettings
from pupil_platform.backbone.science.evaluation import landmark_errors, summarise_errors
from pupil_platform.backbone.science.geometry import GeometrySettings, fit_circle, pupil_geometry
from pupil_platform.backbone.science.kinematics import KinematicsSettings, compute_frame_metrics, interpolate_short_gaps, segmented_savgol_derivative
from pupil_platform.backbone.science.movement import boolean_runs, count_boolean_events, gaussian_sd_threshold, local_gaussian_threshold
from pupil_platform.backbone.science.pipeline import AnalysisSettings, run_offline_analysis
from pupil_platform.backbone.science.splits import SplitSettings, check_no_leakage, make_split
from pupil_platform.backbone.science.stats import compare_groups, describe, trend
from pupil_platform.backbone.synthetic import make_session


def test_interpolate_only_short_internal_gaps():
    s = pd.Series([np.nan, 1, np.nan, np.nan, 4, np.nan, np.nan, np.nan, 8, np.nan])
    out = interpolate_short_gaps(s, 2)
    assert np.isnan(out[0]) and np.isnan(out[9])  # edges stay missing
    assert out[2] == pytest.approx(2) and out[3] == pytest.approx(3)  # 2-frame gap filled
    assert out[5:8].isna().all()  # 3-frame gap left alone


def test_sg_velocity_of_constant_motion_is_exact():
    dt = 1 / 60
    x = 3.0 * np.arange(100)  # 3 px per frame = 180 px/s
    v = segmented_savgol_derivative(x, np.ones(100, bool), 5, 2, dt)
    np.testing.assert_allclose(v, 180.0, rtol=1e-9)
    acc = segmented_savgol_derivative(0.5 * 100 * (np.arange(100) * dt) ** 2, np.ones(100, bool), 5, 2, dt, deriv=2)
    np.testing.assert_allclose(acc, 100.0, rtol=1e-6)  # x = a t^2 / 2 -> a = 100 px/s^2


def test_sg_segments_do_not_bridge_gaps():
    x = np.concatenate([np.arange(10.0), [np.nan] * 5, 100 + np.arange(3.0), [np.nan], 200 + np.arange(10.0)])
    mask = np.isfinite(x)
    v = segmented_savgol_derivative(x, mask, 5, 2, 1.0)
    assert np.allclose(v[:10], 1.0)
    assert np.isnan(v[15:18]).all()  # 3-sample segment shorter than the window
    assert np.allclose(v[19:], 1.0)  # no jump of +100 leaks in


def test_frame_metrics_units_and_flags():
    pos = pd.DataFrame({"X_Position": 2.0 * np.arange(60), "Y_Position": np.zeros(60)})
    pos.loc[10, "X_Position"] = np.nan
    df = compute_frame_metrics(pos, 1 / 30)
    assert bool(df.loc[10, "coordinate_interpolated"])
    np.testing.assert_allclose(df["resultant_v_sg"].dropna(), 60.0, rtol=1e-9)  # 2 px/frame * 30 fps
    assert df.loc[0, "resultant_v"] == 0.0
    with pytest.raises(ValueError):
        KinematicsSettings(sg_window_length=4).validate()


def test_threshold_and_events():
    vals = np.r_[np.zeros(1000), [100.0]]
    thr = gaussian_sd_threshold(vals, 5)
    assert thr.threshold == pytest.approx(vals.mean() + 5 * vals.std())  # norm.fit = MLE (ddof 0)
    assert count_boolean_events([0, 1, 1, 0, 1, 0, 0, 1]) == 3
    assert count_boolean_events([1, 1, 0]) == 1
    assert boolean_runs([0, 1, 1, 0, 1]) == [(1, 2), (4, 4)]
    assert local_gaussian_threshold([3.0, 3.0]) == (3.0, 0.0, 3.0)  # SD 0 -> mean (legacy)
    with pytest.raises(ValueError):
        gaussian_sd_threshold([np.nan])


def test_pupil_geometry_on_a_known_circle():
    r, cx, cy = 10.0, 50.0, 40.0
    pts = {"leftpupil": (cx - r, cy), "rightpupil": (cx + r, cy), "dorsalpupil": (cx, cy - r), "ventralpupil": (cx, cy + r),
           "lefteyelid": (20, 40), "righteyelid": (80, 40), "dorsaleyelid": (50, 25), "ventraleyelid": (50, 55)}
    row = {}
    for lm, (x, y) in pts.items():
        row[f"{lm}_x"], row[f"{lm}_y"], row[f"{lm}_likelihood"] = x, y, 0.99
    df = pd.DataFrame([row, {**row, "leftpupil_likelihood": 0.1}])
    g = pupil_geometry(df, GeometrySettings(likelihood_threshold=0.6))
    assert g.loc[0, "pupil_diameter_px"] == pytest.approx(20.0)
    assert g.loc[0, "pupil_area_px2"] == pytest.approx(math.pi * 100)
    assert (g.loc[0, "X_Position"], g.loc[0, "Y_Position"]) == (cx, cy)
    assert g.loc[0, "eye_openness"] == pytest.approx(30 / 60)
    assert np.isnan(g.loc[1, "pupil_diameter_px"]) and np.isnan(g.loc[1, "X_Position"])  # low-confidence point removed, centre not biased
    assert bool(g.loc[1, "any_low_confidence"])
    assert fit_circle(np.array([cx - r, cx + r, cx]), np.array([cy, cy, cy - r]))[2] == pytest.approx(r)
    g2 = pupil_geometry(df.iloc[:1], GeometrySettings(roi=(0, 0, 45, 100)))
    assert bool(g2.loc[0, "any_outside_roi"])
    assert pupil_geometry(df.iloc[:1], GeometrySettings(mm_per_px=0.05)).loc[0, "pupil_diameter_mm"] == pytest.approx(1.0)


def test_live_blink_state_machine_sequence():
    sm = LiveBlinkStateMachine(BlinkSettings(unvalidated=False))
    seq = [0.6] * 5 + [0.4, 0.15, 0.1, 0.3, 0.5] + [0.6] * 5
    states = []
    for i, o in enumerate(seq):
        st = sm.update(i * 0.02, o, 0.9)
        states.append(st.state)
    assert EyeState.CLOSING in states and EyeState.CLOSED in states and EyeState.REOPENING in states
    assert states[-1] == EyeState.OPEN
    assert st.time_since_reopen_s == pytest.approx(0.02 * 5)  # reopened at the 0.5 sample (0.83 of baseline)
    low = sm.update(1.0, float("nan"), 0.1)
    assert "low_eyelid_confidence" in low.flags and low.state == EyeState.OPEN


def test_offline_blinks_and_tracking_loss_on_synthetic_truth():
    syn = make_session(seed=5, duration_s=60)
    res = run_offline_analysis(syn.pose, syn.timestamps, syn.stimuli)
    blinks = res.events[res.events["kind"] == "blink"]
    truth = syn.truth_events[syn.truth_events["kind"] == "blink"]
    assert len(blinks) >= 1
    # every detected blink overlaps a true blink (precision), and none are "confirmed"
    for _, b in blinks.iterrows():
        assert ((truth["frame_start"] <= b.frame_end) & (truth["frame_end"] >= b.frame_start)).any()
    assert not blinks["confirmed"].any()
    tl = tracking_loss_intervals(np.arange(10) / 10, np.array([1, 1, 0, 0, 0, 1, 0, 1, 1, 1], bool))
    assert tl[["frame_start", "frame_end"]].values.tolist() == [[2, 4]]
    assert detect_blinks_offline(np.arange(100) / 60, np.full(100, 0.6)).empty


def test_movement_events_are_candidates_not_saccades():
    syn = make_session(seed=9, duration_s=60)
    res = run_offline_analysis(syn.pose, syn.timestamps, syn.stimuli)
    kinds = set(res.events["kind"])
    assert "saccade" not in kinds and "fast_movement_candidate" in kinds
    assert res.trial_summaries["global_threshold_px_s"].nunique() == 1  # one recording-wide threshold


def test_causal_filter_flags_and_gap_reset():
    f = CausalPupilFilter(CausalSettings(position_tau_s=0.0, max_gap_s=0.1, velocity_threshold_px_s=100))
    assert "filter_start" in f.update(0.0, 0, 0).flags
    s = f.update(0.01, 2, 0)
    assert s.speed == pytest.approx(200) and s.fast_movement_candidate
    assert "gap_reset" in f.update(0.5, 2, 0).flags
    assert "low_confidence" in f.update(0.51, 2, 0, confidence=0.1).flags
    assert "non_monotonic_timestamp" in f.update(0.4, 2, 0).flags


def test_rmse_naming():
    truth = pd.DataFrame({"image_id": ["a", "a"], "landmark": ["p", "q"], "x": [0.0, 0.0], "y": [0.0, 0.0]})
    pred = pd.DataFrame({"image_id": ["a", "a"], "landmark": ["p", "q"], "x": [3.0, 0.0], "y": [4.0, 1.0], "likelihood": [0.9, 0.2]})
    s = summarise_errors(landmark_errors(truth, pred, pcutoff=0.6))
    assert s["overall"]["mean_euclidean_px"] == pytest.approx(3.0)
    assert s["overall"]["rms_px"] == pytest.approx(math.sqrt((25 + 1) / 2))
    assert s["overall_pcutoff"]["n_points"] == 1


def test_split_is_deterministic_and_leakage_free():
    imgs = pd.DataFrame({"image_id": [f"v{v}/f{f}" for v in range(3) for f in range(0, 400, 10)], "source_video": [f"v{v}" for v in range(3) for _ in range(0, 400, 10)], "frame_index": [f for _ in range(3) for f in range(0, 400, 10)]})
    s1 = make_split(imgs, SplitSettings(seed=1, min_gap_frames=30, max_hash_distance=None))
    s2 = make_split(imgs, SplitSettings(seed=1, min_gap_frames=30, max_hash_distance=None))
    pd.testing.assert_frame_equal(s1, s2)
    assert check_no_leakage(s1)
    # frames 10 apart (< 30) must share a group: each video becomes one group here
    assert s1.groupby("group").size().max() == 40
    by_video = make_split(imgs, SplitSettings(strategy="by_video", seed=3))
    assert by_video.groupby(by_video["image_id"].str[:2])["split"].nunique().max() == 1
    hashes = {i: 0 for i in imgs["image_id"][:5]}  # identical images join one group
    s3 = make_split(imgs, SplitSettings(min_gap_frames=0, max_hash_distance=0), hashes)
    assert s3.set_index("image_id").loc[list(hashes), "group"].nunique() == 1


def test_stats_are_deterministic_and_labelled():
    a = describe([1, 2, 3, 4, 5], "px/s", seed=3)
    assert a == describe([1, 2, 3, 4, 5], "px/s", seed=3)
    assert a["n"] == 5 and a["unit"] == "px/s" and a["interpretation"] == "descriptive"
    c = compare_groups([1, 2, 3, 4], [5, 6, 7, 8], "px/s")
    assert "not evidence of causation" in c["interpretation"] and c["mean_difference"] == -4
    t = trend([0, 1, 2, 3], [1, 3, 5, 7], "px/s")
    assert t["slope"] == pytest.approx(2.0)


def test_legacy_parity_settings_disable_acceleration():
    s = AnalysisSettings.legacy_parity()
    assert s.dt_mode == "container_fps" and not s.kinematics.compute_acceleration


def test_split_refuses_when_everything_is_one_group():
    imgs = pd.DataFrame({"image_id": [f"f{f}" for f in range(0, 100, 5)], "source_video": "v", "frame_index": list(range(0, 100, 5))})
    with pytest.raises(ValueError, match="Split is unusable"):
        make_split(imgs, SplitSettings(min_gap_frames=30))
