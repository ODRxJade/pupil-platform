"""Offline analysis pipeline: pose table + timestamps + stimulus table -> results.

This is the legacy script's sequence with each step made explicit and parameterised:
geometry (when landmarks are present) -> coordinate cleaning -> SG kinematics ->
recording-wide threshold -> stimulus alignment -> trial / stimulus / session summaries
-> blink and tracking-loss intervals. The `legacy_parity()` settings reproduce the
existing CSV outputs exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import blinks as blink_mod
from .geometry import GeometrySettings, pupil_geometry
from .kinematics import KinematicsSettings, compute_frame_metrics, coordinate_quality
from .movement import above_threshold, boolean_runs, gaussian_sd_threshold
from .timestamps import AlignmentResult, align_stimuli, resolve_dt, trial_windows
from .trials import analyse_trials, session_summary


@dataclass(frozen=True)
class AnalysisSettings:
    dt_mode: str = "timestamps"  # timestamps | container_fps (legacy)
    threshold_k_sd: float = 5.0
    pre_stimulus_s: float = 0.0
    post_stimulus_s: float = 0.0
    kinematics: KinematicsSettings = field(default_factory=KinematicsSettings)
    geometry: GeometrySettings = field(default_factory=GeometrySettings)
    blinks: blink_mod.BlinkSettings = field(default_factory=blink_mod.BlinkSettings)
    min_tracking_loss_frames: int = 3

    @staticmethod
    def legacy_parity() -> "AnalysisSettings":
        """Exactly the settings of velocity_goel_stim_avi60fps.py (no acceleration)."""
        return AnalysisSettings(dt_mode="container_fps", kinematics=KinematicsSettings(compute_acceleration=False))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OfflineResult:
    frames: pd.DataFrame
    dt_s: float
    dt_source: str
    threshold: dict
    alignment: AlignmentResult | None
    timing: pd.DataFrame | None
    trial_frames: dict[int, pd.DataFrame]
    trial_summaries: pd.DataFrame
    stimulus_summaries: pd.DataFrame
    session: dict
    events: pd.DataFrame
    quality: dict
    settings: dict
    warnings: list[str]


LANDMARK_SUFFIX = "_x"


def _has_landmarks(pose: pd.DataFrame) -> bool:
    return "leftpupil_x" in pose.columns and "rightpupil_x" in pose.columns


def run_offline_analysis(
    pose: pd.DataFrame,
    timestamps,
    stimuli: pd.DataFrame | None,
    settings: AnalysisSettings | None = None,
    container_fps: float | None = None,
    frame_count_video: int | None = None,
    video_info: dict | None = None,
) -> OfflineResult:
    """stimuli: columns onset_s, offset_s, stimulus_id (trial order = row order)."""

    s = settings or AnalysisSettings()
    warnings: list[str] = []
    ts = np.asarray(timestamps, dtype=np.float64).ravel() if timestamps is not None else None

    if _has_landmarks(pose):
        geom = pupil_geometry(pose, s.geometry)
        positions = pd.concat([pose[[c for c in pose.columns if c == "Frame"]], geom], axis=1)
    else:
        positions = pose

    dt, dt_source = resolve_dt(s.dt_mode, ts, container_fps)
    if s.dt_mode == "container_fps" and ts is not None:
        ts_dt, _ = resolve_dt("timestamps", ts)
        ratio = dt / ts_dt
        if abs(ratio - 1) > 0.02:
            warnings.append(
                f"Container FPS gives dt={dt * 1000:.2f} ms but timestamps give {ts_dt * 1000:.2f} ms; "
                f"velocities and thresholds in px/s are {1 / ratio:.3f}x the timestamp-based values "
                f"(timestamp-based values are {ratio:.3f}x larger); threshold crossings are unchanged."
            )

    frames = compute_frame_metrics(positions, dt, s.kinematics)
    thr = gaussian_sd_threshold(frames["resultant_v_sg"], s.threshold_k_sd)
    frames["fast_movement_candidate"] = above_threshold(frames["resultant_v_sg"], thr.threshold)

    n = len(frames)
    if ts is not None:
        t_axis = np.full(n, np.nan)
        m = min(n, ts.size)
        t_axis[:m] = ts[:m]
        frames["t_s"] = t_axis
    else:
        frames["t_s"] = np.arange(n) * dt

    alignment = timing = None
    trial_frames: dict = {}
    trial_summaries = stimulus_summaries = pd.DataFrame()
    if stimuli is not None and len(stimuli) and ts is not None:
        alignment = align_stimuli(ts, stimuli["onset_s"], stimuli["offset_s"], stimuli["stimulus_id"], frame_count_video, n)
        warnings.extend(alignment.warnings)
        fps_for_windows = 1.0 / dt
        on = np.array([t.onset_frame for t in alignment.trials])
        off = np.array([t.offset_frame for t in alignment.trials])
        frame_count = frame_count_video if frame_count_video is not None else n
        start, end = trial_windows(on, off, fps_for_windows, frame_count, s.pre_stimulus_s, s.post_stimulus_s)
        timing = pd.DataFrame(
            {
                "trial_number": [t.trial_number for t in alignment.trials],
                "stimulus_id": [t.stimulus_id for t in alignment.trials],
                "stim_onset": [t.onset_s for t in alignment.trials],
                "stim_offset": [t.offset_s for t in alignment.trials],
                "onset_frame": on,
                "offset_frame": off,
                "clip_start_frame": start,
                "clip_end_frame": end,
                "onset_error_s": [t.onset_error_s for t in alignment.trials],
                "offset_error_s": [t.offset_error_s for t in alignment.trials],
                "flags": [";".join(t.flags) for t in alignment.trials],
            }
        )
        trial_frames, trial_summaries, stimulus_summaries = analyse_trials(frames, timing, thr.threshold, fps_for_windows, video_info, s.threshold_k_sd)

    events = _events(frames, s)
    session = session_summary(frames, thr.threshold, dt)
    quality = coordinate_quality(frames) | {
        "dt_source": dt_source,
        "timestamp_rate_hz": alignment.timestamp_report.estimated_rate_hz if alignment else (1 / resolve_dt("timestamps", ts)[0] if ts is not None else None),
        "max_alignment_error_s": alignment.max_abs_error_s if alignment else None,
    }
    if "any_low_confidence" in frames.columns:
        quality["frames_with_low_confidence_points"] = int(frames["any_low_confidence"].sum())

    return OfflineResult(
        frames=frames,
        dt_s=dt,
        dt_source=dt_source,
        threshold=asdict(thr),
        alignment=alignment,
        timing=timing,
        trial_frames=trial_frames,
        trial_summaries=trial_summaries,
        stimulus_summaries=stimulus_summaries,
        session=session,
        events=events,
        quality=quality,
        settings=s.to_dict(),
        warnings=warnings,
    )


def _events(frames: pd.DataFrame, s: AnalysisSettings) -> pd.DataFrame:
    t = frames["t_s"].to_numpy()
    rows = []
    for a, b in boolean_runs(frames["fast_movement_candidate"].to_numpy()):
        rows.append({"kind": "fast_movement_candidate", "frame_start": a, "frame_end": b, "t_start_s": t[a], "t_end_s": t[b], "source": "detected", "confirmed": False, "peak": float(np.nanmax(frames["resultant_v_sg"].iloc[a : b + 1])), "unit": "px/s"})
    if "eye_openness" in frames.columns:
        conf = frames.get("eyelid_confidence")
        bl = blink_mod.detect_blinks_offline(t, frames["eye_openness"], conf, s.blinks)
        for _, r in bl.iterrows():
            rows.append({"kind": "blink", "frame_start": int(r.frame_start), "frame_end": int(r.frame_end), "t_start_s": r.onset_s, "t_end_s": r.reopen_s, "source": r.source, "confirmed": bool(r.confirmed), "peak": r.min_relative_openness, "unit": "relative openness"})
    tl = blink_mod.tracking_loss_intervals(t, frames["coordinate_usable"].to_numpy(), s.min_tracking_loss_frames)
    for _, r in tl.iterrows():
        rows.append({"kind": "tracking_loss", "frame_start": int(r.frame_start), "frame_end": int(r.frame_end), "t_start_s": r.onset_s, "t_end_s": r.reopen_s, "source": "tracking_loss", "confirmed": False, "peak": None, "unit": None})
    return pd.DataFrame(rows, columns=["kind", "frame_start", "frame_end", "t_start_s", "t_end_s", "source", "confirmed", "peak", "unit"])
