"""Per-trial, per-stimulus and per-session summaries.

The per-trial and per-stimulus recipes are `analyse_stimulus_video_folders` from
slow_eye_movements/velocity_goel_stim_avi60fps.py (acceleration statistics from
stimulus_dashboard_cla1.py) with the plotting and AVI reading removed: the clip's frame
count and FPS are passed in by the caller (video adapter) when available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .movement import above_threshold, count_boolean_events, local_gaussian_threshold


def safe_stimulus_label(value) -> str:
    """Filename-safe label for a stimulus identifier (legacy helper)."""

    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    label = str(value)
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in label)


def _finite(values) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values[np.isfinite(values)]


TRIAL_SUMMARY_COLUMNS = [
    "stimulus_id", "trial_number", "source_start_frame", "source_end_frame", "expected_frames", "video_frames",
    "video_fps", "valid_velocity_samples", "mean_velocity_px_s", "median_velocity_px_s", "std_velocity_px_s",
    "maximum_velocity_px_s", "local_gaussian_mean_px_s", "local_gaussian_std_px_s", "local_threshold_px_s",
    "global_threshold_px_s", "global_fast_samples", "global_fast_events", "local_fast_samples", "local_fast_events",
    "global_fast_sample_percentage"]
STIMULUS_SUMMARY_COLUMNS = [
    "stimulus_id", "number_of_trials", "pooled_valid_samples", "pooled_gaussian_mean_px_s", "pooled_gaussian_std_px_s",
    "pooled_local_threshold_px_s", "mean_of_trial_means_px_s", "between_trial_sd_px_s",
    "mean_global_fast_sample_percentage"]
"""Columns of the (empty) tables returned for a recording without stimulus trials (tracking-only session)."""


def analyse_trials(
    frame_data: pd.DataFrame,
    timing: pd.DataFrame,
    recording_threshold: float,
    fps: float,
    video_info: dict[int, tuple[int, float]] | None = None,
    k: float = 5.0,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Slice the whole-recording frame table into trials and summarise them.

    timing needs trial_number, stimulus_id, clip_start_frame, clip_end_frame.
    Returns (frame tables by trial number, trial summaries, stimulus summaries).
    Trials are processed in the legacy order: stimulus folders sorted by their label as
    text ("stimulus_1", "stimulus_10", ...), then by trial number.
    """

    video_info = video_info or {}
    timing = timing.copy()
    timing["_label"] = timing["stimulus_id"].map(safe_stimulus_label)
    # Text sort of the label matches the legacy sort of "stimulus_<label>" folder names.
    timing = timing.sort_values(["_label", "trial_number"])

    frame_tables: dict[int, pd.DataFrame] = {}
    trial_rows: list[dict] = []
    stimulus_rows: list[dict] = []
    has_acc = "resultant_a_sg" in frame_data.columns

    for label, group in timing.groupby("_label", sort=False):
        stim_trials = []
        stim_velocity_groups = []
        for _, t in group.iterrows():
            trial_number = int(t["trial_number"])
            start = max(0, int(t["clip_start_frame"]))
            end = min(len(frame_data) - 1, int(t["clip_end_frame"]))
            if end < start:
                continue

            trial_df = frame_data.iloc[start : end + 1].copy()
            trial_df.insert(0, "source_frame", np.arange(start, end + 1))
            trial_df.insert(1, "trial_number", trial_number)
            trial_df.insert(2, "stimulus_id", t["stimulus_id"])
            trial_df["trial_time_seconds"] = (trial_df["source_frame"] - start) / fps

            velocities = _finite(trial_df["resultant_v_sg"])
            if velocities.size == 0:
                continue

            trial_df["fast_movement_candidate_global"] = above_threshold(trial_df["resultant_v_sg"], recording_threshold)
            local_mean, local_std, local_threshold = local_gaussian_threshold(velocities, k)
            trial_df["fast_movement_candidate_local"] = above_threshold(trial_df["resultant_v_sg"], local_threshold)
            frame_tables[trial_number] = trial_df

            global_mask = trial_df["fast_movement_candidate_global"].to_numpy(dtype=bool)
            local_mask = trial_df["fast_movement_candidate_local"].to_numpy(dtype=bool)
            clip_frames, clip_fps = video_info.get(trial_number, (end - start + 1, float("nan")))

            summary = {
                "stimulus_id": t["stimulus_id"],
                "trial_number": trial_number,
                "source_start_frame": start,
                "source_end_frame": end,
                "expected_frames": end - start + 1,
                "video_frames": clip_frames,
                "video_fps": clip_fps,
                "valid_velocity_samples": int(velocities.size),
                "mean_velocity_px_s": float(np.mean(velocities)),
                "median_velocity_px_s": float(np.median(velocities)),
                "std_velocity_px_s": float(np.std(velocities, ddof=1)) if velocities.size > 1 else 0.0,
                "maximum_velocity_px_s": float(np.max(velocities)),
                "local_gaussian_mean_px_s": local_mean,
                "local_gaussian_std_px_s": local_std,
                "local_threshold_px_s": local_threshold,
                "global_threshold_px_s": float(recording_threshold),
                "global_fast_samples": int(global_mask.sum()),
                "global_fast_events": count_boolean_events(global_mask),
                "local_fast_samples": int(local_mask.sum()),
                "local_fast_events": count_boolean_events(local_mask),
            }
            if has_acc:
                acc = _finite(trial_df["resultant_a_sg"])
                summary["mean_acceleration_px_s2"] = float(np.mean(acc)) if acc.size else float("nan")
                summary["median_acceleration_px_s2"] = float(np.median(acc)) if acc.size else float("nan")
                summary["maximum_acceleration_px_s2"] = float(np.max(acc)) if acc.size else float("nan")
            summary["global_fast_sample_percentage"] = 100 * summary["global_fast_samples"] / summary["valid_velocity_samples"]

            stim_trials.append(summary)
            stim_velocity_groups.append(velocities)

        if not stim_trials:
            continue
        trial_rows.extend(stim_trials)
        tdf = pd.DataFrame(stim_trials)
        pooled = np.concatenate(stim_velocity_groups)
        pooled_mean, pooled_std, pooled_threshold = local_gaussian_threshold(pooled, k)
        stimulus_rows.append(
            {
                "stimulus_id": tdf["stimulus_id"].iloc[0],
                "number_of_trials": len(tdf),
                "pooled_valid_samples": int(pooled.size),
                "pooled_gaussian_mean_px_s": pooled_mean,
                "pooled_gaussian_std_px_s": pooled_std,
                "pooled_local_threshold_px_s": pooled_threshold,
                "mean_of_trial_means_px_s": float(tdf["mean_velocity_px_s"].mean()),
                "between_trial_sd_px_s": float(tdf["mean_velocity_px_s"].std()),
                "mean_global_fast_sample_percentage": float(tdf["global_fast_sample_percentage"].mean()),
            }
        )

    if not trial_rows:
        if len(timing):  # trials were given but none could be cut out of the recording
            raise ValueError("No stimulus trials could be analysed.")
        return frame_tables, pd.DataFrame(columns=TRIAL_SUMMARY_COLUMNS), pd.DataFrame(columns=STIMULUS_SUMMARY_COLUMNS)
    return frame_tables, pd.DataFrame(trial_rows), pd.DataFrame(stimulus_rows)


def session_summary(frame_data: pd.DataFrame, threshold: float, dt: float) -> dict:
    """Whole-recording numbers with units and sample counts."""

    v = _finite(frame_data["resultant_v_sg"])
    mask = above_threshold(frame_data["resultant_v_sg"], threshold)
    out = {
        "frames": int(len(frame_data)),
        "duration_s": float(len(frame_data) * dt),
        "valid_velocity_samples": int(v.size),
        "mean_velocity_px_s": float(np.mean(v)) if v.size else float("nan"),
        "median_velocity_px_s": float(np.median(v)) if v.size else float("nan"),
        "maximum_velocity_px_s": float(np.max(v)) if v.size else float("nan"),
        "threshold_px_s": float(threshold),
        "fast_movement_candidate_samples": int(mask.sum()),
        "fast_movement_candidate_events": count_boolean_events(mask),
    }
    if "pupil_diameter_px" in frame_data.columns:
        d = _finite(frame_data["pupil_diameter_px"])
        out["median_pupil_diameter_px"] = float(np.median(d)) if d.size else float("nan")
    return out
