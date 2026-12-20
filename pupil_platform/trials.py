"""Stimulus-aligned pupil responses (new), on top of the backbone's alignment.

Alignment itself (stimulus time -> nearest camera frame, errors, flags) and the legacy
per-trial eye-movement summaries come from ``backbone/science/timestamps.py`` and
``backbone/science/trials.py``. This module adds what the backbone does not have:
baseline-normalised pupil-diameter responses per trial and trial-aligned matrices for
the raster and PSTH plots.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .backbone.science.movement import count_boolean_events
from .backbone.science.timestamps import nearest_frame_indices
from .settings import AnalysisSettings


def aligned_matrix(values: np.ndarray, t: np.ndarray, onsets: np.ndarray, rel: np.ndarray) -> np.ndarray:
    """Trials × time, sampled at onset + rel from the nearest frame (within half a frame, else NaN).

    No interpolation across missing data, so blinks stay visible as gaps.
    """
    dt = float(np.median(np.diff(t)))
    out = np.full((len(onsets), len(rel)), np.nan)
    for i, on in enumerate(onsets):
        target = on + rel
        idx = nearest_frame_indices(t, target)
        ok = np.abs(t[idx] - target) <= dt / 2 + 1e-9
        out[i, ok] = values[idx[ok]]
    return out


def relative_time_grid(timing: pd.DataFrame, dt: float, s: AnalysisSettings) -> np.ndarray:
    longest = float(np.nanmax(timing.stim_offset - timing.stim_onset)) if len(timing) else 0.0
    return np.arange(-s.baseline_s, longest + s.post_s + dt / 2, dt)


def _mean(a: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(a)) if a.size else float("nan")


def pupil_responses(frames: pd.DataFrame, timing: pd.DataFrame, s: AnalysisSettings) -> pd.DataFrame:
    """One row per trial: baseline / response diameter, % change, centre shift, event rates."""
    t = frames.t_s.to_numpy()
    diam = frames.trial_diameter_px.to_numpy()
    cand = frames.fast_movement_candidate.to_numpy(bool)
    blink = frames.blink_lab.to_numpy(bool)
    px = frames.X_Position_filled.to_numpy()
    py = frames.Y_Position_filled.to_numpy()
    rows = []
    for _, tr in timing.iterrows():
        on, off = tr.stim_onset, tr.stim_offset
        r_end = off if s.response_end_s is None else on + s.response_end_s
        base = (t >= on - s.baseline_s) & (t < on)
        resp = (t >= on + s.response_start_s) & (t <= r_end)
        stim = (t >= on) & (t <= off)
        both = base | resp
        b, r = _mean(diam[base]), _mean(diam[resp])
        valid = float(np.isfinite(diam[both]).mean()) if both.any() else 0.0
        bx, by, rx, ry = _mean(px[base]), _mean(py[base]), _mean(px[resp]), _mean(py[resp])
        dur = float(off - on)
        n_fast = count_boolean_events(cand[stim])
        rows.append(dict(
            trial_number=int(tr.trial_number),
            baseline_diameter_px=b, response_diameter_px=r, delta_diameter_px=r - b,
            pct_change_diameter=100 * (r - b) / b if np.isfinite(b) and b else np.nan,
            baseline_centre_x_px=bx, baseline_centre_y_px=by, response_centre_x_px=rx, response_centre_y_px=ry,
            centre_shift_px=float(np.hypot(rx - bx, ry - by)),
            fast_candidate_events_in_stimulus=n_fast,
            fast_event_rate_per_min=60 * n_fast / dur if dur > 0 else np.nan,
            blink_frames_in_stimulus=int(blink[stim].sum()),
            valid_fraction=valid,
            included=bool(valid >= s.min_valid_fraction and np.isfinite(b) and np.isfinite(r)),
        ))
    cols = ["trial_number", "baseline_diameter_px", "response_diameter_px", "delta_diameter_px", "pct_change_diameter",
            "baseline_centre_x_px", "baseline_centre_y_px", "response_centre_x_px", "response_centre_y_px",
            "centre_shift_px", "fast_candidate_events_in_stimulus", "fast_event_rate_per_min",
            "blink_frames_in_stimulus", "valid_fraction", "included"]
    resp = pd.DataFrame(rows, columns=cols)
    if not len(resp):  # tracking-only session: keep the key types equal so the merge gives an empty table
        resp["trial_number"] = resp["trial_number"].astype(timing["trial_number"].dtype)
    out = timing.merge(resp, on="trial_number")
    out["included"] = out["included"].astype(bool)
    out["duration_s"] = out.stim_offset - out.stim_onset
    return out
