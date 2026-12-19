"""Coordinate cleaning and pupil-centre kinematics.

`interpolate_short_gaps`, `segmented_savgol_derivative` and the column recipe in
`compute_frame_metrics` are carried over from
slow_eye_movements/velocity_goel_stim_avi60fps.py (velocity) and
slow_eye_movements/stimulus_dashboard_cla1.py (acceleration, deriv=2). Column names are
kept so frame tables stay comparable with the existing `trial_*_frame_metrics.csv` files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


@dataclass(frozen=True)
class KinematicsSettings:
    max_interpolation_gap_frames: int = 2
    sg_window_length: int = 5
    sg_polyorder: int = 2
    compute_acceleration: bool = True

    def validate(self) -> None:
        if self.sg_window_length % 2 == 0:
            raise ValueError("Savitzky-Golay window length must be odd.")
        if self.sg_polyorder >= self.sg_window_length:
            raise ValueError("Savitzky-Golay polyorder must be smaller than the window length.")
        if self.max_interpolation_gap_frames < 0:
            raise ValueError("Maximum interpolation gap cannot be negative.")


def interpolate_short_gaps(series: pd.Series, maximum_gap: int) -> pd.Series:
    """Interpolate only internal NaN runs whose complete length is <= maximum_gap.

    Longer gaps and gaps at the beginning or end remain NaN.
    """

    series = series.copy()
    missing = series.isna()
    group_id = missing.ne(missing.shift(fill_value=False)).cumsum()
    group_size = missing.groupby(group_id).transform("sum")
    completely_interpolated = series.interpolate(method="linear", limit_area="inside")
    short_gap_mask = missing & (group_size <= maximum_gap)
    series.loc[short_gap_mask] = completely_interpolated.loc[short_gap_mask]
    return series


def segmented_savgol_derivative(values, valid_mask, window_length, polyorder, delta, deriv=1):
    """Savitzky-Golay derivative computed separately inside each contiguous valid segment.

    Segments shorter than the window stay NaN, so long missing sections never
    contaminate neighbouring valid data.
    """

    values = np.asarray(values, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    derivative = np.full(values.shape, np.nan, dtype=np.float64)

    sample_count = len(values)
    start = 0
    while start < sample_count:
        if not valid_mask[start]:
            start += 1
            continue
        end = start
        while end < sample_count and valid_mask[end]:
            end += 1
        segment = values[start:end]
        if len(segment) >= window_length:
            derivative[start:end] = savgol_filter(
                x=segment,
                window_length=window_length,
                polyorder=polyorder,
                deriv=deriv,
                delta=delta,
                mode="interp",
            )
        start = end
    return derivative


def compute_frame_metrics(positions: pd.DataFrame, dt: float, settings: KinematicsSettings | None = None) -> pd.DataFrame:
    """Build the per-frame table the legacy scripts build, from X_Position / Y_Position.

    positions: one row per camera frame, columns X_Position and Y_Position in pixels
    (any other columns, such as Frame, are carried through). Units of the outputs:
    px for positions, px/s for velocities, px/s^2 for accelerations.
    """

    settings = settings or KinematicsSettings()
    settings.validate()
    missing = [c for c in ("X_Position", "Y_Position") if c not in positions.columns]
    if missing:
        raise KeyError(f"Missing spreadsheet columns: {missing}")

    df = positions.reset_index(drop=True).copy()
    df["X_Position"] = pd.to_numeric(df["X_Position"], errors="coerce")
    df["Y_Position"] = pd.to_numeric(df["Y_Position"], errors="coerce")
    df["coordinate_originally_valid"] = df["X_Position"].notna() & df["Y_Position"].notna()

    gap = settings.max_interpolation_gap_frames
    df["X_Position_filled"] = interpolate_short_gaps(df["X_Position"], gap)
    df["Y_Position_filled"] = interpolate_short_gaps(df["Y_Position"], gap)
    df["coordinate_interpolated"] = (
        ~df["coordinate_originally_valid"] & df["X_Position_filled"].notna() & df["Y_Position_filled"].notna()
    )
    df["coordinate_usable"] = df["X_Position_filled"].notna() & df["Y_Position_filled"].notna()

    df["vx"] = df["X_Position_filled"].diff() / dt
    df["vy"] = df["Y_Position_filled"].diff() / dt
    df["resultant_v"] = np.hypot(df["vx"], df["vy"])

    usable = df["coordinate_usable"].to_numpy(dtype=bool)
    x = df["X_Position_filled"].to_numpy(dtype=np.float64)
    y = df["Y_Position_filled"].to_numpy(dtype=np.float64)
    kw = dict(valid_mask=usable, window_length=settings.sg_window_length, polyorder=settings.sg_polyorder, delta=dt)
    df["vx_sg"] = segmented_savgol_derivative(x, deriv=1, **kw)
    df["vy_sg"] = segmented_savgol_derivative(y, deriv=1, **kw)
    df["resultant_v_sg"] = np.hypot(df["vx_sg"], df["vy_sg"])

    if settings.compute_acceleration:
        df["ax_sg"] = segmented_savgol_derivative(x, deriv=2, **kw)
        df["ay_sg"] = segmented_savgol_derivative(y, deriv=2, **kw)
        df["resultant_a_sg"] = np.hypot(df["ax_sg"], df["ay_sg"])

    # The first row has no previous position from which to calculate raw velocity.
    df.loc[df.index[0], ["vx", "vy", "resultant_v"]] = 0.0
    return df


def coordinate_quality(df: pd.DataFrame) -> dict:
    """Counts the legacy script printed, returned as numbers."""

    return {
        "frames": int(len(df)),
        "originally_missing": int((~df["coordinate_originally_valid"]).sum()),
        "interpolated": int(df["coordinate_interpolated"].sum()),
        "remaining_invalid": int((~df["coordinate_usable"]).sum()),
    }
