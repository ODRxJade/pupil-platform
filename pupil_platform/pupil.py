"""Lab (``measure_pupil.py``) pupil measures, added next to the backbone's geometry.

The backbone (``backbone/science/geometry.py``) gives the pupil centre
(``X_Position``/``Y_Position``: mean of the four pupil points, only when both axes are
present) and ``pupil_diameter_px`` (mean of the horizontal and vertical spans).

The lab's EyeVideoAnalysis ``measure_pupil.py`` (Schroeder lab) defines things
differently, as recorded in the SCI3990 evidence register:

- blink = left OR right pupil point below the likelihood cutoff
- centre x = midpoint of left/right pupil points, centre y = midpoint of dorsal/ventral
- diameter = vertical extent (ventral y − dorsal y); a spline estimate of the height
  where one vertical point fails; 5-frame median filter; NaN during blinks

NOTE: re-implemented from that description, because ``measure_pupil.py`` itself lives
outside ``pupil_dynamics_platform`` and has not been copied in yet. Its viewing-angle
correction is not reproduced. On Claudius 2026-10-19 the median diameter here is 19.8 px,
the value ``measure_pupil.py`` gave (19.8 px).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from .backbone.science.geometry import PUPIL_POINTS
from .backbone.science.movement import boolean_runs


def _point(df: pd.DataFrame, bp: str, pcut: float):
    x = df[f"{bp}_x"].to_numpy(np.float64).copy()
    y = df[f"{bp}_y"].to_numpy(np.float64).copy()
    lik = df[f"{bp}_likelihood"].to_numpy(np.float64)
    ok = np.isfinite(lik) & (lik >= pcut) & np.isfinite(x) & np.isfinite(y)
    x[~ok] = np.nan
    y[~ok] = np.nan
    return x, y


def _spline_fill(values: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    out = values.copy()
    good = np.isfinite(values)
    if good.sum() < 4 or not fill_mask.any():
        return out
    idx = np.flatnonzero(good)
    cs = CubicSpline(idx, values[good], extrapolate=False)
    t = np.flatnonzero(fill_mask)
    out[t] = cs(t)
    return out


def lab_measures(landmarks: pd.DataFrame, pcutoff: float = 0.6, median_frames: int = 5) -> pd.DataFrame:
    missing = [bp for bp in PUPIL_POINTS if f"{bp}_likelihood" not in landmarks]
    if missing:
        raise ValueError(f"Landmark table lacks pupil points {missing} (expected the 9-point Schroeder Lab schema)")
    lx, _ = _point(landmarks, "leftpupil", pcutoff)
    rx, _ = _point(landmarks, "rightpupil", pcutoff)
    _, dy = _point(landmarks, "dorsalpupil", pcutoff)
    _, vy = _point(landmarks, "ventralpupil", pcutoff)
    lik_l = landmarks["leftpupil_likelihood"].to_numpy(np.float64)
    lik_r = landmarks["rightpupil_likelihood"].to_numpy(np.float64)
    blink = ~((lik_l >= pcutoff) & (lik_r >= pcutoff))

    height = vy - dy
    one_missing = ~blink & ~np.isfinite(height)
    height = _spline_fill(np.where(blink, np.nan, height), one_missing)
    cx = np.where(blink, np.nan, (lx + rx) / 2)
    cy = (dy + vy) / 2
    only_d = ~blink & np.isfinite(dy) & ~np.isfinite(vy)
    only_v = ~blink & ~np.isfinite(dy) & np.isfinite(vy)
    cy[only_d] = dy[only_d] + height[only_d] / 2
    cy[only_v] = vy[only_v] - height[only_v] / 2
    cy[blink] = np.nan
    if median_frames > 1:
        height = pd.Series(height).rolling(median_frames, center=True, min_periods=1).median().to_numpy()
    height[blink] = np.nan
    return pd.DataFrame({"X_Position_lab": cx, "Y_Position_lab": cy, "diameter_lab_px": height,
                         "vertical_spline_filled": one_missing, "blink_lab": blink})


def blink_episodes(blink: np.ndarray, t: np.ndarray) -> pd.DataFrame:
    rows = [dict(kind="blink_pupil_likelihood", frame_start=a, frame_end=b, t_start_s=float(t[a]),
                 t_end_s=float(t[b]), source="measure_pupil rule (L or R pupil likelihood < cutoff)",
                 confirmed=False, peak=None, unit=None) for a, b in boolean_runs(blink)]
    return pd.DataFrame(rows, columns=["kind", "frame_start", "frame_end", "t_start_s", "t_end_s", "source",
                                       "confirmed", "peak", "unit"])
