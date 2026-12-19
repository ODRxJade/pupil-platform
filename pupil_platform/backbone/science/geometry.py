"""Pupil and eyelid geometry from DeepLabCut landmarks.

Landmark names follow the Schroeder Lab MousePupil project (verified in its config.yaml):
nose, leftpupil, dorsalpupil, rightpupil, ventralpupil, lefteyelid, dorsaleyelid,
righteyelid, ventraleyelid. All outputs are in pixels of the analysed frame; a mm value is
only produced when a calibration is supplied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

PUPIL_POINTS = ("leftpupil", "dorsalpupil", "rightpupil", "ventralpupil")
EYELID_POINTS = ("lefteyelid", "dorsaleyelid", "righteyelid", "ventraleyelid")
REFERENCE_LANDMARKS = ("nose",) + PUPIL_POINTS + EYELID_POINTS


@dataclass(frozen=True)
class GeometrySettings:
    likelihood_threshold: float = 0.6  # DLC project pcutoff in the reference config.yaml
    diameter_method: str = "mean_axes"  # mean_axes | horizontal | vertical | circle_fit
    roi: tuple[int, int, int, int] | None = None  # x, y, width, height in frame pixels
    mm_per_px: float | None = None  # eye-camera calibration; none is known for current data


def mask_low_confidence(points: pd.DataFrame, landmarks, threshold: float, roi=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set x/y to NaN where likelihood < threshold or the point lies outside the ROI.

    points has columns '<lm>_x', '<lm>_y', '<lm>_likelihood'. Returns (masked points,
    boolean flags with columns '<lm>_low_confidence' and '<lm>_outside_roi').
    """

    out = points.copy()
    flags = pd.DataFrame(index=points.index)
    for lm in landmarks:
        x, y = out[f"{lm}_x"], out[f"{lm}_y"]
        like = out.get(f"{lm}_likelihood", pd.Series(1.0, index=out.index))
        low = like < threshold
        outside = pd.Series(False, index=out.index)
        if roi is not None:
            rx, ry, rw, rh = roi
            outside = (x < rx) | (x >= rx + rw) | (y < ry) | (y >= ry + rh)
        bad = low | outside
        out.loc[bad, f"{lm}_x"] = np.nan
        out.loc[bad, f"{lm}_y"] = np.nan
        flags[f"{lm}_low_confidence"] = low.to_numpy()
        flags[f"{lm}_outside_roi"] = outside.to_numpy()
    return out, flags


def _dist(df, a, b):
    return np.hypot(df[f"{a}_x"] - df[f"{b}_x"], df[f"{a}_y"] - df[f"{b}_y"])


def fit_circle(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kasa) least-squares circle; returns (cx, cy, radius) or NaNs (<3 points)."""

    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if xs.size < 3:
        return float("nan"), float("nan"), float("nan")
    a = np.column_stack([xs, ys, np.ones_like(xs)])
    b = xs**2 + ys**2
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r2 = sol[2] + cx**2 + cy**2
    return float(cx), float(cy), float(np.sqrt(r2)) if r2 > 0 else float("nan")


def pupil_geometry(points: pd.DataFrame, settings: GeometrySettings | None = None) -> pd.DataFrame:
    """Per-frame pupil centre, diameters, area and eyelid opening.

    Output columns (px unless stated): X_Position, Y_Position (pupil centre, named as in the
    legacy pose table so kinematics can run unchanged), pupil_horizontal_px,
    pupil_vertical_px, pupil_diameter_px, pupil_area_px2, eyelid_aperture_px,
    eye_width_px, eye_openness (aperture / width, unitless), pupil_points_used,
    pupil_confidence (min likelihood of the pupil points), eyelid_confidence, and
    pupil_diameter_mm when mm_per_px is set.
    """

    s = settings or GeometrySettings()
    lms = [lm for lm in REFERENCE_LANDMARKS if f"{lm}_x" in points.columns]
    masked, flags = mask_low_confidence(points, lms, s.likelihood_threshold, s.roi)

    out = pd.DataFrame(index=points.index)
    horiz = _dist(masked, "leftpupil", "rightpupil")
    vert = _dist(masked, "dorsalpupil", "ventralpupil")
    out["pupil_horizontal_px"] = horiz
    out["pupil_vertical_px"] = vert

    if s.diameter_method == "mean_axes":
        diameter = pd.concat([horiz, vert], axis=1).mean(axis=1, skipna=False)
    elif s.diameter_method == "horizontal":
        diameter = horiz
    elif s.diameter_method == "vertical":
        diameter = vert
    elif s.diameter_method == "circle_fit":
        xs = masked[[f"{lm}_x" for lm in PUPIL_POINTS]].to_numpy(float)
        ys = masked[[f"{lm}_y" for lm in PUPIL_POINTS]].to_numpy(float)
        diameter = pd.Series([2 * fit_circle(xs[i], ys[i])[2] for i in range(len(xs))], index=points.index)
    else:
        raise ValueError(f"Unknown diameter method {s.diameter_method!r}")
    out["pupil_diameter_px"] = diameter
    out["pupil_area_px2"] = np.pi / 4 * horiz * vert

    px = masked[[f"{lm}_x" for lm in PUPIL_POINTS]]
    py = masked[[f"{lm}_y" for lm in PUPIL_POINTS]]
    used = px.notna().sum(axis=1)
    # Centre from the midpoints of the two axes; needs both axes so a missing point never
    # shifts the centre towards the remaining side.
    centre_ok = horiz.notna() & vert.notna()
    out["X_Position"] = np.where(centre_ok, px.mean(axis=1), np.nan)
    out["Y_Position"] = np.where(centre_ok, py.mean(axis=1), np.nan)
    out["pupil_points_used"] = used

    if all(f"{lm}_x" in masked.columns for lm in EYELID_POINTS):
        out["eyelid_aperture_px"] = _dist(masked, "dorsaleyelid", "ventraleyelid")
        out["eye_width_px"] = _dist(masked, "lefteyelid", "righteyelid")
        out["eye_openness"] = out["eyelid_aperture_px"] / out["eye_width_px"]
        out["eyelid_confidence"] = points[[f"{lm}_likelihood" for lm in EYELID_POINTS]].min(axis=1) if f"{EYELID_POINTS[0]}_likelihood" in points.columns else 1.0
    if f"{PUPIL_POINTS[0]}_likelihood" in points.columns:
        out["pupil_confidence"] = points[[f"{lm}_likelihood" for lm in PUPIL_POINTS]].min(axis=1)
    else:
        out["pupil_confidence"] = 1.0
    if s.mm_per_px:
        out["pupil_diameter_mm"] = out["pupil_diameter_px"] * s.mm_per_px

    out["any_low_confidence"] = flags.filter(like="_low_confidence").any(axis=1).to_numpy()
    out["any_outside_roi"] = flags.filter(like="_outside_roi").any(axis=1).to_numpy()
    return out


def frame_geometry(landmarks: dict[str, tuple[float, float, float]], settings: GeometrySettings | None = None) -> dict:
    """Single-frame version of `pupil_geometry` for live use (no pandas, same rules)."""

    s = settings or GeometrySettings()
    pts = {}
    low = False
    for lm, (x, y, p) in landmarks.items():
        ok = p >= s.likelihood_threshold and math.isfinite(x) and math.isfinite(y)
        if ok and s.roi is not None:
            rx, ry, rw, rh = s.roi
            ok = rx <= x < rx + rw and ry <= y < ry + rh
        low |= not ok
        pts[lm] = (x, y) if ok else None

    def dist(a, b):
        return math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) if pts.get(a) and pts.get(b) else float("nan")

    h, v = dist("leftpupil", "rightpupil"), dist("dorsalpupil", "ventralpupil")
    diameter = {"mean_axes": (h + v) / 2, "horizontal": h, "vertical": v}.get(s.diameter_method, (h + v) / 2)
    centre_ok = math.isfinite(h) and math.isfinite(v)
    cx = sum(pts[lm][0] for lm in PUPIL_POINTS) / 4 if centre_ok else float("nan")
    cy = sum(pts[lm][1] for lm in PUPIL_POINTS) / 4 if centre_ok else float("nan")
    aperture, width = dist("dorsaleyelid", "ventraleyelid"), dist("lefteyelid", "righteyelid")
    conf = [landmarks[lm][2] for lm in PUPIL_POINTS if lm in landmarks]
    lid_conf = [landmarks[lm][2] for lm in EYELID_POINTS if lm in landmarks]
    out = {
        "x": cx, "y": cy, "pupil_diameter_px": diameter, "pupil_horizontal_px": h, "pupil_vertical_px": v,
        "eyelid_aperture_px": aperture, "eye_width_px": width,
        "eye_openness": aperture / width if math.isfinite(aperture) and width and math.isfinite(width) else float("nan"),
        "pupil_confidence": min(conf) if conf else 0.0, "eyelid_confidence": min(lid_conf) if lid_conf else 0.0, "any_low_confidence": low,
    }
    if s.mm_per_px:
        out["pupil_diameter_mm"] = diameter * s.mm_per_px
    return out
