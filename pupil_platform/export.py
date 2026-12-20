"""Excel workbooks.

Per eye: ``<session>_<eye>_pupil.xlsx`` with sheets
  README, frames (per-frame centre X/Y, diameter, blink, speed, ...),
  landmarks (raw DLC x/y/likelihood), trials, trial/stimulus_eye_movements, stimulus_stats, tests,
  events (blinks + fast-movement candidates), quality, settings.
Per session: ``<session>_summary.xlsx`` with the per-eye trial tables side by
side and the left-vs-right tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXCEL_MAX_ROWS = 1_048_575

FRAME_COLUMNS = [
    ("frame", "Video frame index (0-based)"),
    ("t_s", "Camera timestamp (s), from packed.expt.eyeTimes"),
    ("X_Position", "Pupil centre X (px, full frame): mean of the 4 pupil points (backbone geometry)"),
    ("Y_Position", "Pupil centre Y (px)"),
    ("X_Position_lab", "Pupil centre X, lab measure_pupil rule: midpoint of left/right pupil points"),
    ("Y_Position_lab", "Pupil centre Y, lab rule: midpoint of dorsal/ventral pupil points"),
    ("trial_diameter_px", "Diameter used for the trial analysis (settings: diameter_method)"),
    ("diameter_lab_px", "Lab diameter: ventral − dorsal height, 5-frame median, NaN in blinks"),
    ("pupil_diameter_px", "Backbone diameter: mean of horizontal and vertical pupil spans"),
    ("pupil_horizontal_px", "Left–right pupil span"),
    ("pupil_vertical_px", "Dorsal–ventral pupil span"),
    ("pupil_area_px2", "Ellipse area from the two spans"),
    ("blink_lab", "Blink by the lab rule: left or right pupil point below the likelihood cutoff"),
    ("eyelid_aperture_px", "Dorsal–ventral eyelid distance"),
    ("eye_width_px", "Left–right eyelid distance"),
    ("eye_openness", "Eyelid aperture / eye width"),
    ("X_Position_filled", "Centre X after filling internal gaps ≤ max_interpolation_gap frames"),
    ("Y_Position_filled", "Centre Y after gap filling"),
    ("coordinate_interpolated", "Centre was filled by interpolation"),
    ("vx_sg", "Savitzky–Golay velocity X (px/s)"),
    ("vy_sg", "Savitzky–Golay velocity Y (px/s)"),
    ("resultant_v_sg", "Resultant pupil-centre speed (px/s)"),
    ("resultant_a_sg", "Resultant acceleration (px/s²)"),
    ("fast_movement_candidate", "Speed above mean + k·SD (a candidate, not a confirmed saccade)"),
    ("trial_number", "Trial the frame belongs to (stimulus on), else empty"),
    ("stimulus_id", "Stimulus shown at this frame, else empty"),
    ("pupil_confidence", "Lowest DLC likelihood of the 4 pupil points"),
]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype(int)
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(np.isinf(df[num]))
    return df


def _write(writer, df: pd.DataFrame, sheet: str, widths: int = 14) -> None:
    df = _clean(df)
    if len(df) > EXCEL_MAX_ROWS:
        df = df.iloc[:EXCEL_MAX_ROWS]
    df.to_excel(writer, sheet_name=sheet, index=False, na_rep="")
    ws = writer.sheets[sheet]
    ws.freeze_panes(1, 0)
    ws.set_column(0, max(0, len(df.columns) - 1), widths)
    if len(df.columns):
        ws.autofilter(0, 0, max(1, len(df)), len(df.columns) - 1)


def eye_workbook(path: Path, session: str, eye: str, frames: pd.DataFrame, landmarks: pd.DataFrame,
                 trials: pd.DataFrame, trial_eye_movements: pd.DataFrame, stimulus_eye_movements: pd.DataFrame,
                 stats: dict[str, pd.DataFrame], events: pd.DataFrame,
                 quality: dict[str, Any], settings: dict[str, Any], face: pd.DataFrame | None = None) -> Path:
    cols = [c for c, _ in FRAME_COLUMNS if c in frames.columns]
    readme = pd.DataFrame(
        [("Session", session), ("Eye", eye), ("Units", "pixels (full video frame, origin top-left), seconds"),
         ("", ""), ("Sheet: frames", "One row per video frame")] +
        [(f"  {c}", d) for c, d in FRAME_COLUMNS if c in cols] +
        [("Sheet: landmarks", "Raw DeepLabCut output: x, y, likelihood per landmark"),
         ("Sheet: trials", "Stimulus timing matched to frames + per-trial pupil response measures"),
         ("Sheet: trial_eye_movements", "Backbone legacy per-trial velocity summaries (slow_eye_movements recipe)"),
         ("Sheet: stimulus_eye_movements", "Backbone legacy per-stimulus velocity summaries"),
         ("Sheet: stimulus_stats", "Per-stimulus mean % diameter change, bootstrap CI, Wilcoxon, Holm"),
         ("Sheet: tests", "Whole-session tests"),
         ("Sheet: events", "Fast-movement candidates, eyelid blinks and tracking loss (backbone) + lab-rule blinks"),
         ("Sheet: quality", "Data-quality counts and the time base used"),
         ("Sheet: settings", "Every analysis setting used for this run")] +
        ([("Sheet: face", "Facemap: motion energy (motion_<region>) and top motion-SVD components "
                          "(motsvd_<region>_<k>) per frame; kp_* = Facemap face keypoints (original pixels)")]
         if face is not None else []),
        columns=["item", "description"])
    with pd.ExcelWriter(path, engine="xlsxwriter") as w:
        _write(w, readme, "README", 60)
        _write(w, frames[cols], "frames")
        _write(w, landmarks, "landmarks")
        _write(w, trials, "trials")
        _write(w, trial_eye_movements, "trial_eye_movements")
        _write(w, stimulus_eye_movements, "stimulus_eye_movements")
        _write(w, stats["per_stimulus"], "stimulus_stats")
        _write(w, stats["tests"], "tests", 22)
        _write(w, events, "events")
        _write(w, pd.DataFrame(sorted(quality.items()), columns=["measure", "value"]).astype(str), "quality", 40)
        _write(w, pd.DataFrame(sorted(settings.items()), columns=["setting", "value"]).astype(str), "settings", 30)
        if face is not None:
            f = face.copy()
            if "t_s" in frames and len(frames) == len(f):
                f.insert(1, "t_s", frames["t_s"].to_numpy())
            _write(w, f, "face")
    return path


def session_workbook(path: Path, session: str, per_eye_trials: dict[str, pd.DataFrame],
                     per_eye_stats: dict[str, dict[str, pd.DataFrame]], eyes_tests: pd.DataFrame | None,
                     summary: dict[str, Any]) -> Path:
    with pd.ExcelWriter(path, engine="xlsxwriter") as w:
        rows = []
        for eye, s in summary.get("eyes", {}).items():
            for k, v in s.items():
                rows.append(dict(eye=eye, measure=k, value=v))
        _write(w, pd.DataFrame(rows, columns=["eye", "measure", "value"]).astype(str), "summary", 28)
        for eye, tr in per_eye_trials.items():
            _write(w, tr, f"trials_{eye}")
            _write(w, per_eye_stats[eye]["per_stimulus"], f"stimulus_stats_{eye}")
        if eyes_tests is not None and len(eyes_tests):
            _write(w, eyes_tests, "left_vs_right", 30)
    return path
