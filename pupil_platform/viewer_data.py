"""Pack one eye's results for the synced video viewer.

Writes ``outputs/<session>/<eye>/viewer/``:

* ``meta.json``: frame count, rates, video size, preview scale, column names, bodypart
  groups, stimulus intervals and events (blinks, fast movements).
* ``data.bin``: every column as little-endian float32, one block per column
  (column-major), so the browser can load 70k-frame sessions in one request
  (about 4 bytes x frames x columns: ~12 MB for a 40-min session with 40 columns).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io_landmarks import bodyparts

FRAME_COLS = {
    "trial_diameter_px": "Pupil diameter (px)",
    "X_Position": "Pupil centre X (px)",
    "Y_Position": "Pupil centre Y (px)",
    "resultant_v_sg": "Pupil-centre speed (px/s)",
    "eye_openness": "Eye openness",
}
FLAG_COLS = ("blink_lab", "fast_movement_candidate")


def _group(bp: str) -> str:
    b = bp.lower()
    if "pupil" in b:
        return "pupil"
    if "lid" in b or "eye" in b:
        return "eyelid"
    return "other"


def build(out_eye: str | Path, eye: str, video_size: tuple[int, int] | None = None, preview_scale: float = 1.0,
          container_fps: float | None = None) -> Path:
    out_eye = Path(out_eye)
    vdir = out_eye / "viewer"
    vdir.mkdir(exist_ok=True)
    frames = pd.read_csv(out_eye / "frames.csv.gz")
    n = len(frames)
    cols: dict[str, np.ndarray] = {"t_s": frames["t_s"].to_numpy(float)}
    labels: dict[str, str] = {}
    for c, lab in FRAME_COLS.items():
        if c in frames:
            cols[c] = pd.to_numeric(frames[c], errors="coerce").to_numpy(float)
            labels[c] = lab
    for c in FLAG_COLS:
        if c in frames:
            cols[c] = frames[c].fillna(False).astype(bool).to_numpy(float)

    bps: list[dict[str, str]] = []
    lm_file = out_eye / "landmarks.csv.gz"
    if lm_file.exists():
        lm = pd.read_csv(lm_file).iloc[:n]
        for bp in bodyparts(lm):
            for k in ("x", "y", "likelihood"):
                cols[f"lm_{bp}_{k}"] = _fit(lm[f"{bp}_{k}"].to_numpy(float), n)
            bps.append(dict(name=bp, group=_group(bp)))

    face_cols: list[str] = []
    ff = out_eye / "face" / "face_features.csv.gz"
    kps: list[str] = []
    if ff.exists():
        face = pd.read_csv(ff).iloc[:n]
        for c in face.columns:
            if c.startswith(("motion_", "motsvd_")):
                cols[c] = _fit(face[c].to_numpy(float), n)
                face_cols.append(c)
                labels[c] = _face_label(c)
            elif c.startswith("kp_"):
                cols[c] = _fit(face[c].to_numpy(float), n)
                if c.endswith("_x"):
                    kps.append(c[3:-2])

    trials, events = [], []
    tf = out_eye / "trials.csv"
    if tf.exists():
        for _, r in pd.read_csv(tf).iterrows():
            trials.append(dict(onset=float(r.stim_onset), offset=float(r.stim_offset), id=str(r.stimulus_id),
                               n=int(r.trial_number)))
    ef = out_eye / "events.csv"
    if ef.exists():
        ev = pd.read_csv(ef)
        for _, r in ev.iterrows():
            events.append(dict(kind=str(r.get("kind", "")), f0=int(r.frame_start), f1=int(r.get("frame_end", r.frame_start))))

    if video_size is None and bps:  # no video: frame big enough for every landmark
        xs = np.concatenate([cols[f"lm_{b['name']}_x"] for b in bps])
        ys = np.concatenate([cols[f"lm_{b['name']}_y"] for b in bps])
        if np.isfinite(xs).any():
            video_size = (int(np.nanpercentile(xs, 99.9) * 1.1) + 1, int(np.nanpercentile(ys, 99.9) * 1.1) + 1)
    names = list(cols)
    block = np.stack([cols[c].astype(np.float32) for c in names])  # (columns, frames)
    (vdir / "data.bin").write_bytes(block.astype("<f4").tobytes())
    t = cols["t_s"]
    meta: dict[str, Any] = dict(
        eye=eye, frames=n, columns=names, labels=labels, bodyparts=bps, face_columns=face_cols,
        face_keypoints=kps, trials=trials, events=events,
        container_fps=container_fps or (1.0 / float(np.nanmedian(np.diff(t))) if n > 1 else 30.0),
        camera_rate_hz=float(1.0 / np.nanmedian(np.diff(t))) if n > 1 else None,
        video_width=video_size[0] if video_size else None, video_height=video_size[1] if video_size else None,
        preview_scale=preview_scale, has_video=(out_eye / "preview.mp4").exists())
    (vdir / "meta.json").write_text(json.dumps(meta, default=float))
    return vdir


def _fit(v: np.ndarray, n: int) -> np.ndarray:
    v = np.asarray(v, float)
    return v[:n] if len(v) >= n else np.concatenate([v, np.full(n - len(v), np.nan)])


def _face_label(c: str) -> str:
    if c.startswith("motion_"):
        return f"Face motion: {c[7:].replace('_', ' ')}"
    roi, k = c[7:].rsplit("_", 1)
    return f"Motion SVD {k}: {roi.replace('_', ' ')}"
