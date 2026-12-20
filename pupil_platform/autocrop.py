"""Automatic eye crop.

Without a crop, DeepLabCut runs on the full camera frame. On an 8 GB laptop GPU, a 400x320
eye crop runs about 9x faster than full 1280x1024 frames (docs/VALIDATION.md). When an eye
has no crop in session.yaml or the settings, the platform first runs the model on a few
short full-frame samples spread across the video. It then centres a crop on the median
pupil position, enlarged when needed so that the eyelid corners fit with a margin.

If the pupil is not found reliably in the probe, the run stays full frame and says why.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PUPIL = ("leftpupil", "dorsalpupil", "rightpupil", "ventralpupil")
EYELID = ("lefteyelid", "dorsaleyelid", "righteyelid", "ventraleyelid")


def crop_from_probe(lm: pd.DataFrame, width: int, height: int, size: tuple[int, int] = (400, 320),
                    min_likelihood: float = 0.9, min_good_fraction: float = 0.5, margin: int = 40) -> dict:
    """Choose a crop (x, y, w, h) from probe landmarks. Pure function, no model needed.

    Returns a dict with ``crop`` (None means full frame), ``reason`` and the numbers used.
    """
    lik = lm[[f"{p}_likelihood" for p in PUPIL]].to_numpy(float)
    good = (lik >= min_likelihood).all(axis=1)
    frac = float(good.mean()) if len(good) else 0.0
    info = dict(probe_frames=int(len(lm)), probe_good_fraction=round(frac, 3), min_likelihood=min_likelihood)
    if frac < min_good_fraction:
        return dict(info, crop=None, reason=f"pupil found in only {frac:.0%} of {len(lm)} probe frames "
                                            f"(need {min_good_fraction:.0%}); staying full frame")
    g = lm[good]
    cx = float(np.median(np.mean([g[f"{p}_x"] for p in PUPIL], axis=0)))
    cy = float(np.median(np.mean([g[f"{p}_y"] for p in PUPIL], axis=0)))
    w, h = size
    lid_ok = [p for p in EYELID if f"{p}_likelihood" in g and (g[f"{p}_likelihood"] >= min_likelihood).mean() >= 0.5]
    if lid_ok:  # make sure the whole eye fits
        xs = np.concatenate([g.loc[g[f"{p}_likelihood"] >= min_likelihood, f"{p}_x"] for p in lid_ok])
        ys = np.concatenate([g.loc[g[f"{p}_likelihood"] >= min_likelihood, f"{p}_y"] for p in lid_ok])
        w = max(w, int(2 * (max(cx - np.percentile(xs, 1), np.percentile(xs, 99) - cx) + margin)))
        h = max(h, int(2 * (max(cy - np.percentile(ys, 1), np.percentile(ys, 99) - cy) + margin)))
    w, h = min(w + w % 2, width), min(h + h % 2, height)
    x0 = int(round(min(max(cx - w / 2, 0), width - w)))
    y0 = int(round(min(max(cy - h / 2, 0), height - h)))
    return dict(info, crop=(x0, y0, w, h), pupil_centre_px=(round(cx, 1), round(cy, 1)),
                reason=f"centred on the median pupil position of {int(good.sum())} probe frames")


def probe_landmarks(video: str | Path, cfg: Path, snapshot: Path, width: int, height: int, frame_count: int,
                    container_fps: float, samples: int = 8, per_sample: int = 8) -> pd.DataFrame:
    """Run the model on ``samples`` short full-frame segments spread across the video."""
    from deeplabcut.pose_estimation_tensorflow.config import load_config
    from deeplabcut.pose_estimation_tensorflow.core import predict

    c = load_config(str(cfg))
    c["init_weights"] = str(snapshot)
    c["batch_size"] = 1
    sess, inputs, outputs = predict.setup_pose_prediction(c)
    names = list(c["all_joints_names"])
    starts = np.linspace(0, max(frame_count - per_sample, 0), samples).astype(int)
    rows = []
    for s in starts:
        cmd = ["ffmpeg", "-v", "error"]
        if s:
            cmd += ["-ss", f"{s / (container_fps or 1.0):.6f}"]
        cmd += ["-i", str(video), "-frames:v", str(per_sample), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        n = len(raw) // (width * height)
        for i in range(n):
            img = np.frombuffer(raw, np.uint8, width * height, i * width * height).reshape(height, width)
            pose = predict.getposeNP(np.repeat(img[None, ..., None], 3, axis=3), c, sess, inputs, outputs)
            rows.append(np.asarray(pose).reshape(len(names), 3).ravel())
    sess.close()
    return pd.DataFrame(rows, columns=[f"{b}_{k}" for b in names for k in ("x", "y", "likelihood")])


def low_confidence_frames(lm: pd.DataFrame, pcutoff: float, crop: tuple[int, int, int, int] | None) -> dict:
    """Count frames with a low-likelihood landmark, ignoring landmarks that sit outside the crop.

    With an eye crop, the nose is outside the image, so its likelihood is always near 0.
    Counting it would flag every frame.
    """
    names = [c[:-11] for c in lm.columns if c.endswith("_likelihood")]
    used = names
    if crop:
        x0, y0, w, h = crop
        used = []
        for p in names:
            x, y = lm[f"{p}_x"].median(), lm[f"{p}_y"].median()
            inside = x0 <= x < x0 + w and y0 <= y < y0 + h
            if inside and lm[f"{p}_likelihood"].median() >= 0.1:
                used.append(p)
    low = (lm[[f"{p}_likelihood" for p in used]] < pcutoff).any(axis=1) if used else pd.Series(False, index=lm.index)
    return dict(frames=int(low.sum()), landmarks_counted=used, landmarks_ignored=sorted(set(names) - set(used)),
                per_frame=low.to_numpy())
