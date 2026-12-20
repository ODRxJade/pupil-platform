"""Facemap stage: face motion SVD and face keypoints on the same frame clock as the pupil.

Facemap (Syeda et al. 2024, Nature Neuroscience; github.com/MouseLand/facemap, GPL-3.0)
is used as a library. It reads the H.264 preview written at intake (frame i of the
preview is frame i of the original video), so its traces line up frame for frame with
the DeepLabCut landmarks and with ``eyeTimes``.

Outputs, per eye, in ``outputs/<session>/<eye>/face/``:

* ``face_features.csv.gz``: one row per frame. ``motion_<roi>`` (motion energy),
  ``motsvd_<roi>_<k>`` (top motion-SVD components) for each region, and
  ``kp_<bodypart>_{x,y,likelihood}`` when keypoints are enabled. Coordinates are in
  original-video pixels.
* ``<video>_proc.npy``: Facemap's own output, so the same run can be opened in the
  Facemap desktop GUI.

Regions come from ``session.yaml``::

    face:
      enabled: true
      keypoints: false        # Facemap's face-keypoint network (needs torch + its weights)
      svd_components: 10
      sbin: 4
      rois:                   # pixel boxes in the original video
        - {name: whisker_pad, x: 100, y: 300, w: 200, h: 150}
        - {name: snout, x: 0, y: 400, w: 150, h: 150}

With no ``rois``, the whole frame is used (``fullSVD``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .video import probe


@dataclass
class FaceROI:
    name: str
    x: int
    y: int
    w: int
    h: int


@dataclass
class FaceSettings:
    enabled: bool = False
    keypoints: bool = False
    svd_components: int = 10
    sbin: int = 4
    rois: list[FaceROI] = field(default_factory=list)
    device: str = "auto"

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "FaceSettings":
        d = dict(d or {})
        rois = [FaceROI(**{k: (str(v) if k == "name" else int(v)) for k, v in r.items()}) for r in d.pop("rois", []) or []]
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(rois=rois, **known)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def facemap_available() -> bool:
    try:
        import facemap.process  # noqa: F401
        return True
    except Exception:
        return False


def _proc_rois(rois: list[FaceROI], scale: float, Ly: int, Lx: int) -> list[dict]:
    out = []
    for i, r in enumerate(rois):
        x0, y0 = max(0, int(round(r.x * scale))), max(0, int(round(r.y * scale)))
        x1, y1 = min(Lx, int(round((r.x + r.w) * scale))), min(Ly, int(round((r.y + r.h) * scale)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError(f"Face region '{r.name}' is outside the video or smaller than 8 px")
        out.append(dict(rind=1, rtype="motion SVD", iROI=i, ivid=0, color=(255, 0, 0),
                        yrange=np.arange(y0, y1), xrange=np.arange(x0, x1), saturation=0))
    return out


def run_motion_svd(preview: Path, out_dir: Path, fs: FaceSettings, scale: float) -> tuple[pd.DataFrame, Path]:
    """Run Facemap's motion SVD on the preview; return per-frame features and the _proc.npy path."""
    from facemap import process

    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe(preview)
    Ly, Lx = info.height, info.width
    rois = _proc_rois(fs.rois, scale, Ly, Lx) if fs.rois else None
    proc = dict(sbin=max(1, int(fs.sbin)), fullSVD=not fs.rois, save_mat=False, rois=rois,
                sy=np.array([0]), sx=np.array([0]), savepath=str(out_dir))
    savename = process.run([[str(preview)]], sbin=proc["sbin"], motSVD=True, movSVD=False, proc=proc,
                           savepath=str(out_dir))
    res = np.load(savename, allow_pickle=True).item()
    k = int(fs.svd_components)
    cols: dict[str, np.ndarray] = {}
    names = ["frame"] + [r.name for r in fs.rois] if fs.rois else ["frame"]
    # Facemap index 0 = full frame (empty when fullSVD is off), 1.. = ROIs in order.
    for i, name in enumerate(names):
        if i >= len(res["motion"]) or res["motion"][i] is None or np.size(res["motion"][i]) == 0:
            continue
        cols[f"motion_{name}"] = np.asarray(res["motion"][i], float)
        v = res["motSVD"][i] if i < len(res["motSVD"]) else None
        if v is not None and np.size(v):
            v = np.asarray(v, float)
            for j in range(min(k, v.shape[1])):
                cols[f"motsvd_{name}_{j + 1}"] = v[:, j]
    n = max((len(c) for c in cols.values()), default=0)
    df = pd.DataFrame({"frame": np.arange(n)} | {c: _pad(v, n) for c, v in cols.items()})
    return df, Path(savename)


def run_keypoints(preview: Path, out_dir: Path, fs: FaceSettings, scale: float) -> pd.DataFrame:
    """Facemap's face keypoint network on the preview; coordinates returned in original pixels."""
    import torch
    from facemap.pose import pose as fm_pose

    dev = fs.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    elif dev == "gpu":
        dev = "cuda"
    p = fm_pose.Pose(filenames=[[str(preview)]], model_name=None)
    p.device = torch.device(dev)
    p.pose_prediction_setup()
    pred = p.predict_landmarks(0).cpu().numpy()  # (frames, bodyparts, 3) = x, y, likelihood
    out = {"frame": np.arange(pred.shape[0])}
    for j, bp in enumerate(p.bodyparts):
        b = bp.replace("(", "_").replace(")", "").replace(" ", "_")
        out[f"kp_{b}_x"] = pred[:, j, 0] / scale
        out[f"kp_{b}_y"] = pred[:, j, 1] / scale
        out[f"kp_{b}_likelihood"] = pred[:, j, 2]
    return pd.DataFrame(out)


def _pad(v: np.ndarray, n: int) -> np.ndarray:
    v = np.asarray(v, float).ravel()
    return v if len(v) == n else np.concatenate([v, np.full(n - len(v), np.nan)])


def analyse_face(preview: Path, original_width: int, out_dir: Path, fs: FaceSettings, n_frames: int) -> dict[str, Any]:
    """Run the configured Facemap steps; write face_features.csv.gz and face_summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pinfo = probe(preview)
    scale = pinfo.width / float(original_width or pinfo.width)
    parts, notes = [], []
    svd, proc_path = run_motion_svd(preview, out_dir, fs, scale)
    parts.append(svd)
    if fs.keypoints:
        try:
            parts.append(run_keypoints(preview, out_dir, fs, scale))
        except Exception as e:  # keypoints are optional; motion SVD still counts
            notes.append(f"Facemap keypoints skipped: {e}")
    df = parts[0]
    for p in parts[1:]:
        df = df.merge(p, on="frame", how="outer")
    df = df.set_index("frame").reindex(np.arange(n_frames)).reset_index()
    if len(svd) != n_frames:
        notes.append(f"Facemap read {len(svd)} frames, the pupil analysis has {n_frames}; rows were aligned by frame index.")
    df.to_csv(out_dir / "face_features.csv.gz", index=False)
    summary = dict(settings=fs.to_dict(), preview_scale=scale, proc_file=proc_path.name, columns=list(df.columns),
                   frames=n_frames, notes=notes)
    (out_dir / "face_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return dict(features=df, summary=summary)
