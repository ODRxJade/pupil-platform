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

With no ``rois``, the whole frame is used (``fullSVD``) at preview size (960 px wide by default).
On the full 1280x1024 Claudius frame Facemap ran out of memory (8 GB machine); the preview
size with ``sbin: 4`` used about 2 GB.

Boxes measured on Claudius 2026-10-19 (1280x1024, Schroeder rig) from Facemap keypoints:
face 0,0,1100,800; whisker pad 330,330,250,200; snout 120,300,200,260.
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
    keypoints_exclude: list[str] = field(default_factory=lambda: ["mouth", "lowerlip", "paw", "nosebridge"])
    """Facemap points to drop. Defaults: not visible in the lab's side-view eye camera (checked on Claudius:
    they land on the headplate or floor). Eye corners, nose and whiskers I-III are usable."""
    keypoints_box: list[int] | None = None
    """Face box (x, y, w, h, original pixels) for the keypoint network; default = whole frame."""
    keypoints_batch: int = 8
    """Frames per keypoint-network batch (Facemap's library default is 1, which is slow)."""
    proc_components: int = 100
    """Motion-SVD components kept in Facemap's _proc.npy (it computes 500; at 500 the file grows by
    ~4 kB per frame per region, about 2.5 GB for a 300k-frame session). 0 keeps all."""

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "FaceSettings":
        d = dict(d or {})
        rois = [FaceROI(**{k: (str(v) if k == "name" else int(v)) for k, v in r.items()}) for r in d.pop("rois", []) or []]
        if d.get("keypoints_box") is not None:
            d["keypoints_box"] = [int(v) for v in d["keypoints_box"]]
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
    keep = int(fs.proc_components)
    if keep > 0:
        _trim_proc(res, max(keep, k))
        np.save(savename, res)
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


def _trim_proc(res: dict, keep: int) -> None:
    """Keep the first ``keep`` motion-SVD components in a Facemap proc dict (in place)."""
    for key in ("motSVD", "motMask"):
        res[key] = [v[:, :keep] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] > keep else v
                    for v in res.get(key) or []]
    res["motMask_reshape"] = [v[..., :keep] if isinstance(v, np.ndarray) and v.ndim == 3 and v.shape[-1] > keep else v
                              for v in res.get("motMask_reshape") or []]
    if isinstance(res.get("motSv"), np.ndarray):
        res["motSv"] = res["motSv"][:keep]


def run_keypoints(preview: Path, out_dir: Path, fs: FaceSettings, scale: float) -> pd.DataFrame:
    """Facemap's face keypoint network on the preview; coordinates returned in original pixels."""
    import torch
    from facemap.pose import pose as fm_pose

    dev = fs.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    elif dev == "gpu":
        dev = "cuda"
    info = probe(preview)
    if fs.keypoints_box:
        x, y, w, h = (int(round(v * scale)) for v in fs.keypoints_box)
        bbox = [[max(0, y), min(info.height, y + h), max(0, x), min(info.width, x + w)]]
    else:
        bbox = [[0, info.height, 0, info.width]]
    # Always pass a new bbox list with bbox_set=True: Pose's default bbox=[] is a shared mutable list,
    # so a second Pose in the same process would otherwise reuse the previous video's box (Facemap 1.0.8).
    p = fm_pose.Pose(filenames=[[str(preview)]], bbox=bbox, bbox_set=True,
                     resize=True, add_padding=(bbox[0][1] - bbox[0][0]) != (bbox[0][3] - bbox[0][2]), model_name=None)
    p.device = torch.device(dev)
    p.batch_size = max(1, int(fs.keypoints_batch))
    p.pose_prediction_setup()
    pred = p.predict_landmarks(0)
    if isinstance(pred, tuple):  # Facemap 1.0.8 returns (predictions, metadata)
        pred = pred[0]
    pred = pred.cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred)  # (frames, bodyparts, 3): x, y, likelihood
    out = {"frame": np.arange(pred.shape[0])}
    drop = {d.lower() for d in fs.keypoints_exclude}
    for j, bp in enumerate(p.bodyparts):
        if bp.split("(")[0].strip().lower() in drop or bp.lower() in drop:
            continue
        b = bp.replace("(", "_").replace(")", "").replace(" ", "_")
        out[f"kp_{b}_x"] = pred[:, j, 0] / scale
        out[f"kp_{b}_y"] = pred[:, j, 1] / scale
        out[f"kp_{b}_likelihood"] = pred[:, j, 2]
    return pd.DataFrame(out)


def _pad(v: np.ndarray, n: int) -> np.ndarray:
    v = np.asarray(v, float).ravel()
    return v if len(v) == n else np.concatenate([v, np.full(n - len(v), np.nan)])


def analyse_face(preview: Path, original_width: int, out_dir: Path, fs: FaceSettings, n_frames: int,
                 log=None) -> dict[str, Any]:
    """Run the configured Facemap steps; write face_features.csv.gz and face_summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pinfo = probe(preview)
    scale = pinfo.width / float(original_width or pinfo.width)
    parts, notes = [], []
    svd, proc_path = run_motion_svd(preview, out_dir, fs, scale)
    parts.append(svd)
    keypoints_done = False
    if fs.keypoints:
        if log:
            log("Facemap keypoints")
        try:
            parts.append(run_keypoints(preview, out_dir, fs, scale))
            keypoints_done = True
        except Exception as e:  # keypoints are optional; motion SVD still counts
            notes.append(f"Facemap keypoints skipped: {e}")
    df = parts[0]
    for p in parts[1:]:
        df = df.merge(p, on="frame", how="outer")
    df = df.set_index("frame").reindex(np.arange(n_frames)).reset_index()
    if len(svd) != n_frames:
        notes.append(f"Facemap read {len(svd)} frames, the pupil analysis has {n_frames}; rows were aligned by frame index.")
    df.to_csv(out_dir / "face_features.csv.gz", index=False)
    summary = dict(settings=fs.to_dict(), keypoints_done=keypoints_done, preview_scale=scale, proc_file=proc_path.name, columns=list(df.columns),
                   frames=n_frames, notes=notes)
    (out_dir / "face_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return dict(features=df, summary=summary)
