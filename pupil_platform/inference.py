"""DeepLabCut inference on an eye video, using the backbone's ``pd_pose_job`` unchanged.

``backbone/pd_pose_job.py`` is the MASSIVE job generalised from the lab's
``run_dlc_tf_mj2.py`` (the code that produced the Claudius 2026-10-19 landmarks):
ffmpeg decodes greyscale frames (optionally cropped to the eye), TensorFlow DLC
(``setup_pose_prediction`` + ``getposeNP``) predicts the landmarks, crop offsets are
added back. This module only drives it locally: it splits the video into chunks, runs
each chunk (skipping finished ones, so a stopped run resumes), and merges them with the
job's own ``merge`` check.

Model folder: anything containing ``pose_cfg.yaml`` (usually under ``test/``) and a
``snapshot-<N>.index/.meta/.data-*`` checkpoint (usually under ``train/``). For the
Schroeder Lab model that is ``.../MousePupilAug2-trainset95shuffle1``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from .video import VideoInfo, probe

CHUNK = 5000


class InferenceUnavailable(RuntimeError):
    pass


def find_model(model_dir: str | Path) -> tuple[Path, Path]:
    """Return (pose_cfg.yaml, snapshot prefix) inside ``model_dir``."""
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model folder not found: {model_dir}")
    cfgs = sorted(model_dir.rglob("pose_cfg.yaml"), key=lambda p: (p.parent.name != "test", len(p.parts)))
    if not cfgs:
        raise FileNotFoundError(f"No pose_cfg.yaml under {model_dir}")
    snaps = list(model_dir.rglob("snapshot-*.index"))
    if not snaps:
        raise FileNotFoundError(f"No TensorFlow snapshot-*.index under {model_dir}")
    best = max(snaps, key=lambda p: int(p.stem.split("-")[-1]) if p.stem.split("-")[-1].isdigit() else -1)
    return cfgs[0], best.with_suffix("")


def _tensorflow(device: str):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
        import deeplabcut.pose_estimation_tensorflow.core.predict  # noqa: F401
    except ImportError as e:  # pragma: no cover - depends on the image
        raise InferenceUnavailable(
            "TensorFlow/DeepLabCut is not installed here. Use the Docker image (docker compose up) "
            "or supply a landmarks file instead.") from e
    gpus = tf.config.list_physical_devices("GPU")
    if device == "gpu" and not gpus:
        raise RuntimeError("GPU requested but TensorFlow sees none. Start with docker-compose.gpu.yml "
                           "and check `nvidia-smi` works on the host.")
    return tf, ("gpu" if gpus and device != "cpu" else "cpu")


def run_inference(video: str | Path, model_dir: str | Path, out_csv: str | Path, device: str = "auto",
                  batch_size: int = 0, crop: tuple[int, int, int, int] | None = None,
                  progress: Callable[[int, int, float], None] | None = None,
                  info: VideoInfo | None = None) -> dict:
    from .backbone import pd_pose_job

    out_csv = Path(out_csv)
    chunks = out_csv.parent / "dlc_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    info = info or probe(video)
    n = info.frame_count
    if n <= 0:
        raise RuntimeError(f"Could not count frames in {video}")
    cfg, snapshot = find_model(model_dir)
    tf, used = _tensorflow(device)
    # Measured on an 8 GB RTX 4060 (ResNet-101): full 1280x1024 frames run out of memory from batch 16;
    # batch 8 fits and is the fastest setting for a 400x320 eye crop (67 fps). See docs/VALIDATION.md.
    bs = batch_size or (8 if used == "gpu" else 16)
    t0 = time.time()
    done = 0
    for start in range(0, n, CHUNK):
        count = min(CHUNK, n - start)
        target = chunks / f"chunk_{start:07d}.csv"
        if not target.exists():
            pd_pose_job.chunk(SimpleNamespace(
                video=str(video), cfg=str(cfg), weights=str(snapshot), fps=info.container_fps or 1.0,
                width=info.width, height=info.height, crop=",".join(map(str, crop)) if crop else "none",
                start=start, frames=count, batch=bs, out=str(target)))
            done += count
        if progress:
            el = time.time() - t0
            progress(start + count, n, done / el if el and done else 0.0)
    pd_pose_job.merge(SimpleNamespace(chunks=str(chunks), frames=n, out=str(out_csv)))
    return dict(device=used, batch_size=bs, model_cfg=str(cfg), snapshot=str(snapshot), frames=n,
                seconds=round(time.time() - t0, 1), tensorflow=tf.__version__, crop=crop,
                code="backbone/pd_pose_job.py (from run_dlc_tf_mj2.py)")

def choose_crop(video: str | Path, model_dir: str | Path, device: str = "auto", info: VideoInfo | None = None,
                size: tuple[int, int] = (400, 320)) -> dict:
    """Probe the video at full frame and pick an eye crop (see ``autocrop``)."""
    from .autocrop import crop_from_probe, probe_landmarks

    info = info or probe(video)
    cfg, snapshot = find_model(model_dir)
    _tensorflow(device)
    t0 = time.time()
    lm = probe_landmarks(video, cfg, snapshot, info.width, info.height, info.frame_count, info.container_fps or 1.0)
    out = crop_from_probe(lm, info.width, info.height, size=size)
    out["probe_seconds"] = round(time.time() - t0, 1)
    out["frame_size"] = (info.width, info.height)
    return out
