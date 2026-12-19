"""Remote pose-estimation job for Pupil Dynamics (runs on a MASSIVE node, CPU or GPU).

Generalised from sci3990/ProcessedData/daisuke_dataset_19_10_26/pupil_dlc/run_dlc_tf_mj2.py,
which produced the Claudius 2026-10-19 landmarks. Same inference DeepLabCut's
analyze_videos uses for the TensorFlow engine (setup_pose_prediction + getposeNP), but
frames come from an ffmpeg pipe, so any format ffmpeg decodes works (OpenCV can't read the
JPEG2000 .mj2 files).

    python pd_pose_job.py chunk --video video.mj2 --cfg pose_cfg.yaml --weights snapshot-440000 \
        --fps 40 --start 0 --frames 5000 --crop 560,100,400,320 --out chunks/chunk_00000.csv
    python pd_pose_job.py merge --chunks chunks --frames 71269 --out results/landmarks.csv

Output columns: frame, <landmark>_x, <landmark>_y, <landmark>_likelihood (full-frame pixels).
"""
import argparse
import glob
import json
import os
import platform
import subprocess
import time

import numpy as np
import pandas as pd


def chunk(a):
    import tensorflow as tf
    from deeplabcut.pose_estimation_tensorflow.config import load_config
    from deeplabcut.pose_estimation_tensorflow.core import predict

    print("TF", tf.__version__, "GPUs:", tf.config.list_physical_devices("GPU"), flush=True)
    cfg = load_config(a.cfg)
    cfg["init_weights"] = a.weights
    cfg["batch_size"] = a.batch
    sess, inputs, outputs = predict.setup_pose_prediction(cfg)
    names = list(cfg["all_joints_names"])

    if a.crop == "none":
        x0 = y0 = 0
        w, h = a.width, a.height
        vf = None
    else:
        x0, y0, w, h = (int(v) for v in a.crop.split(","))
        vf = f"crop={w}:{h}:{x0}:{y0}"
    cmd = ["ffmpeg", "-v", "error"]
    if a.start:
        # Seek in the container's own timebase (its header fps, not the camera rate).
        # Exact for intra-only codecs (MJPEG, JPEG2000), where every frame is a keyframe.
        cmd += ["-ss", f"{a.start / a.fps:.6f}"]
    cmd += ["-i", a.video]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-fps_mode", "passthrough", "-frames:v", str(a.frames), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 64)

    batch = np.empty((a.batch, h, w, 3), np.uint8)
    rows, bi, n, t0 = [], 0, 0, time.perf_counter()
    while True:
        raw = proc.stdout.read(w * h)
        if len(raw) < w * h:
            break
        batch[bi] = np.frombuffer(raw, np.uint8).reshape(h, w)[..., None]  # grey -> 3 channels by broadcast
        bi += 1
        n += 1
        if bi == a.batch:
            rows.append(predict.getposeNP(batch, cfg, sess, inputs, outputs))
            bi = 0
            if n % (a.batch * 32) == 0:
                print(f"{n} frames  {n / (time.perf_counter() - t0):.1f} fps", flush=True)
    if bi:
        rows.append(predict.getposeNP(batch, cfg, sess, inputs, outputs)[:bi])
    if proc.wait() != 0 or n != a.frames:
        raise SystemExit(f"ffmpeg delivered {n} of {a.frames} frames (exit {proc.returncode})")
    P = np.concatenate(rows).reshape(n, len(names), 3)
    P[:, :, 0] += x0
    P[:, :, 1] += y0
    df = pd.DataFrame(P.reshape(n, -1), columns=[f"{b}_{c}" for b in names for c in ("x", "y", "likelihood")])
    df.insert(0, "frame", np.arange(a.start, a.start + n))
    tmp = a.out + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, a.out)  # only a complete chunk gets its final name
    print(f"done {n} frames in {time.perf_counter() - t0:.1f}s", flush=True)


def merge(a):
    files = sorted(glob.glob(os.path.join(a.chunks, "chunk_*.csv")))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if len(d) != a.frames or not (d["frame"].diff().dropna() == 1).all() or d["frame"].iloc[0] != 0:
        raise SystemExit(f"merge check failed: {len(d)} rows from {len(files)} chunks, expected frames 0..{a.frames - 1}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    d.to_csv(a.out, index=False)
    versions = {"python": platform.python_version(), "node": platform.node(), "chunks": len(files), "frames": len(d)}
    for mod in ("tensorflow", "deeplabcut", "numpy", "pandas"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception as e:  # pragma: no cover
            versions[mod] = f"unavailable: {e}"
    with open(os.path.join(os.path.dirname(a.out) or ".", "pose_job.json"), "w") as f:
        json.dump(versions, f, indent=1)
    print("merged", len(d), "frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunk")
    c.add_argument("--video", required=True)
    c.add_argument("--cfg", required=True)
    c.add_argument("--weights", required=True, help="checkpoint prefix, e.g. snapshot-440000")
    c.add_argument("--fps", type=float, required=True, help="container fps (seek timebase)")
    c.add_argument("--width", type=int, default=0)
    c.add_argument("--height", type=int, default=0)
    c.add_argument("--crop", default="none")
    c.add_argument("--start", type=int, required=True)
    c.add_argument("--frames", type=int, required=True)
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--chunks", required=True)
    m.add_argument("--frames", type=int, required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    chunk(a) if a.cmd == "chunk" else merge(a)


if __name__ == "__main__":
    main()
