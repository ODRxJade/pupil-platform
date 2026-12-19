"""SYNTHETIC data for development, demos and tests. Nothing here is real data.

Generates eye-camera sessions with a known ground truth (pupil centre, diameter, blinks,
fast movements, stimulus timing) in the Schroeder Lab 9-landmark schema, small annotated
image sets, and rendered eye frames for the demo camera.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .science.geometry import REFERENCE_LANDMARKS

SYNTHETIC_TAG = "SYNTHETIC"
_GRIDS: dict = {}


@dataclass
class SyntheticSession:
    pose: pd.DataFrame  # wide landmark table, one row per frame
    timestamps: np.ndarray
    stimuli: pd.DataFrame  # onset_s, offset_s, stimulus_id
    truth: pd.DataFrame  # per-frame truth: cx, cy, diameter, openness, blink, fast
    truth_events: pd.DataFrame
    width: int
    height: int


def _landmarks_for(cx, cy, r, openness, eye_cx, eye_cy, eye_w=60.0):
    """Pupil points on the circle; eyelid points on an ellipse whose height = openness * width."""
    lid_h = openness * eye_w
    return {
        "nose": (eye_cx - 1.4 * eye_w, eye_cy + 0.6 * eye_w),
        "leftpupil": (cx - r, cy),
        "dorsalpupil": (cx, cy - r),
        "rightpupil": (cx + r, cy),
        "ventralpupil": (cx, cy + r),
        "lefteyelid": (eye_cx - eye_w, eye_cy),
        "dorsaleyelid": (eye_cx, eye_cy - lid_h / 2),
        "righteyelid": (eye_cx + eye_w, eye_cy),
        "ventraleyelid": (eye_cx, eye_cy + lid_h / 2),
    }


def make_session(seed: int = 0, duration_s: float = 120.0, rate_hz: float = 60.0, n_stimuli: int = 4, repeats: int = 3, stim_s: float = 2.0, width: int = 320, height: int = 256) -> SyntheticSession:
    rng = np.random.default_rng(seed)
    n = int(duration_s * rate_hz)
    dt = 1.0 / rate_hz
    ts = 1.0 + np.arange(n) * dt + rng.normal(0, dt * 0.02, n)  # small jitter, monotonic
    ts = np.maximum.accumulate(ts)

    eye_cx, eye_cy = width / 2, height / 2
    cx = eye_cx + np.cumsum(rng.normal(0, 0.05, n))
    cy = eye_cy + np.cumsum(rng.normal(0, 0.05, n))
    fast = np.zeros(n, bool)
    for start in rng.choice(np.arange(60, n - 60), size=max(1, int(duration_s / 15)), replace=False):
        dx, dy = rng.normal(0, 8, 2)
        ramp = np.clip((np.arange(n) - start) / 4.0, 0, 1)  # 4-frame jump
        cx += dx * ramp
        cy += dy * ramp
        fast[start : start + 4] = True
    cx = np.clip(cx, eye_cx - 25, eye_cx + 25)
    cy = np.clip(cy, eye_cy - 15, eye_cy + 15)

    # Stimuli: blocks of light raise pupil constriction (smaller diameter) after onset.
    order = np.tile(np.arange(1, n_stimuli + 1), repeats)
    rng.shuffle(order)
    iti = (duration_s - 4) / len(order)
    onsets = 2.0 + np.arange(len(order)) * iti + rng.uniform(0, 0.5, len(order))
    offsets = onsets + stim_s
    diameter = np.full(n, 22.0) + np.cumsum(rng.normal(0, 0.02, n))
    for on, sid in zip(onsets, order):
        k = (ts >= on) & (ts < on + stim_s + 1.0)
        diameter[k] -= 1.5 * sid * (1 - np.exp(-(ts[k] - on) / 0.3))
    diameter = np.clip(diameter, 8, 30)

    openness = np.full(n, 0.6)
    blink = np.zeros(n, bool)
    for start in rng.choice(np.arange(30, n - 30), size=max(1, int(duration_s / 12)), replace=False):
        length = int(rng.uniform(0.12, 0.3) * rate_hz)
        prof = np.sin(np.linspace(0, np.pi, length)) ** 2
        openness[start : start + length] = np.minimum(openness[start : start + length], 0.6 * (1 - 0.95 * prof))
        blink[start : start + length] = prof > 0.6

    rows = {}
    for lm in REFERENCE_LANDMARKS:
        rows[f"{lm}_x"], rows[f"{lm}_y"], rows[f"{lm}_likelihood"] = (np.empty(n) for _ in range(3))
    for i in range(n):
        pts = _landmarks_for(cx[i], cy[i], diameter[i] / 2, openness[i], eye_cx, eye_cy)
        for lm, (x, y) in pts.items():
            hidden = blink[i] and (lm.endswith("pupil"))
            rows[f"{lm}_x"][i] = x + rng.normal(0, 0.3)
            rows[f"{lm}_y"][i] = y + rng.normal(0, 0.3)
            rows[f"{lm}_likelihood"][i] = rng.uniform(0.0, 0.3) if hidden else rng.uniform(0.85, 1.0)
    pose = pd.DataFrame(rows)

    stimuli = pd.DataFrame({"onset_s": onsets, "offset_s": offsets, "stimulus_id": order})
    truth = pd.DataFrame({"t_s": ts, "cx": cx, "cy": cy, "diameter_px": diameter, "openness": openness, "blink": blink, "fast": fast})
    ev = []
    for kind, mask in (("blink", blink), ("fast_movement", fast)):
        padded = np.concatenate([[False], mask, [False]])
        e = np.flatnonzero(np.diff(padded.astype(int)))
        for a, b in zip(e[::2], e[1::2] - 1):
            ev.append({"kind": kind, "frame_start": int(a), "frame_end": int(b), "t_start_s": float(ts[a]), "t_end_s": float(ts[b])})
    return SyntheticSession(pose, ts, stimuli, truth, pd.DataFrame(ev), width, height)


def render_eye(width: int, height: int, landmarks: dict, rng=None) -> np.ndarray:
    """Grayscale uint8 eye image: skin, sclera ellipse bounded by the lids, dark pupil."""
    rng = rng or np.random.default_rng()
    if (height, width) not in _GRIDS:
        _GRIDS[(height, width)] = np.mgrid[0:height, 0:width].astype(np.float32)
    yy, xx = _GRIDS[(height, width)]
    img = np.full((height, width), 90, np.float32)
    lx, ly = landmarks["lefteyelid"][:2]
    rx, _ = landmarks["righteyelid"][:2]
    _, dy = landmarks["dorsaleyelid"][:2]
    _, vy = landmarks["ventraleyelid"][:2]
    ecx, ecy = (lx + rx) / 2, (dy + vy) / 2
    a, b = max(1.0, (rx - lx) / 2), max(0.5, (vy - dy) / 2)
    eye = ((xx - ecx) / a) ** 2 + ((yy - ecy) / b) ** 2 <= 1
    img[eye] = 200
    pcx, pcy = landmarks["leftpupil"][0] / 2 + landmarks["rightpupil"][0] / 2, landmarks["dorsalpupil"][1] / 2 + landmarks["ventralpupil"][1] / 2
    r = (landmarks["rightpupil"][0] - landmarks["leftpupil"][0]) / 2
    pupil = ((xx - pcx) ** 2 + (yy - pcy) ** 2 <= r**2) & eye
    img[pupil] = 25
    img += rng.integers(-7, 8, img.shape, dtype=np.int8)  # cheap sensor noise
    return np.clip(img, 0, 255).astype(np.uint8)


def make_annotation_set(n_images: int = 100, n_videos: int = 4, seed: int = 1, width: int = 160, height: int = 128) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Long-format labels (image_id, source_video, frame_index, landmark, x, y, image_width,
    image_height) and the rendered grayscale images keyed by image_id."""
    rng = np.random.default_rng(seed)
    rows, images = [], {}
    per_video = int(np.ceil(n_images / n_videos))
    for v in range(n_videos):
        frames = np.sort(rng.choice(np.arange(0, 20000), size=per_video, replace=False))
        for f in frames:
            if len(images) >= n_images:
                break
            image_id = f"labeled-data/synthetic_video_{v}/img{f:05d}.png"
            cx, cy = width / 2 + rng.normal(0, 10), height / 2 + rng.normal(0, 6)
            pts = _landmarks_for(cx, cy, rng.uniform(6, 14), rng.uniform(0.45, 0.7), width / 2, height / 2, eye_w=width * 0.3)
            images[image_id] = render_eye(width, height, pts, rng)
            for lm, (x, y) in pts.items():
                rows.append({"image_id": image_id, "source_video": f"synthetic_video_{v}", "frame_index": int(f), "landmark": lm, "x": float(x), "y": float(y), "image_width": width, "image_height": height})
    return pd.DataFrame(rows), images
