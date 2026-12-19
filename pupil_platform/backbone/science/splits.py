"""Reproducible train/test splits that keep near-identical frames on one side.

Consecutive video frames are almost the same image, so a random per-frame split leaks
test information into training and makes held-out error look better than it is. Images
are first joined into groups — frames from the same video closer than `min_gap_frames`,
and (optionally) images whose perceptual hashes are within `max_hash_distance` bits —
and whole groups are assigned to a split with a seeded shuffle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitSettings:
    test_fraction: float = 0.2
    seed: int = 42
    min_gap_frames: int = 30  # frames closer than this in one video share a group
    max_hash_distance: int | None = None  # opt-in: link near-identical images (same video only)
    strategy: str = "grouped"  # grouped | by_video


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def average_hash(gray: np.ndarray, size: int = 16) -> int:
    """size*size-bit average hash of a 2-D grayscale image (no extra dependencies)."""

    h, w = gray.shape
    ys = np.linspace(0, h, size + 1).astype(int)
    xs = np.linspace(0, w, size + 1).astype(int)
    blocks = np.array([[gray[ys[i] : ys[i + 1], xs[j] : xs[j + 1]].mean() for j in range(size)] for i in range(size)])
    bits = (blocks > blocks.mean()).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def leakage_groups(images: pd.DataFrame, settings: SplitSettings, hashes: dict[str, int] | None = None) -> pd.Series:
    """Group id per image. images needs image_id, source_video, frame_index."""

    ids = images["image_id"].astype(str).tolist()
    pos = {i: k for k, i in enumerate(ids)}
    uf = _UnionFind(len(ids))
    for _, g in images.sort_values(["source_video", "frame_index"]).groupby("source_video"):
        frames = g["frame_index"].to_numpy()
        gid = g["image_id"].astype(str).tolist()
        for k in range(1, len(gid)):
            if frames[k] - frames[k - 1] < settings.min_gap_frames:
                uf.union(pos[gid[k]], pos[gid[k - 1]])
    if hashes and settings.max_hash_distance is not None:
        # Only within one video: eye-camera frames from different recordings can hash alike
        # without being the same moment, and linking them would merge everything.
        for _, g in images.groupby("source_video"):
            keys = [i for i in g["image_id"].astype(str) if i in hashes]
            for a in range(len(keys)):
                for b in range(a + 1, len(keys)):
                    if bin(hashes[keys[a]] ^ hashes[keys[b]]).count("1") <= settings.max_hash_distance:
                        uf.union(pos[keys[a]], pos[keys[b]])
    return pd.Series([uf.find(pos[i]) for i in ids], index=ids, name="group")


def make_split(images: pd.DataFrame, settings: SplitSettings | None = None, hashes: dict[str, int] | None = None) -> pd.DataFrame:
    """Return image_id, group, split ('train'|'test'). Deterministic for a given seed and input."""

    s = settings or SplitSettings()
    if not 0 < s.test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    images = images.copy()
    images["image_id"] = images["image_id"].astype(str)
    images = images.drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
    if s.strategy == "by_video":
        groups = pd.Series(pd.factorize(images["source_video"], sort=True)[0], index=images["image_id"], name="group")
    else:
        groups = leakage_groups(images, s, hashes)

    sizes = groups.value_counts().sort_index()
    rng = np.random.default_rng(s.seed)
    order = rng.permutation(sizes.index.to_numpy())
    target = s.test_fraction * len(images)
    test_groups, n_test = set(), 0
    for g in order:
        if n_test >= target:
            break
        # Skip a group that would overshoot by more than it helps, unless the test set is empty.
        if n_test and n_test + sizes[g] - target > target - n_test:
            continue
        test_groups.add(g)
        n_test += sizes[g]
    out = pd.DataFrame({"image_id": groups.index, "group": groups.to_numpy()})
    out["split"] = np.where(out["group"].isin(test_groups), "test", "train")
    n_train, n_test = int((out["split"] == "train").sum()), int((out["split"] == "test").sum())
    if n_train == 0 or n_test == 0:
        raise ValueError(
            f"Split is unusable: {n_train} train / {n_test} test images. The {len(images)} images formed only "
            f"{len(sizes)} leakage groups (largest {int(sizes.max())} images); label frames further apart, "
            "add videos, or reduce min_gap_frames."
        )
    return out


def check_no_leakage(split: pd.DataFrame) -> bool:
    return bool((split.groupby("group")["split"].nunique() == 1).all())
