"""Validation of landmark annotations before training.

Input is a long table with one row per (image, landmark): image_id, landmark, x, y and,
when known, image_width, image_height, source_video, frame_index, image_exists.
Coordinates are pixels with the origin at the top-left corner of the image, x to the
right and y downwards (the DeepLabCut convention).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Issue:
    severity: str  # error | warning
    code: str
    message: str
    image_ids: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    ok: bool
    issues: list[Issue]
    stats: dict

    def to_dict(self) -> dict:
        return {"ok": self.ok, "issues": [i.__dict__ for i in self.issues], "stats": self.stats}


def _ids(series, limit=20):
    vals = sorted({str(v) for v in series})
    return vals[:limit]


def validate_annotations(
    df: pd.DataFrame,
    landmark_schema: list[str],
    min_images: int = 100,
    orientation_pairs: list[tuple[str, str, str]] | None = None,
) -> ValidationReport:
    """Check annotation consistency, identifiers, coordinate system and coverage.

    orientation_pairs: (landmark_a, landmark_b, axis) where a should be consistently on the
    same side of b along axis ('x' or 'y') in every image, e.g. ('dorsalpupil',
    'ventralpupil', 'y'). The expected side is learned from the majority, so mirrored
    cameras are fine as long as the whole set agrees.
    """

    issues: list[Issue] = []
    required = {"image_id", "landmark", "x", "y"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        return ValidationReport(False, [Issue("error", "missing_columns", f"Missing columns: {sorted(missing_cols)}")], {})

    d = df.copy()
    d["image_id"] = d["image_id"].astype(str)
    d["x"] = pd.to_numeric(d["x"], errors="coerce")
    d["y"] = pd.to_numeric(d["y"], errors="coerce")

    if d["image_id"].str.strip().eq("").any():
        issues.append(Issue("error", "empty_image_id", "Some rows have an empty image identifier."))

    unknown = sorted(set(d["landmark"]) - set(landmark_schema))
    if unknown:
        issues.append(Issue("error", "unknown_landmark", f"Landmarks not in the schema: {unknown}"))

    dup = d[d.duplicated(["image_id", "landmark"], keep=False)]
    if not dup.empty:
        issues.append(Issue("error", "duplicate_label", f"{dup['image_id'].nunique()} images have a landmark labelled twice.", _ids(dup["image_id"])))

    labelled = d.dropna(subset=["x", "y"])
    half = d[d["x"].isna() != d["y"].isna()]
    if not half.empty:
        issues.append(Issue("error", "half_coordinate", "Rows with x but no y (or the reverse).", _ids(half["image_id"])))

    if "image_exists" in d.columns:
        gone = d[~d["image_exists"].astype(bool)]
        if not gone.empty:
            issues.append(Issue("error", "missing_image", f"{gone['image_id'].nunique()} referenced images are missing.", _ids(gone["image_id"])))

    if {"image_width", "image_height"} <= set(d.columns):
        w = pd.to_numeric(d["image_width"], errors="coerce")
        h = pd.to_numeric(d["image_height"], errors="coerce")
        oob = labelled.index[(labelled["x"] < 0) | (labelled["y"] < 0) | (labelled["x"] >= w[labelled.index]) | (labelled["y"] >= h[labelled.index])]
        if len(oob):
            issues.append(Issue("error", "out_of_bounds", f"{len(oob)} points lie outside their image.", _ids(d.loc[oob, "image_id"])))
        if "source_video" in d.columns:
            sizes = d.groupby("source_video")[["image_width", "image_height"]].nunique()
            mixed = sizes[(sizes > 1).any(axis=1)]
            if not mixed.empty:
                issues.append(Issue("warning", "mixed_image_size", f"Videos with more than one image size: {list(mixed.index)[:10]}"))
    else:
        issues.append(Issue("warning", "no_image_size", "Image sizes not supplied; bounds were not checked."))

    if len(labelled) and labelled[["x", "y"]].abs().max().max() <= 1.0:
        issues.append(Issue("error", "normalised_coordinates", "All coordinates are within [0, 1]; they look normalised, but pixels are required."))

    images = d["image_id"].nunique()
    per_lm = labelled.groupby("landmark")["image_id"].nunique().reindex(landmark_schema, fill_value=0)
    coverage = (per_lm / images).round(4).to_dict() if images else {}
    low_cov = [lm for lm, c in coverage.items() if c < 0.5]
    if low_cov:
        issues.append(Issue("warning", "low_landmark_coverage", f"Landmarks labelled in fewer than half the images: {low_cov}"))

    complete = labelled.groupby("image_id")["landmark"].nunique()
    incomplete = complete[complete < len(landmark_schema)]
    if len(incomplete):
        issues.append(Issue("warning", "incomplete_images", f"{len(incomplete)} images do not have every landmark (allowed for occluded points).", _ids(incomplete.index)))

    if images < min_images:
        issues.append(Issue("warning", "below_target_count", f"{images} images labelled; the configured target is {min_images}."))

    for a, b, axis in orientation_pairs or []:
        wide = labelled.pivot_table(index="image_id", columns="landmark", values=axis, aggfunc="first")
        if a in wide and b in wide:
            diff = (wide[a] - wide[b]).dropna()
            if len(diff):
                majority = np.sign(diff).mode().iloc[0]
                odd = diff[np.sign(diff) != majority]
                if len(odd):
                    issues.append(Issue("warning", "inconsistent_orientation", f"{a} vs {b} along {axis} is reversed in {len(odd)} images (possible swapped labels).", _ids(odd.index)))

    videos = d["source_video"].nunique() if "source_video" in d.columns else None
    stats = {
        "images": int(images),
        "rows": int(len(d)),
        "labelled_points": int(len(labelled)),
        "landmark_coverage": coverage,
        "source_videos": int(videos) if videos is not None else None,
        "images_per_video": d.groupby("source_video")["image_id"].nunique().to_dict() if videos else None,
        "coordinate_system": "pixels, origin top-left, x right, y down",
    }
    ok = not any(i.severity == "error" for i in issues)
    return ValidationReport(ok, issues, stats)
