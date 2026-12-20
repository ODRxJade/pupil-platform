"""Platform settings, with the defaults of the existing SCI3990 pipeline.

The kinematics/geometry values are passed to the backbone's own settings
(``pipeline.backbone_settings``).

Every value here is written into the run's ``manifest.json`` and the Excel
``settings`` sheet, so a result can always be traced back to the settings
that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


EYES = ("left", "right")


@dataclass
class AnalysisSettings:
    # --- landmarks / geometry -------------------------------------------
    pcutoff: float = 0.6
    """Landmarks with DLC likelihood below this are treated as missing."""

    diameter_method: str = "lab_vertical"
    """Which diameter the trial analysis uses.
    ``lab_vertical``: ventral − dorsal pupil height, 5-frame median filtered,
    NaN during blinks (the lab ``measure_pupil.py`` definition).
    ``mean_axes``: mean of the horizontal and vertical pupil spans."""

    median_filter_frames: int = 5

    # --- video preview (viewer + Facemap) ---------------------------------
    make_preview: bool = True
    """Write a browser-playable H.264 copy of each eye video (frame i = original frame i)."""
    preview_max_width: int = 960

    # --- kinematics of the pupil centre ----------------------------------
    max_interpolation_gap: int = 2
    sg_window: int = 5
    sg_polyorder: int = 2
    threshold_sd: float = 5.0
    """Fast-movement candidate threshold = mean + k·SD of speed (whole recording)."""

    # --- time base -------------------------------------------------------
    fps_fallback: float | None = None
    """Used only when no timestamps are available (no MAT file)."""

    # --- trials / stimulus alignment -------------------------------------
    baseline_s: float = 1.0
    """Baseline window before each stimulus onset."""
    post_s: float = 2.0
    """How far past stimulus offset the trial-aligned traces extend."""
    response_start_s: float = 0.0
    response_end_s: float | None = None
    """Response window relative to onset; ``None`` means stimulus offset."""
    min_valid_fraction: float = 0.8
    """Trials with less valid diameter than this in baseline+response are excluded from stats."""

    # --- statistics ------------------------------------------------------
    n_bootstrap: int = 5000
    random_seed: int = 0

    # --- inference (DeepLabCut) ------------------------------------------
    device: str = "auto"
    """``auto`` (GPU if TensorFlow sees one), ``gpu`` (fail if none) or ``cpu``."""
    batch_size: int = 0
    """0 = 8 on GPU (fits 8 GB cards even at full frame), 16 on CPU."""
    crop: tuple[int, int, int, int] | None = None
    """Optional (x, y, width, height) eye crop applied before inference.
    Coordinates are always written in full-frame pixels."""
    auto_crop: bool = True
    """When no crop is set for an eye, find the eye with a short full-frame probe and crop to it."""

    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "AnalysisSettings":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in d.items() if k in known}
        if kwargs.get("crop") is not None:
            kwargs["crop"] = tuple(int(v) for v in kwargs["crop"])
        s = cls(**kwargs)
        s.validate()
        return s

    def validate(self) -> None:
        if not 0 <= self.pcutoff <= 1:
            raise ValueError("pcutoff must be between 0 and 1")
        if self.diameter_method not in ("lab_vertical", "mean_axes"):
            raise ValueError("diameter_method must be 'lab_vertical' or 'mean_axes'")
        if self.sg_window % 2 == 0 or self.sg_window <= self.sg_polyorder:
            raise ValueError("sg_window must be odd and larger than sg_polyorder")
        if self.median_filter_frames < 1:
            raise ValueError("median_filter_frames must be >= 1")
        if self.device not in ("auto", "gpu", "cpu"):
            raise ValueError("device must be auto, gpu or cpu")
        if self.baseline_s <= 0:
            raise ValueError("baseline_s must be > 0")
