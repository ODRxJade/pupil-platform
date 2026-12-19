"""Fast-movement candidate detection (velocity-threshold, I-VT style).

The threshold rule (scipy `norm.fit` mean + k SD, k = 5) and event counting
(False->True transitions) are carried over from the legacy scripts. Samples above the
threshold are *candidates*: no validated saccade method exists for this preparation, so
nothing here is labelled a saccade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

CANDIDATE_LABEL = "fast_movement_candidate"


@dataclass(frozen=True)
class GaussianThreshold:
    mean: float
    sd: float
    k: float
    threshold: float
    n: int
    unit: str = "px/s"


def gaussian_sd_threshold(values, k: float = 5.0, unit: str = "px/s") -> GaussianThreshold:
    """Fit a normal distribution (MLE, population SD) and return mean + k*SD.

    Raises if there are no finite values or the SD is zero, as the legacy recording-wide
    threshold did.
    """

    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("No valid Savitzky-Golay velocity values were produced.")
    mean, sd = norm.fit(finite)
    if sd <= 0:
        raise ValueError("The velocity standard deviation is zero. A threshold cannot be calculated.")
    return GaussianThreshold(float(mean), float(sd), k, float(mean + k * sd), int(finite.size), unit)


def local_gaussian_threshold(values, k: float = 5.0) -> tuple[float, float, float]:
    """Per-group variant used for trial and pooled-stimulus fits.

    Returns (mean, sd, threshold); NaNs when there is no finite value, and the mean itself
    when the SD is zero — exactly as `save_gaussian_plot` in the legacy scripts.
    """

    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean, sd = norm.fit(finite)
    threshold = mean + k * sd if sd > 0 else mean
    return float(mean), float(sd), float(threshold)


def above_threshold(values, threshold: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.isfinite(values) & (values > threshold)


def count_boolean_events(boolean_values) -> int:
    """Count False-to-True transitions in a Boolean sequence."""

    values = np.asarray(boolean_values, dtype=bool)
    if values.size == 0:
        return 0
    return int(values[0]) + int(np.sum(values[1:] & ~values[:-1]))


def boolean_runs(boolean_values) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of every True run."""

    values = np.asarray(boolean_values, dtype=bool)
    if values.size == 0:
        return []
    padded = np.concatenate([[False], values, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(s), int(e) - 1) for s, e in zip(edges[::2], edges[1::2])]
