"""Causal (real-time) filters for live metrics.

The offline Savitzky-Golay derivative uses samples on both sides of each frame, so it
cannot run live. Live metrics use an exponential smoother on position, a backward
difference over the *actual* timestamps, and explicit quality flags for every sample.
Live values are therefore not numerically identical to offline values; compare them only
with that in mind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CausalSettings:
    position_tau_s: float = 0.02  # smoothing time constant; 0 disables smoothing
    max_gap_s: float = 0.1  # longer gaps reset the filter
    velocity_threshold_px_s: float | None = None  # fast-movement candidate threshold (live)
    min_confidence: float = 0.6


@dataclass
class CausalSample:
    t: float
    x: float
    y: float
    vx: float
    vy: float
    speed: float
    flags: list[str] = field(default_factory=list)
    fast_movement_candidate: bool = False


class CausalPupilFilter:
    """Exponential position smoother + backward-difference velocity, using timestamps."""

    def __init__(self, settings: CausalSettings | None = None):
        self.s = settings or CausalSettings()
        self._t: float | None = None
        self._x: float | None = None
        self._y: float | None = None

    def reset(self):
        self._t = self._x = self._y = None

    def update(self, t: float, x: float, y: float, confidence: float = 1.0) -> CausalSample:
        flags: list[str] = []
        nan = float("nan")
        if not (math.isfinite(x) and math.isfinite(y)) or confidence < self.s.min_confidence:
            flags.append("low_confidence" if math.isfinite(x) else "missing")
            return CausalSample(t, nan, nan, nan, nan, nan, flags)

        if self._t is None:
            self._t, self._x, self._y = t, x, y
            flags.append("filter_start")
            return CausalSample(t, x, y, nan, nan, nan, flags)

        dt = t - self._t
        if dt <= 0:
            flags.append("non_monotonic_timestamp")
            return CausalSample(t, self._x, self._y, nan, nan, nan, flags)
        if dt > self.s.max_gap_s:
            flags.append("gap_reset")
            self._t, self._x, self._y = t, x, y
            return CausalSample(t, x, y, nan, nan, nan, flags)

        alpha = 1.0 if self.s.position_tau_s <= 0 else 1.0 - math.exp(-dt / self.s.position_tau_s)
        sx = self._x + alpha * (x - self._x)
        sy = self._y + alpha * (y - self._y)
        vx, vy = (sx - self._x) / dt, (sy - self._y) / dt
        speed = math.hypot(vx, vy)
        self._t, self._x, self._y = t, sx, sy
        fast = self.s.velocity_threshold_px_s is not None and speed > self.s.velocity_threshold_px_s
        return CausalSample(t, sx, sy, vx, vy, speed, flags, fast)


class CausalScalarSmoother:
    """Exponential smoother for a scalar (e.g. pupil diameter) with gap reset."""

    def __init__(self, tau_s: float = 0.05, max_gap_s: float = 0.1):
        self.tau, self.max_gap = tau_s, max_gap_s
        self._t: float | None = None
        self._v: float | None = None

    def update(self, t: float, value: float) -> float:
        if not math.isfinite(value):
            return float("nan")
        if self._t is None or t - self._t > self.max_gap or t <= self._t:
            self._t, self._v = t, value
            return value
        alpha = 1.0 - math.exp(-(t - self._t) / self.tau) if self.tau > 0 else 1.0
        self._v += alpha * (value - self._v)
        self._t = t
        return self._v
