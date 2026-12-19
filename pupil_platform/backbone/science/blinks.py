"""Blink detection: offline (whole-recording) and live (causal state machine).

Neither the legacy scripts nor this repository contain a validated blink detector. The
defaults below are starting points to be tuned against manually scored blinks; every
output says which signal it came from so a tracking-loss interval is never reported as a
confirmed blink.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from .movement import boolean_runs


@dataclass(frozen=True)
class BlinkSettings:
    closed_fraction: float = 0.35  # openness below this fraction of the open baseline = closed
    closing_fraction: float = 0.75  # below this = eyelid closing (live onset)
    reopen_fraction: float = 0.75  # back above this = reopened
    min_duration_s: float = 0.05
    max_duration_s: float = 2.0
    merge_gap_s: float = 0.05
    min_eyelid_confidence: float = 0.6
    baseline_window_s: float = 30.0
    unvalidated: bool = True  # stays True until thresholds are checked against scored blinks


def openness_baseline(openness: pd.Series, timestamps: np.ndarray, window_s: float) -> pd.Series:
    """Centred rolling median of openness (offline). Uses timestamps for the window width."""

    dt = float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 1.0
    window = max(3, int(round(window_s / dt)) | 1)
    return openness.rolling(window, center=True, min_periods=max(3, window // 10)).median()


def detect_blinks_offline(timestamps, openness, eyelid_confidence=None, settings: BlinkSettings | None = None) -> pd.DataFrame:
    """Blink intervals from normalised eyelid opening.

    Returns one row per blink: onset_s, reopen_s, duration_s, frame_start, frame_end,
    min_relative_openness, source='eyelid_landmarks', confirmed=False while unvalidated.
    """

    s = settings or BlinkSettings()
    ts = np.asarray(timestamps, dtype=np.float64)
    op = pd.Series(np.asarray(openness, dtype=np.float64))
    baseline = openness_baseline(op, ts, s.baseline_window_s)
    rel = op / baseline
    closed = (rel < s.closed_fraction).to_numpy()
    conf = np.asarray(eyelid_confidence, dtype=np.float64) if eyelid_confidence is not None else np.ones(len(ts))
    # Eyelid points are often low-confidence while the lid is shut, so low-confidence
    # frames only bridge closures (via merge_gap_s); they never start one on their own.
    runs = _merge_runs(boolean_runs(closed), ts, s.merge_gap_s)
    rows = []
    for a, b in runs:
        duration = ts[b] - ts[a] + (ts[1] - ts[0] if len(ts) > 1 else 0)
        if not (s.min_duration_s <= duration <= s.max_duration_s):
            continue
        rows.append(
            {
                "onset_s": float(ts[a]),
                "reopen_s": float(ts[b]),
                "duration_s": float(duration),
                "frame_start": int(a),
                "frame_end": int(b),
                "min_relative_openness": float(np.nanmin(rel.iloc[a : b + 1])),
                "mean_eyelid_confidence": float(np.nanmean(conf[a : b + 1])),
                "source": "eyelid_landmarks",
                "confirmed": not s.unvalidated,
            }
        )
    return pd.DataFrame(rows, columns=["onset_s", "reopen_s", "duration_s", "frame_start", "frame_end", "min_relative_openness", "mean_eyelid_confidence", "source", "confirmed"])


def tracking_loss_intervals(timestamps, usable_mask, min_frames: int = 3) -> pd.DataFrame:
    """Runs of unusable pupil coordinates.

    For pose tables with only a pupil centre (the legacy Excel), these are blink
    *candidates* at best: tracking also fails for other reasons. They are labelled
    'tracking_loss' and never confirmed.
    """

    ts = np.asarray(timestamps, dtype=np.float64)
    lost = ~np.asarray(usable_mask, dtype=bool)
    rows = []
    for a, b in boolean_runs(lost):
        if b - a + 1 < min_frames:
            continue
        rows.append({"onset_s": float(ts[a]), "reopen_s": float(ts[b]), "duration_s": float(ts[b] - ts[a]), "frame_start": a, "frame_end": b, "source": "tracking_loss", "confirmed": False})
    return pd.DataFrame(rows, columns=["onset_s", "reopen_s", "duration_s", "frame_start", "frame_end", "source", "confirmed"])


def _merge_runs(runs, ts, merge_gap_s):
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and ts[a] - ts[merged[-1][1]] <= merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


class EyeState(str, Enum):
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    REOPENING = "reopening"
    UNKNOWN = "unknown"


@dataclass
class BlinkStatus:
    t: float
    state: EyeState
    relative_openness: float
    confidence: float
    blink_onset_s: float | None
    closure_duration_s: float | None
    last_reopen_s: float | None
    time_since_reopen_s: float | None
    flags: list[str] = field(default_factory=list)


class LiveBlinkStateMachine:
    """Causal blink tracker: uses only the current and past samples.

    The open baseline is an exponential moving average updated only while the eye is
    OPEN, so closures do not drag the baseline down.
    """

    def __init__(self, settings: BlinkSettings | None = None, baseline_tau_s: float = 10.0):
        self.s = settings or BlinkSettings()
        self.tau = baseline_tau_s
        self.baseline: float | None = None
        self.state = EyeState.UNKNOWN
        self.onset: float | None = None
        self.last_reopen: float | None = None
        self.last_t: float | None = None

    def update(self, t: float, openness: float, confidence: float) -> BlinkStatus:
        flags: list[str] = []
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t

        if not np.isfinite(openness) or confidence < self.s.min_eyelid_confidence:
            flags.append("low_eyelid_confidence")
            # Keep the current state: a low-confidence frame inside a closure is expected.
            rel = float("nan")
            return self._status(t, rel, confidence, flags)

        if self.baseline is None:
            self.baseline = openness
            self.state = EyeState.OPEN
        rel = openness / self.baseline if self.baseline > 0 else float("nan")

        st = self.state
        if st in (EyeState.OPEN, EyeState.UNKNOWN):
            if rel < self.s.closing_fraction:
                self.state = EyeState.CLOSING
                self.onset = t
            else:
                self.state = EyeState.OPEN
        elif st == EyeState.CLOSING:
            if rel < self.s.closed_fraction:
                self.state = EyeState.CLOSED
            elif rel >= self.s.reopen_fraction:
                self.state = EyeState.OPEN
                self.onset = None
                flags.append("partial_closure")
        elif st == EyeState.CLOSED:
            if rel >= self.s.closed_fraction:
                self.state = EyeState.REOPENING
        elif st == EyeState.REOPENING:
            if rel >= self.s.reopen_fraction:
                self.state = EyeState.OPEN
                self.last_reopen = t
                if self.onset is not None and t - self.onset > self.s.max_duration_s:
                    flags.append("closure_longer_than_blink")
                self.onset = None
            elif rel < self.s.closed_fraction:
                self.state = EyeState.CLOSED

        if self.state == EyeState.OPEN and dt > 0:
            alpha = 1.0 - np.exp(-dt / self.tau)
            self.baseline += alpha * (openness - self.baseline)
        if self.s.unvalidated:
            flags.append("unvalidated_thresholds")
        return self._status(t, rel, confidence, flags)

    def _status(self, t, rel, confidence, flags) -> BlinkStatus:
        closure = t - self.onset if self.onset is not None else None
        since = t - self.last_reopen if self.last_reopen is not None and self.state == EyeState.OPEN else None
        return BlinkStatus(t, self.state, rel, confidence, self.onset, closure, self.last_reopen, since, flags)
