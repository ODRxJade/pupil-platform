"""Camera timestamps, sampling interval and stimulus-to-frame alignment.

`nearest_frame_indices` is carried over unchanged from
ProcessedData/daisuke_dataset_28_08_26/slow_eye_movements/velocity_goel_stim_avi60fps.py.
Everything else adds checks the original scripts did not make: the sampling interval
actually observed in the timestamps, gaps, and how far each event lands from the frame
it is mapped to.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Frame rate the legacy scripts fall back to when the video container reports none.
LEGACY_FALLBACK_FPS = 41.8


def nearest_frame_indices(eye_times, event_times):
    """Return indices of the eye timestamps nearest to each event time.

    Ties go to the earlier sample. Unchanged from the legacy scripts.
    """

    eye_times = np.asarray(eye_times, dtype=np.float64).ravel()
    event_times = np.asarray(event_times, dtype=np.float64).ravel()

    if eye_times.size == 0:
        raise ValueError("packed.expt.eyeTimes is empty.")

    if np.any(np.diff(eye_times) < 0):
        raise ValueError("packed.expt.eyeTimes must be in ascending order.")

    right = np.searchsorted(eye_times, event_times, side="left")
    right = np.clip(right, 0, len(eye_times) - 1)
    left = np.clip(right - 1, 0, len(eye_times) - 1)

    use_left = np.abs(event_times - eye_times[left]) <= np.abs(eye_times[right] - event_times)

    return np.where(use_left, left, right).astype(int)


@dataclass
class TimestampReport:
    """What the timestamps say about acquisition, in seconds and Hz."""

    n_samples: int
    first_s: float
    last_s: float
    median_dt_s: float
    min_dt_s: float
    max_dt_s: float
    estimated_rate_hz: float
    gap_indices: list[int] = field(default_factory=list)
    non_monotonic_indices: list[int] = field(default_factory=list)
    duplicate_indices: list[int] = field(default_factory=list)

    @property
    def is_monotonic(self) -> bool:
        return not self.non_monotonic_indices


def inspect_timestamps(timestamps, gap_factor: float = 1.5) -> TimestampReport:
    """Summarise a timestamp vector. A gap is an interval longer than gap_factor x median."""

    ts = np.asarray(timestamps, dtype=np.float64).ravel()
    if ts.size < 2:
        raise ValueError("At least two timestamps are needed to estimate a sampling interval.")
    if not np.all(np.isfinite(ts)):
        raise ValueError("Timestamps contain NaN or infinite values.")

    dt = np.diff(ts)
    positive = dt[dt > 0]
    median_dt = float(np.median(positive)) if positive.size else float("nan")

    return TimestampReport(
        n_samples=int(ts.size),
        first_s=float(ts[0]),
        last_s=float(ts[-1]),
        median_dt_s=median_dt,
        min_dt_s=float(dt.min()),
        max_dt_s=float(dt.max()),
        estimated_rate_hz=1.0 / median_dt if median_dt > 0 else float("nan"),
        gap_indices=[int(i) for i in np.where(dt > gap_factor * median_dt)[0]],
        non_monotonic_indices=[int(i) for i in np.where(dt < 0)[0]],
        duplicate_indices=[int(i) for i in np.where(dt == 0)[0]],
    )


def resolve_dt(mode: str, timestamps=None, container_fps: float | None = None) -> tuple[float, str]:
    """Pick the sample interval used for derivatives.

    mode="timestamps": median interval of the camera timestamps (default for new analyses).
    mode="container_fps": the legacy behaviour, 1 / video container FPS, falling back to
    41.8 FPS when the container reports none. Reproduces the existing CSV outputs.
    """

    if mode == "timestamps":
        if timestamps is None:
            raise ValueError("dt mode 'timestamps' needs camera timestamps.")
        report = inspect_timestamps(timestamps)
        return report.median_dt_s, f"median camera timestamp interval ({report.estimated_rate_hz:.3f} Hz)"
    if mode == "container_fps":
        fps = container_fps if container_fps and container_fps > 0 else LEGACY_FALLBACK_FPS
        return 1.0 / fps, f"video container FPS {fps:g} (legacy behaviour)"
    raise ValueError(f"Unknown dt mode: {mode!r}")


@dataclass
class EventAlignment:
    trial_number: int
    stimulus_id: object
    onset_s: float
    offset_s: float
    onset_frame: int
    offset_frame: int
    onset_error_s: float
    offset_error_s: float
    flags: list[str] = field(default_factory=list)


@dataclass
class AlignmentResult:
    trials: list[EventAlignment]
    timestamp_report: TimestampReport
    frame_count_timestamps: int
    frame_count_video: int | None
    frame_count_pose: int | None
    warnings: list[str] = field(default_factory=list)

    @property
    def max_abs_error_s(self) -> float:
        errors = [abs(e) for t in self.trials for e in (t.onset_error_s, t.offset_error_s)]
        return max(errors) if errors else 0.0


def align_stimuli(
    eye_times,
    onsets,
    offsets,
    stimulus_ids,
    frame_count_video: int | None = None,
    frame_count_pose: int | None = None,
    max_error_frames: float = 0.5,
) -> AlignmentResult:
    """Map stimulus onset/offset times to camera frames and record every alignment error.

    The mapping itself is the legacy nearest-sample rule. On top of it each trial gets the
    signed error (frame timestamp - event time) and flags when the event lies outside the
    recording or further than max_error_frames sampling intervals from its frame.
    """

    eye_times = np.asarray(eye_times, dtype=np.float64).ravel()
    onsets = np.asarray(onsets, dtype=np.float64).ravel()
    offsets = np.asarray(offsets, dtype=np.float64).ravel()
    stimulus_ids = np.asarray(stimulus_ids).ravel()

    if not (len(onsets) == len(offsets) == len(stimulus_ids)):
        raise ValueError("Stimulus onset, offset and sequence arrays have different lengths.")

    report = inspect_timestamps(eye_times)
    onset_idx = nearest_frame_indices(eye_times, onsets)
    offset_idx = nearest_frame_indices(eye_times, offsets)
    tolerance = max_error_frames * report.median_dt_s

    trials = []
    for i in range(len(onsets)):
        flags = []
        onset_err = float(eye_times[onset_idx[i]] - onsets[i])
        offset_err = float(eye_times[offset_idx[i]] - offsets[i])
        if offsets[i] < onsets[i]:
            flags.append("offset_before_onset")
        if onsets[i] < eye_times[0] - tolerance or offsets[i] > eye_times[-1] + tolerance:
            flags.append("outside_recording")
        if abs(onset_err) > tolerance:
            flags.append("onset_error_exceeds_tolerance")
        if abs(offset_err) > tolerance:
            flags.append("offset_error_exceeds_tolerance")
        sid = stimulus_ids[i]
        if isinstance(sid, np.generic):
            sid = sid.item()
        trials.append(
            EventAlignment(
                trial_number=i + 1,
                stimulus_id=sid,
                onset_s=float(onsets[i]),
                offset_s=float(offsets[i]),
                onset_frame=int(onset_idx[i]),
                offset_frame=int(offset_idx[i]),
                onset_error_s=onset_err,
                offset_error_s=offset_err,
                flags=flags,
            )
        )

    warnings = []
    n_ts = int(eye_times.size)
    for label, count in (("video", frame_count_video), ("pose table", frame_count_pose)):
        if count is not None and count != n_ts:
            warnings.append(
                f"{label} has {count} frames but there are {n_ts} camera timestamps "
                f"(difference {count - n_ts:+d}); frames are matched to timestamps by index "
                "from the start, which is the legacy assumption and is not verified."
            )
    if report.gap_indices:
        warnings.append(f"{len(report.gap_indices)} timestamp gaps longer than 1.5x the median interval.")
    if not report.is_monotonic:
        warnings.append(f"{len(report.non_monotonic_indices)} timestamps go backwards.")

    return AlignmentResult(
        trials=trials,
        timestamp_report=report,
        frame_count_timestamps=n_ts,
        frame_count_video=frame_count_video,
        frame_count_pose=frame_count_pose,
        warnings=warnings,
    )


def trial_windows(onset_frames, offset_frames, fps: float, frame_count: int, pre_seconds=0.0, post_seconds=0.0):
    """Clip boundaries exactly as the legacy export: inclusive, clamped to the recording."""

    pre_frames = int(round(pre_seconds * fps))
    post_frames = int(round(post_seconds * fps))
    start = np.maximum(0, np.asarray(onset_frames) - pre_frames)
    end = np.minimum(frame_count - 1, np.asarray(offset_frames) + post_frames)
    return start.astype(int), end.astype(int)
