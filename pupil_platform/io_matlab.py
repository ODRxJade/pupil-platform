"""Read stimulus timing and camera timestamps from the experiment MAT file.

The default field paths match the lab's ``packed`` structure:

    packed.expt.eyeTimes            camera timestamps (s), one per video frame
    packed.expt.stimTimes.onset     stimulus onset times (s)
    packed.expt.stimTimes.offset    stimulus offset times (s)
    packed.expt.stimSequence.seq    stimulus id of each trial

Other layouts work by giving different paths in ``session.yaml`` (see
docs/INPUTS.md). Both classic (v5/v7) and v7.3 (HDF5) MAT files are read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_FIELDS = {
    "eye_times": "packed.expt.eyeTimes",
    "onset": "packed.expt.stimTimes.onset",
    "offset": "packed.expt.stimTimes.offset",
    "sequence": "packed.expt.stimSequence.seq",
}


@dataclass
class StimulusInfo:
    eye_times: np.ndarray | None
    trials: pd.DataFrame  # trial_number, stimulus_id, stim_onset, stim_offset
    source: str
    warnings: list[str] = field(default_factory=list)

    @property
    def timestamp_rate_hz(self) -> float | None:
        if self.eye_times is None or len(self.eye_times) < 2:
            return None
        return float(1.0 / np.median(np.diff(self.eye_times)))


def _load_v5(path: Path) -> dict:
    from scipy.io import loadmat

    return loadmat(str(path), simplify_cells=True)


def _get_v5(root: Any, dotted: str) -> Any:
    cur = root
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            raise KeyError(dotted)
    return cur


def _get_h5(path: Path, dotted: str) -> Any:
    import h5py

    with h5py.File(path, "r") as f:
        obj = f["/".join(dotted.split("."))]
        if isinstance(obj, h5py.Group):
            raise KeyError(f"{dotted} is a struct, not an array")
        arr = obj[()]
        if obj.dtype.kind == "O":  # cell array of references
            arr = np.array([np.asarray(f[r][()]).ravel()[0] for r in np.asarray(arr).ravel()])
        return np.asarray(arr)


def _is_hdf5(path: Path) -> bool:
    with open(path, "rb") as fh:
        head = fh.read(128)
    return b"MATLAB 7.3" in head or head[:8] == b"\x89HDF\r\n\x1a\n"


def _as_1d(x: Any) -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype.kind in "OUS":
        return np.array([str(v) for v in arr.ravel()], dtype=object)
    return arr.astype(np.float64).ravel()


def read_matlab(path: str | Path, fields: dict[str, str] | None = None,
                eye_times_field: str | None = None) -> StimulusInfo:
    """Read timestamps and the trial table from a MAT file.

    ``eye_times_field`` overrides the timestamp path (e.g. a separate
    timestamp vector for the second eye camera).
    """
    path = Path(path)
    f = dict(DEFAULT_FIELDS)
    f.update(fields or {})
    if eye_times_field:
        f["eye_times"] = eye_times_field
    warnings: list[str] = []

    if _is_hdf5(path):
        def get(p: str) -> Any:
            return _get_h5(path, p)
    else:
        root = _load_v5(path)

        def get(p: str) -> Any:
            return _get_v5(root, p)

    def optional(key: str) -> np.ndarray | None:
        try:
            return _as_1d(get(f[key]))
        except (KeyError, TypeError, ValueError):
            return None

    eye_times = optional("eye_times")
    onset = optional("onset")
    offset = optional("offset")
    seq = optional("sequence")

    if eye_times is None:
        warnings.append(f"No camera timestamps at '{f['eye_times']}'; the video frame rate will be used.")
    elif np.any(np.diff(eye_times) < 0):
        raise ValueError("Camera timestamps are not in increasing order")
    if onset is None:
        raise ValueError(f"No stimulus onsets at '{f['onset']}' in {path.name}")
    if offset is None:
        warnings.append("No stimulus offsets; trials end at the next onset.")
        offset = np.append(onset[1:], onset[-1] + np.median(np.diff(onset)) if len(onset) > 1 else onset[-1] + 1)
    if len(offset) != len(onset):
        raise ValueError(f"{len(onset)} onsets but {len(offset)} offsets")
    if seq is None:
        warnings.append("No stimulus sequence; every trial is labelled 'stim'.")
        seq = np.array(["stim"] * len(onset), dtype=object)
    if len(seq) != len(onset):
        warnings.append(f"Stimulus sequence has {len(seq)} entries for {len(onset)} trials; extra entries ignored.")
        seq = np.resize(seq, len(onset))

    ids = [(_fmt_id(v)) for v in seq]
    trials = pd.DataFrame({
        "trial_number": np.arange(1, len(onset) + 1),
        "stimulus_id": ids,
        "stim_onset": onset.astype(float),
        "stim_offset": offset.astype(float),
    })
    return StimulusInfo(eye_times=eye_times, trials=trials, source=path.name, warnings=warnings)


def _fmt_id(v: Any) -> str:
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def read_stimulus_csv(path: str | Path) -> StimulusInfo:
    """Alternative to the MAT file: a CSV with stim_onset, stim_offset[, stimulus_id]."""
    df = pd.read_csv(path)
    need = {"stim_onset", "stim_offset"}
    if not need <= set(df.columns):
        raise ValueError(f"{Path(path).name} needs columns {sorted(need)}")
    if "stimulus_id" not in df:
        df["stimulus_id"] = "stim"
    df["stimulus_id"] = df["stimulus_id"].map(_fmt_id)
    df.insert(0, "trial_number", np.arange(1, len(df) + 1))
    return StimulusInfo(eye_times=None, trials=df[["trial_number", "stimulus_id", "stim_onset", "stim_offset"]],
                        source=Path(path).name)


def read_timestamps_csv(path: str | Path) -> np.ndarray:
    df = pd.read_csv(path)
    col = "t_s" if "t_s" in df else df.columns[-1]
    return df[col].to_numpy(np.float64)
