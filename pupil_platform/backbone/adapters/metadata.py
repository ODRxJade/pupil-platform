"""Stimulus metadata sources: MATLAB `packed` files and manually supplied tables.

Both return the same `StimulusMetadata`, so the rest of the platform never knows where
the timing came from (the source is recorded for provenance).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd


@dataclass
class StimulusMetadata:
    stimuli: pd.DataFrame  # onset_s, offset_s, stimulus_id (+ optional label), one row per trial in order
    eye_timestamps: np.ndarray | None  # camera timestamps (s) on the same clock as the stimuli
    source: str
    provenance: dict = field(default_factory=dict)


class StimulusMetadataSource(Protocol):
    def load(self) -> StimulusMetadata: ...


class MatlabPackedMetadata:
    """Reads packed.expt.{eyeTimes, stimTimes.onset/offset, stimSequence.seq} (verified on
    Caligula_2026-08-26_1_1.mat). Only the `packed` variable is loaded."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> StimulusMetadata:
        from scipy.io import loadmat

        m = loadmat(self.path, simplify_cells=True, variable_names=["packed"])
        if "packed" not in m:
            raise KeyError("The MAT file does not contain 'packed'.")
        expt = m["packed"]["expt"]
        eye = np.asarray(expt["eyeTimes"], dtype=np.float64).ravel()
        on = np.asarray(expt["stimTimes"]["onset"], dtype=np.float64).ravel()
        off = np.asarray(expt["stimTimes"]["offset"], dtype=np.float64).ravel()
        seq = np.asarray(expt["stimSequence"]["seq"]).ravel()
        if not (len(on) == len(off) == len(seq)):
            raise ValueError("Stimulus onset, offset and sequence arrays have different lengths.")
        stimuli = pd.DataFrame({"onset_s": on, "offset_s": off, "stimulus_id": [int(s) if float(s).is_integer() else s for s in seq]})
        prov = {k: _scalar(expt.get(k)) for k in ("subject", "expDate", "expNum", "xfile", "nrepeats", "nstim") if k in expt}
        return StimulusMetadata(stimuli, eye, "matlab_packed", {"file": self.path.name, **prov})


class ManualStimulusTable:
    """CSV with columns onset_s, offset_s, stimulus_id (optional label), and optionally a
    separate timestamps CSV/array. Times must be on the camera timestamp clock."""

    REQUIRED = ("onset_s", "offset_s", "stimulus_id")

    def __init__(self, table: str | Path | pd.DataFrame, eye_timestamps=None):
        self.table = table
        self.eye_timestamps = eye_timestamps

    def load(self) -> StimulusMetadata:
        df = pd.read_csv(self.table) if not isinstance(self.table, pd.DataFrame) else self.table.copy()
        missing = [c for c in self.REQUIRED if c not in df.columns]
        if missing:
            raise KeyError(f"Stimulus table is missing columns: {missing}")
        df["onset_s"] = pd.to_numeric(df["onset_s"], errors="raise")
        df["offset_s"] = pd.to_numeric(df["offset_s"], errors="raise")
        ts = None if self.eye_timestamps is None else np.asarray(self.eye_timestamps, dtype=np.float64).ravel()
        name = getattr(self.table, "name", None) or (Path(self.table).name if not isinstance(self.table, pd.DataFrame) else "dataframe")
        return StimulusMetadata(df.reset_index(drop=True), ts, "manual_table", {"file": name})


def _scalar(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v
