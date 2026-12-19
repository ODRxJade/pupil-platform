"""Pose sources: the legacy pupil-centre spreadsheet and DeepLabCut prediction tables.

Every source returns one row per camera frame in frame order. Landmark tables use wide
columns '<landmark>_x', '<landmark>_y', '<landmark>_likelihood'; the legacy spreadsheet
gives X_Position / Y_Position directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd


class PoseSource(Protocol):
    def load(self) -> pd.DataFrame: ...


class LegacyExcelPoseSource:
    """`eye.xyPos*.xlsx`: Frame (1-based), X_Position, Y_Position in frame pixels."""

    def __init__(self, path: str | Path, diameter_path: str | Path | None = None):
        self.path = Path(path)
        self.diameter_path = Path(diameter_path) if diameter_path else None

    def load(self) -> pd.DataFrame:
        df = pd.read_excel(self.path) if self.path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(self.path)
        df = df.reset_index(drop=True)
        if self.diameter_path is not None:
            d = pd.read_excel(self.diameter_path) if self.diameter_path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(self.diameter_path)
            if len(d) != len(df):
                raise ValueError(f"Diameter table has {len(d)} rows but the position table has {len(df)}.")
            # Units are not stated in the source file; values are assumed to be pixels.
            df["pupil_diameter_px"] = pd.to_numeric(d["Pupil_Diameter"], errors="coerce")
        return df


class DlcTablePoseSource:
    """DeepLabCut prediction CSV or H5 (single animal).

    Handles both column layouts: scorer/bodyparts/coords (TensorFlow engine) and
    scorer/individuals/bodyparts/coords (the PyTorch engine adds an individuals level).
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        if self.path.suffix.lower() == ".h5":
            raw = pd.read_hdf(self.path)
        else:
            with open(self.path) as f:
                header_rows = sum(1 for _, line in zip(range(5), f) if line.split(",")[0] in ("scorer", "individuals", "bodyparts", "coords"))
            raw = pd.read_csv(self.path, header=list(range(header_rows)), index_col=0)
        return dlc_wide(raw)


def dlc_wide(raw: pd.DataFrame) -> pd.DataFrame:
    cols = raw.columns
    names = [n for n in cols.names] if cols.nlevels > 1 else None
    if cols.nlevels == 4:
        individuals = cols.get_level_values(1).unique()
        if len(individuals) > 1:
            raise ValueError(f"Multi-animal tables are not supported ({list(individuals)}).")
        raw = raw.droplevel(1, axis=1)
    elif cols.nlevels != 3:
        raise ValueError(f"Unexpected DeepLabCut column layout with {cols.nlevels} levels: {names}")
    raw = raw.droplevel(0, axis=1)
    out = pd.DataFrame(index=range(len(raw)))
    for bp in raw.columns.get_level_values(0).unique():
        for coord in ("x", "y", "likelihood"):
            if (bp, coord) in raw.columns:
                out[f"{bp}_{coord}"] = pd.to_numeric(raw[(bp, coord)], errors="coerce").to_numpy(dtype=np.float64)
    return out
