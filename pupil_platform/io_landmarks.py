"""Read DeepLabCut landmark tables into one flat layout.

Output layout (what the rest of the platform uses, and what inference writes):

    frame, <bodypart>_x, <bodypart>_y, <bodypart>_likelihood, ...

Accepted inputs:
- that flat CSV (the format of the lab's chunked/MASSIVE runs);
- DeepLabCut's own CSV (3 or 4 header rows: scorer / [individuals] / bodyparts / coords);
- DeepLabCut's ``.h5`` output.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def bodyparts(df: pd.DataFrame) -> list[str]:
    return [c[: -len("_likelihood")] for c in df.columns if c.endswith("_likelihood")]


def _flatten_multiindex(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only (bodypart, coord); drop scorer and individuals levels.
    names = [n or "" for n in df.columns.names]
    bp_level = names.index("bodyparts") if "bodyparts" in names else df.columns.nlevels - 2
    out = {}
    for col in df.columns:
        out[f"{col[bp_level]}_{col[-1]}"] = df[col].to_numpy(np.float64)
    flat = pd.DataFrame(out)
    flat.insert(0, "frame", np.arange(len(flat)))
    return flat


def read_landmarks(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        df = pd.read_hdf(path)
        return _validate(_flatten_multiindex(df), path)
    if suffix != ".csv":
        raise ValueError(f"Unsupported landmark file type: {path.name}")

    with open(path, "r", encoding="utf-8-sig") as fh:
        first = fh.readline().strip().split(",")
    if first and first[0].lower() == "scorer":
        with open(path, "r", encoding="utf-8-sig") as fh:
            lines = [fh.readline() for _ in range(4)]
        n_header = 4 if lines[1].lower().startswith("individuals") else 3
        df = pd.read_csv(path, header=list(range(n_header)), index_col=0)
        return _validate(_flatten_multiindex(df), path)

    df = pd.read_csv(path)
    if "frame" not in df.columns:
        df.insert(0, "frame", np.arange(len(df)))
    return _validate(df, path)


def _validate(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    bps = bodyparts(df)
    if not bps:
        raise ValueError(f"{path.name}: no '<bodypart>_likelihood' columns found")
    missing = [f"{b}_{c}" for b in bps for c in ("x", "y") if f"{b}_{c}" not in df]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing[:5]}")
    df = df.sort_values("frame").reset_index(drop=True)
    for c in df.columns:
        if c != "frame":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df
