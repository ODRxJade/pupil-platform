"""One-row-per-session summary of analysed sessions (used for the all-sessions validation run).

    python scripts/session_report.py data/outputs full_Claudius_2026-10-19 full_Caligula_2026-08-26 ...
        [--reference SESSION=EYE=path_to_reference_landmarks.csv ...]

Prints a markdown table and writes ``<outputs>/_reports/sessions.csv``. "Confident pupil" =
all four pupil landmarks at or above the analysis likelihood cutoff. Run time comes from run.log.
With a reference landmark file (e.g. the MASSIVE DeepLabCut run), the pupil centre and the
four pupil points are compared frame by frame.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PUPIL = ("leftpupil", "dorsalpupil", "rightpupil", "ventralpupil")


def _runtime(log: Path) -> tuple[float | None, dict[str, float]]:
    """Total minutes (last start -> Done) and minutes per step, from run.log."""
    rows = []
    for line in log.read_text().splitlines():
        m = re.match(r"\[(.+?)\] (.*)", line)
        if m:
            rows.append((dt.datetime.fromisoformat(m.group(1)), m.group(2)))
    starts = [i for i, (_, s) in enumerate(rows) if s == "Reading stimulus file"]
    if not starts:
        return None, {}
    rows = rows[starts[-1]:]
    steps = {}
    for (t0, s), (t1, _) in zip(rows, rows[1:]):
        key = re.sub(r"^(left|right) eye: ", "", s).split(" (")[0].split(" on ")[0]
        steps[key] = steps.get(key, 0) + (t1 - t0).total_seconds() / 60
    total = (rows[-1][0] - rows[0][0]).total_seconds() / 60 if rows[-1][1] == "Done" else None
    return total, steps


def _compare(lm: pd.DataFrame, ref: pd.DataFrame, cutoff: float) -> dict:
    n = min(len(lm), len(ref))
    a, b = lm.iloc[:n], ref.iloc[:n]
    ok = np.ones(n, bool)
    for p in PUPIL:
        ok &= (a[f"{p}_likelihood"].to_numpy() >= cutoff) & (b[f"{p}_likelihood"].to_numpy() >= cutoff)
    cx = lambda d: np.mean([d[f"{p}_x"].to_numpy() for p in PUPIL], axis=0)  # noqa: E731
    cy = lambda d: np.mean([d[f"{p}_y"].to_numpy() for p in PUPIL], axis=0)  # noqa: E731
    d = np.hypot(cx(a) - cx(b), cy(a) - cy(b))[ok]
    dia = lambda d: np.mean([np.hypot(d.rightpupil_x - d.leftpupil_x, d.rightpupil_y - d.leftpupil_y),  # noqa: E731
                             np.hypot(d.ventralpupil_x - d.dorsalpupil_x, d.ventralpupil_y - d.dorsalpupil_y)], axis=0)
    da, db = dia(a)[ok], dia(b)[ok]
    return dict(ref_frames_compared=int(ok.sum()), ref_frames_total=n,
                ref_centre_err_median_px=float(np.median(d)) if d.size else np.nan,
                ref_centre_err_p95_px=float(np.percentile(d, 95)) if d.size else np.nan,
                ref_diameter_r=float(np.corrcoef(da, db)[0, 1]) if d.size > 2 else np.nan,
                ref_diameter_bias_px=float(np.mean(da - db)) if d.size else np.nan)


def session_row(outputs: Path, name: str, refs: dict[tuple[str, str], Path]) -> list[dict]:
    from pupil_platform.io_landmarks import read_landmarks

    out = outputs / name
    total, steps = _runtime(out / "run.log") if (out / "run.log").exists() else (None, {})
    rows = []
    for eye in ("left", "right"):
        sj = out / eye / "summary.json"
        if not sj.exists():
            continue
        d = json.loads(sj.read_text())
        s, q = d["summary"], d["quality"]
        man = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
        cutoff = float((man.get("settings") or {}).get("pcutoff", 0.6))
        lm_path = out / eye / ("landmarks.csv" if (out / eye / "landmarks.csv").exists() else "landmarks.csv.gz")
        lm = None
        if lm_path.exists():
            lm = pd.read_csv(lm_path) if lm_path.suffix == ".gz" else read_landmarks(lm_path)
        conf = float(np.mean(np.all([lm[f"{p}_likelihood"] >= cutoff for p in PUPIL], axis=0)) * 100) if lm is not None else np.nan
        prov = d.get("provenance") or {}
        crop = ((prov.get("inference") or {}).get("crop") or (prov.get("crop") or {}).get("crop"))
        fr = pd.read_csv(out / eye / "frames.csv.gz", usecols=lambda c: c in ("t_s",))
        rate = 1 / np.median(np.diff(fr.t_s)) if len(fr) > 1 else np.nan
        row = dict(session=name, eye=eye, frames=s.get("frames"), camera_hz=round(float(rate), 2),
                   timing=q.get("dt_source"), run_min=round(total, 1) if total else None,
                   confident_pupil_pct=round(conf, 2), blink_episodes=s.get("blink_episodes"),
                   blink_frames=s.get("blink_frames"), interpolated=q.get("interpolated"),
                   invalid=q.get("remaining_invalid"), median_diameter_px=round(s["median_diameter_mean_axes_px"], 2),
                   median_diameter_lab_px=round(s["median_diameter_lab_px"], 2),
                   fast_movement_events=s.get("fast_movement_candidate_events"),
                   trials_used=f"{s.get('trials_included')}/{s.get('trials')}",
                   max_alignment_error_s=q.get("max_alignment_error_s"), crop=crop,
                   face=prov.get("face"), warnings=" | ".join(d.get("warnings") or []),
                   **{f"min_{k}": round(v, 1) for k, v in steps.items() if v >= 0.2})
        ref = refs.get((name, eye))
        if ref is not None and lm is not None:
            row.update(_compare(lm, read_landmarks(ref), cutoff))
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", type=Path)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--reference", action="append", default=[], help="SESSION=EYE=path")
    a = ap.parse_args()
    refs = {}
    for r in a.reference:
        sess, eye, path = r.split("=", 2)
        refs[(sess, eye)] = Path(path)
    rows = [r for n in a.sessions for r in session_row(a.outputs, n, refs)]
    df = pd.DataFrame(rows)
    (a.outputs / "_reports").mkdir(exist_ok=True)
    df.to_csv(a.outputs / "_reports" / "sessions.csv", index=False)
    try:
        print(df.T.to_markdown())
    except ImportError:  # tabulate not installed
        print(df.T.to_string())


if __name__ == "__main__":
    main()
