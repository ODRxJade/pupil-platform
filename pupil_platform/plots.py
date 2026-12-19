"""Static figures written for every analysed eye (PNG, 150 dpi).

Overview figure follows the lab ``measure_pupil.py`` layout (centre X,
centre Y, diameter over time with blinks shaded grey); the DeepLabCut QC
figures follow DLC's ``plot-poses`` set (trajectory, likelihood, step-size
histogram); the rest are trial-aligned views (raster heat map, PSTH per
stimulus, fast-movement raster) and the statistics summary.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .io_landmarks import bodyparts  # noqa: E402
from .backbone.science.movement import boolean_runs as runs  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
EYE_COLOR = {"left": SERIES[0], "right": SERIES[1]}
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
STIM = "#cfe3fa"
BLINK = "#9c9c9c"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.0,
    "figure.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 10, "axes.titleweight": "bold",
})


def _save(fig, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def _shade(ax, t, mask, color, alpha=0.35):
    for a, b in runs(mask):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=alpha, lw=0)


def overview(frames: pd.DataFrame, trials: pd.DataFrame, eye: str, path: Path, thr: float | None = None) -> Path:
    t = frames.t_s.to_numpy()
    blink = frames.blink_lab.to_numpy(bool)
    fig, axes = plt.subplots(4, 1, figsize=(12, 8.5), sharex=True)
    rows = [("X_Position", "Centre X (px)"), ("Y_Position", "Centre Y (px)"),
            ("trial_diameter_px", "Diameter (px)"), ("resultant_v_sg", "Speed (px/s)")]
    c = EYE_COLOR.get(eye, SERIES[0])
    for ax, (col, lab) in zip(axes, rows):
        for _, tr in trials.iterrows():
            ax.axvspan(tr.stim_onset, tr.stim_offset, color=STIM, alpha=0.5, lw=0)
        _shade(ax, t, blink, BLINK)
        ax.plot(t, frames[col], color=c, lw=0.5)
        ax.set_ylabel(lab)
    if thr is not None and np.isfinite(thr):
        axes[3].axhline(thr, color=INK, lw=0.8, ls="--")
        axes[3].text(t[-1], thr, f" threshold {thr:.1f}", va="bottom", ha="right", color=INK, fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(f"{eye.capitalize()} eye: pupil centre, diameter and speed "
                      "(blue bands = stimulus on, grey = blink)", loc="left")
    return _save(fig, path)


def raster_heatmap(mat: np.ndarray, rel: np.ndarray, trials: pd.DataFrame, eye: str, path: Path,
                   baseline_s: float) -> Path:
    """Trials × time heat map of % diameter change from each trial's baseline."""
    base_cols = rel < 0
    with _nullctx():
        b = np.nanmean(mat[:, base_cols], axis=1, keepdims=True)
        pct = 100 * (mat - b) / b
    order = trial_order(trials)
    pct = pct[order]
    labels = trials.stimulus_id.astype(str).to_numpy()[order]
    lim = np.nanpercentile(np.abs(pct), 98) if np.isfinite(pct).any() else 1
    fig, ax = plt.subplots(figsize=(11, max(3, 0.18 * len(trials) + 1.5)))
    im = ax.imshow(pct, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                   extent=[rel[0], rel[-1], len(pct), 0])
    ax.grid(False)
    ax.axvline(0, color=INK, lw=0.8)
    dur = trials.duration_s.median()
    ax.axvline(dur, color=INK, lw=0.8, ls="--")
    # stimulus group boundaries
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            ax.axhline(i, color=INK, lw=0.4)
    ticks, names = [], []
    for s in pd.unique(labels):
        idx = np.flatnonzero(labels == s)
        ticks.append(idx.mean() + 0.5)
        names.append(s)
    if len(names) <= 40:
        ax.set_yticks(ticks, names)
    ax.set_ylabel("Stimulus (trials grouped)")
    ax.set_xlabel("Time from stimulus onset (s)  (solid = onset, dashed = median offset)")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("Diameter change from baseline (%)")
    ax.set_title(f"{eye.capitalize()} eye: trial raster, pupil diameter "
                 f"(baseline = {baseline_s:g} s before onset; white = no change, grey gaps = blinks)", loc="left")
    return _save(fig, path)


class _nullctx:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def psth(mat: np.ndarray, rel: np.ndarray, trials: pd.DataFrame, eye: str, path: Path) -> Path:
    """Mean ± SEM % diameter change per stimulus (small multiples, one panel each)."""
    with _nullctx():
        b = np.nanmean(mat[:, rel < 0], axis=1, keepdims=True)
        pct = 100 * (mat - b) / b
    stims = sorted(trials.stimulus_id.astype(str).unique(), key=_natural)
    n = len(stims)
    ncol = min(5, n)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol + 0.6, 2.1 * nrow + 0.6), sharex=True, sharey=True,
                             squeeze=False)
    c = EYE_COLOR.get(eye, SERIES[0])
    ids = trials.stimulus_id.astype(str).to_numpy()
    included = trials.included.to_numpy(bool) if "included" in trials else np.ones(len(trials), bool)
    for ax, s in zip(axes.ravel(), stims):
        sel = (ids == s) & included
        m = pct[sel]
        with _nullctx():
            mu = np.nanmean(m, axis=0)
            se = np.nanstd(m, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(m), axis=0).clip(1))
        dur = trials.loc[ids == s, "duration_s"].median()
        ax.axvspan(0, dur, color=STIM, alpha=0.5, lw=0)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.fill_between(rel, mu - se, mu + se, color=c, alpha=0.25, lw=0)
        ax.plot(rel, mu, color=c, lw=1.4)
        ax.set_title(f"{s}  (n={int(sel.sum())})", fontsize=8.5, loc="left")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.supxlabel("Time from stimulus onset (s)")
    fig.supylabel("Diameter change (%), mean ± SEM")
    fig.suptitle(f"{eye.capitalize()} eye: stimulus-aligned pupil diameter (shaded = stimulus on)",
                 x=0.07, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0.02, 0, 1, 0.97))
    return _save(fig, path)


def event_raster(frames: pd.DataFrame, trials: pd.DataFrame, rel: np.ndarray, eye: str, path: Path) -> Path:
    """Raster of fast-movement candidate onsets and blinks per trial, grouped by stimulus."""
    t = frames.t_s.to_numpy()
    cand = frames.fast_movement_candidate.to_numpy(bool)
    blink = frames.blink_lab.to_numpy(bool)
    cand_on = t[np.flatnonzero(cand & ~np.r_[False, cand[:-1]])]
    blink_on = t[np.flatnonzero(blink & ~np.r_[False, blink[:-1]])]
    order = trials.iloc[trial_order(trials)]
    fig, ax = plt.subplots(figsize=(11, max(3, 0.18 * len(trials) + 1.5)))
    for row, (_, tr) in enumerate(order.iterrows()):
        lo, hi = tr.stim_onset + rel[0], tr.stim_onset + rel[-1]
        e = cand_on[(cand_on >= lo) & (cand_on <= hi)] - tr.stim_onset
        bl = blink_on[(blink_on >= lo) & (blink_on <= hi)] - tr.stim_onset
        ax.vlines(e, row + 0.1, row + 0.9, color=SERIES[6], lw=1.2)
        ax.scatter(bl, np.full(len(bl), row + 0.5), s=10, marker="v", color=BLINK, zorder=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(trials.duration_s.median(), color=INK, lw=0.8, ls="--")
    ax.set_ylim(len(order), 0)
    ax.set_xlim(rel[0], rel[-1])
    labels = order.stimulus_id.astype(str).to_numpy()
    ticks, names = [], []
    for s in pd.unique(labels):
        idx = np.flatnonzero(labels == s)
        ticks.append(idx.mean() + 0.5)
        names.append(s)
        ax.axhline(idx[0], color=GRID, lw=0.6)
    if len(names) <= 40:
        ax.set_yticks(ticks, names)
    ax.set_xlabel("Time from stimulus onset (s)")
    ax.set_ylabel("Stimulus (trials grouped)")
    ax.set_title(f"{eye.capitalize()} eye: fast-movement candidates (violet ticks) and blinks (grey ▼)",
                 loc="left")
    return _save(fig, path)


def speed_histogram(frames: pd.DataFrame, threshold: dict, eye: str, path: Path) -> Path:
    s = frames.resultant_v_sg.to_numpy()
    s = s[np.isfinite(s)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(s, bins=200, color=EYE_COLOR.get(eye, SERIES[0]), log=True)
    ax.axvline(threshold["threshold"], color=INK, ls="--", lw=0.9)
    ax.text(threshold["threshold"], ax.get_ylim()[1], f" mean + {threshold['k']:g} SD = "
            f"{threshold['threshold']:.1f} px/s", va="top", fontsize=8, color=INK)
    ax.set_xlabel("Pupil-centre speed (px/s)")
    ax.set_ylabel("Frames (log)")
    ax.set_title(f"{eye.capitalize()} eye: speed distribution and fast-movement threshold", loc="left")
    return _save(fig, path)


def dlc_qc(landmarks: pd.DataFrame, pcutoff: float, eye: str, outdir: Path) -> list[Path]:
    """DeepLabCut-style QC: trajectory, likelihood over time, frame-to-frame step histogram."""
    bps = bodyparts(landmarks)
    colors = {bp: SERIES[i % len(SERIES)] for i, bp in enumerate(bps)}
    paths = []
    # trajectory
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    step = max(1, len(landmarks) // 20000)
    for bp in bps:
        ok = landmarks[f"{bp}_likelihood"] >= pcutoff
        d = landmarks[ok].iloc[::step]
        ax.scatter(d[f"{bp}_x"], d[f"{bp}_y"], s=1, color=colors[bp], alpha=0.4, label=bp, rasterized=True)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.legend(markerscale=6, fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title(f"{eye.capitalize()} eye: landmark positions (likelihood ≥ {pcutoff})", loc="left")
    paths.append(_save(fig, outdir / "qc_trajectory.png"))
    # likelihood
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for bp in bps:
        ax.plot(landmarks.frame.iloc[::step], landmarks[f"{bp}_likelihood"].iloc[::step], lw=0.4,
                color=colors[bp], label=bp)
    ax.axhline(pcutoff, color=INK, ls="--", lw=0.8)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Likelihood")
    ax.legend(fontsize=7, frameon=False, ncol=5, loc="lower left")
    ax.set_title(f"{eye.capitalize()} eye: DeepLabCut likelihood per landmark (dashed = cutoff)", loc="left")
    paths.append(_save(fig, outdir / "qc_likelihood.png"))
    # step histogram
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for bp in bps:
        x = landmarks[f"{bp}_x"].where(landmarks[f"{bp}_likelihood"] >= pcutoff)
        y = landmarks[f"{bp}_y"].where(landmarks[f"{bp}_likelihood"] >= pcutoff)
        d = np.hypot(x.diff(), y.diff()).dropna()
        d = d[d < np.percentile(d, 99.5)] if len(d) else d
        ax.hist(d, bins=80, histtype="step", color=colors[bp], label=bp, lw=1)
    ax.set_xlabel("Frame-to-frame step (px)")
    ax.set_ylabel("Frames")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"{eye.capitalize()} eye: landmark jitter", loc="left")
    paths.append(_save(fig, outdir / "qc_step_histogram.png"))
    return paths


def stats_summary(trials: pd.DataFrame, per_stim: pd.DataFrame, eye: str, path: Path) -> Path:
    inc = trials[trials.included]
    stims = sorted(inc.stimulus_id.astype(str).unique(), key=_natural)
    c = EYE_COLOR.get(eye, SERIES[0])
    fig, ax = plt.subplots(figsize=(max(5, 0.5 * len(stims) + 2), 4))
    rng = np.random.default_rng(0)
    for i, s in enumerate(stims):
        y = inc.loc[inc.stimulus_id.astype(str) == s, "pct_change_diameter"].to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(y)), y, s=12, color=c, alpha=0.6, lw=0)
        row = per_stim[per_stim.stimulus_id.astype(str) == s]
        if len(row):
            r = row.iloc[0]
            ax.errorbar(i, r.mean_pct_change, yerr=[[r.mean_pct_change - r.ci95_low], [r.ci95_high - r.mean_pct_change]],
                        fmt="o", color=INK, ms=4, capsize=3, lw=1)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(len(stims)), stims, rotation=45 if len(stims) > 6 else 0, ha="right" if len(stims) > 6 else "center")
    ax.set_xlabel("Stimulus")
    ax.set_ylabel("Diameter change (%)")
    ax.set_title(f"{eye.capitalize()} eye: response per trial (dots) and mean with bootstrap 95% CI", loc="left")
    return _save(fig, path)


def eyes_comparison(left: pd.DataFrame, right: pd.DataFrame, lt: pd.DataFrame, rt: pd.DataFrame,
                    path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    for eye, f in (("left", left), ("right", right)):
        step = max(1, len(f) // 30000)
        ax.plot(f.t_s.iloc[::step], f.trial_diameter_px.iloc[::step], lw=0.5, color=EYE_COLOR[eye], label=f"{eye} eye")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Diameter (px)")
    ax.legend(frameon=False)
    ax.set_title("Left vs right eye: pupil diameter", loc="left")
    m = lt[["trial_number", "pct_change_diameter"]].merge(rt[["trial_number", "pct_change_diameter"]],
                                                          on="trial_number", suffixes=("_l", "_r"))
    ax = axes[1]
    ax.scatter(m.pct_change_diameter_l, m.pct_change_diameter_r, s=14, color=SERIES[6])
    lim = np.nanmax(np.abs(m[["pct_change_diameter_l", "pct_change_diameter_r"]].to_numpy())) if len(m) else 1
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.6, ls="--")
    ax.set_xlabel("Left eye: % change per trial")
    ax.set_ylabel("Right eye: % change per trial")
    ax.set_title("Per-trial responses", loc="left")
    return _save(fig, path)


def _natural(s):
    import re
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", str(s)) if p)


def trial_order(trials: pd.DataFrame) -> np.ndarray:
    """Trials grouped by stimulus (natural order), then by trial number."""
    keys = [(_natural(s), int(n)) for s, n in zip(trials.stimulus_id, trials.trial_number)]
    return np.array(sorted(range(len(keys)), key=keys.__getitem__), dtype=int)
