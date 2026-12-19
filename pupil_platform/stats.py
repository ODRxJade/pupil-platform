"""Statistics stage.

Per eye
-------
* Response per trial = mean diameter in the response window minus the mean
  in the pre-onset baseline, as % of baseline (``trials.trial_metrics``).
* Per stimulus: n, mean, SEM, bootstrap 95% CI of the mean, Wilcoxon
  signed-rank test against 0, Holm-corrected across stimuli.
* Across stimuli: Kruskal–Wallis on the per-trial % change and on the
  fast-movement event rate, with epsilon² effect size.

Between eyes (when both are analysed)
-------------------------------------
* Per trial: paired Wilcoxon (left vs right % change) and Spearman rho.
* Whole recording: Pearson r between the two diameter traces on a common
  time base.

Caveat written into every output: trials from one animal and one session are
not independent biological replicates, so p-values describe this session.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

CAVEAT = ("Trials within one session are not independent biological replicates; "
          "p-values describe this session only.")


def _boot_ci(x: np.ndarray, n: int, rng: np.random.Generator) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (np.nan, np.nan)
    means = rng.choice(x, size=(n, x.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _wilcoxon(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if x.size < 3 or np.all(x == 0):
        return (np.nan, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = stats.wilcoxon(x)
    return float(r.statistic), float(r.pvalue)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pv[i]))
        adj[i] = running
    out[ok] = adj
    return out


def _kruskal(groups: list[np.ndarray]) -> dict:
    groups = [g[np.isfinite(g)] for g in groups]
    groups = [g for g in groups if g.size >= 2]
    n = sum(g.size for g in groups)
    if len(groups) < 2:
        return dict(H=np.nan, p=np.nan, epsilon_sq=np.nan, k=len(groups), n=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h, p = stats.kruskal(*groups)
    return dict(H=float(h), p=float(p), epsilon_sq=float(h / ((n**2 - 1) / (n + 1))) if n > 1 else np.nan,
                k=len(groups), n=n)


def per_eye_stats(trials: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    inc = trials[trials.included]
    rows = []
    for stim, g in inc.groupby("stimulus_id", sort=True):
        x = g.pct_change_diameter.to_numpy(float)
        lo, hi = _boot_ci(x, n_boot, rng)
        w, p = _wilcoxon(x)
        fx = g.fast_event_rate_per_min.to_numpy(float)
        rows.append(dict(
            stimulus_id=stim, n_trials=int(np.isfinite(x).sum()),
            mean_pct_change=float(np.nanmean(x)) if x.size else np.nan,
            sem_pct_change=float(stats.sem(x, nan_policy="omit")) if x.size > 1 else np.nan,
            ci95_low=lo, ci95_high=hi,
            median_pct_change=float(np.nanmedian(x)) if x.size else np.nan,
            mean_delta_px=float(g.delta_diameter_px.mean()),
            wilcoxon_W=w, p_value=p,
            mean_fast_event_rate_per_min=float(np.nanmean(fx)) if fx.size else np.nan,
            mean_centre_shift_px=float(g.centre_shift_px.mean()),
        ))
    per_stim = pd.DataFrame(rows)
    if len(per_stim):
        per_stim["p_holm"] = holm(per_stim.p_value.to_numpy())

    allx = inc.pct_change_diameter.to_numpy(float)
    lo, hi = _boot_ci(allx, n_boot, rng)
    w, p = _wilcoxon(allx)
    kw_d = _kruskal([g.pct_change_diameter.to_numpy(float) for _, g in inc.groupby("stimulus_id")])
    kw_f = _kruskal([g.fast_event_rate_per_min.to_numpy(float) for _, g in inc.groupby("stimulus_id")])
    tests = pd.DataFrame([
        dict(test="All trials: % diameter change vs 0 (Wilcoxon signed-rank)", n=int(np.isfinite(allx).sum()),
             statistic=w, p_value=p, effect=float(np.nanmean(allx)) if allx.size else np.nan,
             effect_label="mean % change", ci95_low=lo, ci95_high=hi),
        dict(test="Across stimuli: % diameter change (Kruskal–Wallis)", n=kw_d["n"], statistic=kw_d["H"],
             p_value=kw_d["p"], effect=kw_d["epsilon_sq"], effect_label="epsilon²", ci95_low=np.nan, ci95_high=np.nan),
        dict(test="Across stimuli: fast-movement event rate (Kruskal–Wallis)", n=kw_f["n"], statistic=kw_f["H"],
             p_value=kw_f["p"], effect=kw_f["epsilon_sq"], effect_label="epsilon²", ci95_low=np.nan, ci95_high=np.nan),
    ])
    tests["note"] = CAVEAT
    excluded = trials[~trials.included][["trial_number", "stimulus_id", "valid_fraction"]]
    return {"per_stimulus": per_stim, "tests": tests, "excluded_trials": excluded}


def between_eyes(left_frames: pd.DataFrame, right_frames: pd.DataFrame,
                 left_trials: pd.DataFrame, right_trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # whole-trace correlation on the left eye's time base
    lt, ld = left_frames.t_s.to_numpy(), left_frames.trial_diameter_px.to_numpy()
    rt, rd = right_frames.t_s.to_numpy(), right_frames.trial_diameter_px.to_numpy()
    idx = np.clip(np.searchsorted(rt, lt), 0, len(rt) - 1)
    near = np.abs(rt[idx] - lt) <= np.median(np.diff(lt))
    a, b = ld[near], rd[idx[near]]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() > 10:
        r, p = stats.pearsonr(a[ok], b[ok])
        rows.append(dict(test="Diameter traces, left vs right (Pearson r)", n=int(ok.sum()),
                         statistic=float(r), p_value=float(p)))
    m = left_trials[["trial_number", "stimulus_id", "pct_change_diameter", "included"]].merge(
        right_trials[["trial_number", "pct_change_diameter", "included"]], on="trial_number",
        suffixes=("_left", "_right"))
    m = m[m.included_left & m.included_right]
    x, y = m.pct_change_diameter_left.to_numpy(float), m.pct_change_diameter_right.to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() >= 3:
        w, p = _wilcoxon(x[ok] - y[ok])
        rows.append(dict(test="Per-trial % change, left − right (paired Wilcoxon)", n=int(ok.sum()),
                         statistic=w, p_value=p))
        rho, p = stats.spearmanr(x[ok], y[ok])
        rows.append(dict(test="Per-trial % change, left vs right (Spearman rho)", n=int(ok.sum()),
                         statistic=float(rho), p_value=float(p)))
    out = pd.DataFrame(rows, columns=["test", "n", "statistic", "p_value"])
    out["note"] = CAVEAT
    return out
