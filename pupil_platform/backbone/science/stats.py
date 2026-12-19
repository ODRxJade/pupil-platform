"""Deterministic statistics used by the dashboard and the research assistant.

Every result carries n, units and an `interpretation` field. Comparisons between
conditions or sessions are descriptive/associational: the data are observational
recordings, so nothing here supports a causal claim on its own.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps

DESCRIPTIVE = "descriptive"
ASSOCIATIONAL = "associational comparison of observed groups; not evidence of causation"


def describe(values, unit: str, seed: int = 0, n_boot: int = 2000, ci: float = 0.95) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    out = {"n": int(v.size), "unit": unit, "interpretation": DESCRIPTIVE}
    if v.size == 0:
        return out | {"mean": None, "sd": None, "median": None}
    out |= {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "sem": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None,
        "median": float(np.median(v)),
        "q1": float(np.percentile(v, 25)),
        "q3": float(np.percentile(v, 75)),
        "min": float(v.min()),
        "max": float(v.max()),
    }
    if v.size > 1:
        rng = np.random.default_rng(seed)
        boots = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
        a = (1 - ci) / 2
        out["mean_ci"] = [float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))]
        out["ci_method"] = f"percentile bootstrap, {n_boot} resamples, seed {seed}"
    return out


def compare_groups(a, b, unit: str, labels=("A", "B")) -> dict:
    """Welch t-test, Mann-Whitney U and Hedges' g between two independent groups."""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    out = {"labels": list(labels), "n": [int(a.size), int(b.size)], "unit": unit, "interpretation": ASSOCIATIONAL}
    if a.size < 2 or b.size < 2:
        return out | {"note": "fewer than two values in a group; no test run"}
    diff = float(a.mean() - b.mean())
    sp = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    j = 1 - 3 / (4 * (a.size + b.size) - 9)
    t = sps.ttest_ind(a, b, equal_var=False)
    u = sps.mannwhitneyu(a, b, alternative="two-sided")
    return out | {
        "mean_difference": diff,
        "hedges_g": float(diff / sp * j) if sp > 0 else None,
        "welch_t": float(t.statistic),
        "welch_p": float(t.pvalue),
        "mann_whitney_u": float(u.statistic),
        "mann_whitney_p": float(u.pvalue),
    }


def trend(x, y, unit_y: str, unit_x: str = "session index") -> dict:
    """Least-squares slope and Spearman correlation for longitudinal summaries."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    out = {"n": int(x.size), "unit": f"{unit_y} per {unit_x}", "interpretation": ASSOCIATIONAL}
    if x.size < 3:
        return out | {"note": "fewer than three points; no trend fitted"}
    lr = sps.linregress(x, y)
    rho = sps.spearmanr(x, y)
    return out | {"slope": float(lr.slope), "intercept": float(lr.intercept), "r": float(lr.rvalue), "p": float(lr.pvalue), "spearman_rho": float(rho.statistic), "spearman_p": float(rho.pvalue)}
