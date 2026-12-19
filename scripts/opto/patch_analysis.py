"""Per-patch pupil analysis for Claudius 2026-10-19 using the real DMD flash times.

usage: python -I patch_analysis.py <sci3990 root> <session output dir>
Reads only; writes into <session output dir>/patterns/.
"""
import sys, json, numpy as np, pandas as pd, scipy.io as sio, h5py
from pathlib import Path
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, outdir = Path(sys.argv[1]), Path(sys.argv[2])
dd = root / "daisuke_resources" / "19102026"
dest = outdir / "patterns"; dest.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
NPERM = 2000
RESP_WIN, BASE_WIN, FAST_WIN = (0.5, 1.5), (-0.25, 0.0), (0.0, 1.0)
HP_S = 10.0  # high-pass: subtract a centred 10 s running mean inside each block
log = {}

# ---------------- inputs
m = sio.loadmat(dd / "Claudius_2026-10-19_1_1.mat", squeeze_me=True, struct_as_record=False, variable_names=["packed"])["packed"]
e = m.expt
on, off, seq = e.stimTimes.onset, e.stimTimes.offset, e.stimSequence.seq.astype(int)
eyeT = e.eyeTimes
T, idx, amp = m.DMDOnsetTime.astype(float), m.mDMDidx.astype(int), m.mlaserAmp.astype(float)
with h5py.File(dd / "CCFBL_584x450pix_8x16patch_l_Claudius_randSeq1500.mat") as h:
    po = h["presentationOrder"][()].ravel().astype(int)
    i4 = h["image4OI"]
    check_k = list(range(0, 1500, 50))
    rand_imgs = np.nan_to_num(np.stack([i4[k].T for k in check_k]))  # -> (n, 450, 584)
plain = sio.loadmat(dd / "CCFBL_584x450pix_8x16patch_l_Claudius.mat", squeeze_me=True, struct_as_record=False)
P = np.nan_to_num(plain["image4OI"].astype(float))  # (450, 584, 118)
cam = plain["camImg"]
mmpp = float(cam.MmPerPixel)
breg = np.array(cam.bregmapix, float)   # (row, col)
lam = np.array(cam.lambdapix, float)
NP = P.shape[2]

# ---------------- what does DMDidx index?
Pf = P.reshape(-1, NP)
Pz = (Pf - Pf.mean(0)) / (Pf.std(0) + 1e-12)
match = []
for k, img in zip(check_k, rand_imgs):
    v = img.ravel(); v = (v - v.mean()) / (v.std() + 1e-12)
    r = (Pz * v[:, None]).mean(0)
    match.append(int(np.nanargmax(r)) + 1 == po[k])
log["randSeq_pattern_k_equals_plain_patch_presentationOrder_k"] = f"{sum(match)}/{len(match)} checked patterns"
# per-frame DMDidx vs per-flash list
log["flashes"] = int(len(T)); log["DMDidx_range"] = [int(idx.min()), int(idx.max())]
blocks = []
for t in range(len(on)):
    sel = np.where((T >= on[t] - 0.5) & (T <= off[t] + 0.5))[0]
    ii = idx[sel]
    first = (seq[t] - 1) * 500 + 1
    blocks.append(dict(trial=t + 1, seq=int(seq[t]), n=len(sel), sequential=bool(np.array_equal(ii, np.arange(first, first + 500)))))
log["each_block_presents_DMDidx_first..first+499_in_order"] = all(b["sequential"] and b["n"] == 500 for b in blocks)
patch = po[idx - 1]
log["events_per_patch_min_median_max"] = [int(x) for x in np.percentile(np.bincount(patch, minlength=NP + 1)[1:], [0, 50, 100])]

# time base
_ii = np.searchsorted(eyeT, T).clip(1, len(eyeT) - 1)
d_eye = np.minimum(np.abs(T - eyeT[_ii]), np.abs(T - eyeT[_ii - 1]))
log["DMDOnsetTime_distance_to_nearest_eyeTime_s_max"] = float(d_eye.max())
log["DMDOnsetTime_within_eyeTimes_range"] = bool(T.min() >= eyeT.min() and T.max() <= eyeT.max())
fr_change = np.where(np.diff(e.DMDidx) != 0)[0] + 1
log["per-frame expt.DMDidx changes"] = int(len(fr_change))
dts = np.diff(T)[np.diff(T) < 1]
log["flash_interval_s_median_min_max"] = [float(np.median(dts)), float(dts.min()), float(dts.max())]
log["flash_interval_mean_s"] = float(dts.mean())

# even spacing (coordinator's earlier assumption): on + k*0.254 from stimTimes.onset
even = np.empty_like(T)
for t in range(len(on)):
    sel = np.where((T >= on[t] - 0.5) & (T <= off[t] + 0.5))[0]
    even[sel] = on[t] + np.arange(len(sel)) * (127.0 / 500)
diff = T - even
log["real_minus_even_s"] = dict(median=float(np.median(diff)), median_abs=float(np.median(np.abs(diff))),
                                max_abs=float(np.abs(diff).max()), first_flash_after_stim_onset_s=float(np.median([T[(T >= o - .5)][0] - o for o in on])))
# drift relative to the first flash only
d2 = []
for t in range(len(on)):
    sel = np.where((T >= on[t] - 0.5) & (T <= off[t] + 0.5))[0]
    d2.append(T[sel] - (T[sel][0] + np.arange(len(sel)) * 0.254))
d2 = np.concatenate(d2)
log["real_minus_even_aligned_to_first_flash_s"] = dict(median_abs=float(np.median(np.abs(d2))), max_abs=float(np.abs(d2).max()))
amp_lv = np.round(amp, 1)
levels = np.unique(amp_lv)
log["laserAmp_levels_V"] = levels.tolist(); log["laserAmp_counts"] = [int((amp_lv == l).sum()) for l in levels]
# is amplitude tied to pattern?
amp_by_k = pd.DataFrame(dict(k=idx, a=amp_lv)).groupby("k").a.nunique()
log["amp_levels_per_DMDidx_median"] = float(amp_by_k.median())

# ---------------- pupil signal
fr = pd.read_csv(outdir / "right" / "frames.csv.gz", usecols=["t_s", "trial_diameter_px", "blink_lab", "fast_movement_candidate", "X_Position_filled", "Y_Position_filled"])
t_s = fr.t_s.to_numpy()
dia = fr.trial_diameter_px.to_numpy(float).copy(); dia[fr.blink_lab.to_numpy(bool)] = np.nan
fast = fr.fast_movement_candidate.to_numpy(bool).astype(float)
fs = 1 / np.median(np.diff(t_s)); hw = int(round(HP_S * fs / 2))
z = np.full_like(dia, np.nan)
for t in range(len(on)):
    s = (t_s >= on[t] - 3) & (t_s <= off[t] + 3)
    x = pd.Series(dia[s]).interpolate(limit_direction="both")
    hp = x - x.rolling(2 * hw + 1, center=True, min_periods=hw).mean()
    z[s] = ((hp - hp.mean()) / hp.std()).to_numpy()

def win_mean(sig, onsets, w):
    i0 = np.searchsorted(t_s, onsets + w[0]); i1 = np.searchsorted(t_s, onsets + w[1])
    cs = np.concatenate([[0], np.nancumsum(sig)]); cn = np.concatenate([[0], np.cumsum(~np.isnan(sig))])
    n = cn[i1] - cn[i0]
    return np.where(n > 0, (cs[i1] - cs[i0]) / np.maximum(n, 1), np.nan)

def event_metrics(onsets):
    resp = win_mean(z, onsets, RESP_WIN) - win_mean(z, onsets, BASE_WIN)
    fm = win_mean(fast, onsets, FAST_WIN) * fs * 60  # fast-movement frames per minute in 0-1 s
    return resp, fm

def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out

def perm_test(vals, lab, mask=None):
    ok = ~np.isnan(vals) if mask is None else (~np.isnan(vals) & mask)
    v, l = vals[ok], lab[ok]
    cnt = np.bincount(l, minlength=NP + 1)[1:].astype(float)
    obs = np.bincount(l, v, minlength=NP + 1)[1:] / np.maximum(cnt, 1) - v.mean()
    ge = np.zeros(NP)
    for _ in range(NPERM):
        pl = rng.permutation(l)
        nul = np.bincount(pl, v, minlength=NP + 1)[1:] / np.maximum(cnt, 1) - v.mean()
        ge += np.abs(nul) >= np.abs(obs)
    p = (ge + 1) / (NPERM + 1)
    return obs + v.mean(), cnt, p, bh(p)

resp, fm = event_metrics(T)
resp_even, _ = event_metrics(even)
mean_r, n_r, p_r, q_r = perm_test(resp, patch)
mean_f, _, p_f, q_f = perm_test(fm, patch)
_, _, p_e, q_e = perm_test(resp_even, patch)
top_amp = levels.max()
mean_hi, n_hi, p_hi, q_hi = perm_test(resp, patch, amp_lv == top_amp)

# patch geometry
rows, cols = np.mgrid[:P.shape[0], :P.shape[1]]
masks = P > 0.5
cen = np.array([[rows[masks[..., j]].mean(), cols[masks[..., j]].mean()] if masks[..., j].any() else [np.nan, np.nan] for j in range(NP)])
ap = (breg[0] - cen[:, 0]) * mmpp   # +anterior (lambda has larger row = posterior)
ml = (cen[:, 1] - breg[1]) * mmpp   # image-right of midline is +
summ = pd.DataFrame(dict(patch=np.arange(1, NP + 1), n_events=n_r.astype(int), centroid_row_px=cen[:, 0], centroid_col_px=cen[:, 1],
                         AP_mm_from_bregma=ap, ML_mm_from_bregma=ml, dist_mm_from_bregma=np.hypot(ap, ml),
                         mean_dz_pupil=mean_r, p_pupil=p_r, q_pupil=q_r,
                         fast_rate_per_min=mean_f, p_fast=p_f, q_fast=q_f,
                         p_pupil_even_spacing=p_e, q_pupil_even_spacing=q_e,
                         mean_dz_pupil_top_amp=mean_hi, n_top_amp=n_hi.astype(int), p_pupil_top_amp=p_hi, q_pupil_top_amp=q_hi))
summ.to_csv(dest / "patch_summary.csv", index=False)

# amplitude split (all patches pooled)
amp_rows = []
for l in levels:
    v = resp[(amp_lv == l) & ~np.isnan(resp)]
    w = stats.wilcoxon(v)
    amp_rows.append(dict(amp_V=float(l), n=len(v), mean_dz=float(v.mean()), sem=float(v.std(ddof=1) / np.sqrt(len(v))), wilcoxon_p=float(w.pvalue)))
kw = stats.kruskal(*[resp[(amp_lv == l) & ~np.isnan(resp)] for l in levels])
pd.DataFrame(amp_rows).to_csv(dest / "amp_split.csv", index=False)

res = dict(n_q05_pupil=int((q_r < .05).sum()), n_p05_pupil=int((p_r < .05).sum()),
           n_q05_fast=int((q_f < .05).sum()), n_p05_fast=int((p_f < .05).sum()),
           n_q05_pupil_even=int((q_e < .05).sum()), n_p05_pupil_even=int((p_e < .05).sum()),
           n_q05_pupil_top_amp=int((q_hi < .05).sum()), n_p05_pupil_top_amp=int((p_hi < .05).sum()),
           expected_p05_by_chance=round(NP * .05, 1), min_q_pupil=float(q_r.min()), min_q_fast=float(q_f.min()),
           amp_kruskal_p=float(kw.pvalue), amp_split=amp_rows,
           spearman_real_vs_even_patch_means=float(stats.spearmanr(mean_r, perm_test(resp_even, patch)[0]).correlation))
log["results"] = res
top = summ.sort_values("p_pupil").head(5)[["patch", "n_events", "AP_mm_from_bregma", "ML_mm_from_bregma", "mean_dz_pupil", "p_pupil", "q_pupil"]]
topf = summ.sort_values("p_fast").head(5)[["patch", "AP_mm_from_bregma", "ML_mm_from_bregma", "fast_rate_per_min", "p_fast", "q_fast"]]
log["top_pupil"] = top.round(4).to_dict("records"); log["top_fast"] = topf.round(4).to_dict("records")

# ---------------- figures
def patch_map(vals, sig_q, title, fname, cmap="RdBu_r", label=""):
    img = np.full(P.shape[:2], np.nan)
    for j in range(NP):
        img[masks[..., j]] = vals[j]
    lim = np.nanmax(np.abs(vals - (0 if cmap == "RdBu_r" else np.nanmedian(vals))))
    fig, ax = plt.subplots(figsize=(7, 5.6))
    if cmap == "RdBu_r":
        im = ax.imshow(img, cmap=cmap, vmin=-lim, vmax=lim)
    else:
        im = ax.imshow(img, cmap=cmap)
    for j in range(NP):
        if sig_q[j] < 0.05:
            ax.contour(masks[..., j], [0.5], colors="k", linewidths=1.5)
        elif sig_q[j] < 1 and summ.iloc[j]["p_pupil" if "pupil" in fname else "p_fast"] < 0.05:
            ax.contour(masks[..., j], [0.5], colors="0.4", linewidths=0.8, linestyles="--")
    ax.plot(breg[1], breg[0], "k+", ms=14, mew=2); ax.text(breg[1] + 6, breg[0] - 6, "bregma", fontsize=9)
    ax.plot(lam[1], lam[0], "kx", ms=10, mew=2); ax.text(lam[1] + 6, lam[0] - 6, "lambda", fontsize=9)
    sb = 1 / mmpp; ax.plot([20, 20 + sb], [P.shape[0] - 20] * 2, "k-", lw=3); ax.text(20, P.shape[0] - 28, "1 mm", fontsize=9)
    ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.8, label=label)
    fig.text(0.01, 0.01, "solid outline: q<0.05 (BH-FDR); dashed: p<0.05 uncorrected. Permutation test, 2000 label shuffles.", fontsize=7)
    fig.tight_layout(); fig.savefig(dest / fname, dpi=150); plt.close(fig)

patch_map(mean_r, q_r, f"Claudius 2026-10-19: pupil response per DMD patch (real flash times)\nmean dz, {RESP_WIN[0]}-{RESP_WIN[1]} s minus {BASE_WIN[0]}-0 s; {res['n_q05_pupil']} patches q<0.05, {res['n_p05_pupil']} p<0.05 (chance {NP*.05:.1f})",
          "map_pupil_response.png", label="pupil dz (detrended z)")
patch_map(mean_f, q_f, f"Fast eye movements 0-1 s after flash, per patch\n{res['n_q05_fast']} patches q<0.05, {res['n_p05_fast']} p<0.05",
          "map_fast_movement.png", cmap="viridis", label="fast-movement frames / min")

# event-triggered average
lags = np.arange(-1.0, 3.0 + 1e-9, 1 / fs)
def eta(onsets):
    ii = np.searchsorted(t_s, onsets)[:, None] + np.round(lags * fs).astype(int)[None, :]
    ok = (ii >= 0).all(1) & (ii < len(t_s)).all(1)
    seg = z[ii[ok]]
    seg = seg - np.nanmean(seg[:, (lags >= BASE_WIN[0]) & (lags <= 0)], 1, keepdims=True)
    return np.nanmean(seg, 0), np.nanstd(seg, 0) / np.sqrt(ok.sum())
fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
mu, se = eta(T); axs[0].plot(lags, mu, "k"); axs[0].fill_between(lags, mu - se, mu + se, color="k", alpha=.2)
# random-time control
ctrl = rng.uniform(on.min() + 5, off.max() - 5, len(T)); mu_c, se_c = eta(ctrl)
axs[0].plot(lags, mu_c, color="0.6", ls="--", label="random times"); axs[0].legend(fontsize=8)
axs[0].set_title(f"All {len(T)} flashes (real onsets)")
cols_ = plt.cm.plasma(np.linspace(0, .85, len(levels)))
for l, c in zip(levels, cols_):
    mu, se = eta(T[amp_lv == l]); axs[1].plot(lags, mu, color=c, label=f"{l:.1f} V"); axs[1].fill_between(lags, mu - se, mu + se, color=c, alpha=.15)
axs[1].legend(fontsize=8); axs[1].set_title(f"By laser amplitude (Kruskal-Wallis p={kw.pvalue:.2f})")
for j, c in zip(top.patch.values[:3], ["C0", "C1", "C2"]):
    mu, se = eta(T[patch == j]); axs[2].plot(lags, mu, color=c, label=f"patch {j} (q={q_r[j-1]:.2f})"); axs[2].fill_between(lags, mu - se, mu + se, color=c, alpha=.15)
axs[2].legend(fontsize=8); axs[2].set_title("Top 3 patches by p")
for a in axs:
    a.axvspan(*RESP_WIN, color="orange", alpha=.1); a.axvspan(*BASE_WIN, color="0.5", alpha=.1); a.axvline(0, color="k", lw=.6); a.axhline(0, color="k", lw=.4)
    a.set_xlabel("time from flash onset (s)")
axs[0].set_ylabel("pupil dz (detrended z, baseline-subtracted)")
fig.suptitle("Claudius 2026-10-19: flash-triggered pupil diameter (4 Hz flashes, so windows overlap later flashes)", fontsize=10)
fig.tight_layout(); fig.savefig(dest / "eta_pupil.png", dpi=150); plt.close(fig)

(dest / "analysis_log.json").write_text(json.dumps(log, indent=1, default=float))
print(json.dumps(log, indent=1, default=float))

