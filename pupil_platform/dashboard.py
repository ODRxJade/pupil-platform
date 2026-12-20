"""Web dashboard (Streamlit): Intake -> Analysis -> Results -> Statistics, plus the session registry."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from pupil_platform import __version__
from pupil_platform.cli import default_model_dir, paths
from pupil_platform.session import load_session, validate_session, write_session_yaml
from pupil_platform.settings import AnalysisSettings

st.set_page_config(page_title="Pupil platform", layout="wide")
P = paths()
DEFAULTS = AnalysisSettings()


def face_settings_editor(folder: Path, sess) -> None:
    """Facemap stage: switch it on and draw the face regions for motion SVD (writes ``face:`` in session.yaml)."""
    from pupil_platform.face import FaceSettings, facemap_available
    with st.expander("Facemap face motion (whisker pad, snout, mouth…)"):
        if not facemap_available():
            st.info("Facemap is not installed in this environment. It is included in the `full` Docker image.")
        fs = FaceSettings.from_dict(sess.face)
        video = next((e.video for e in sess.eyes.values() if e.video), None)
        c = st.columns(4)
        enabled = c[0].checkbox("Run Facemap", value=fs.enabled, key="fm_on")
        kp = c[1].checkbox("Face keypoints", value=fs.keypoints, key="fm_kp",
                           help="Facemap's keypoint network (eye corners, nose, whiskers, mouth). "
                                "Trained on side-view face cameras: check the overlay in the Viewer.")
        ncomp = c[2].number_input("SVD components kept", 1, 100, fs.svd_components, key="fm_k")
        sbin = c[3].number_input("Spatial binning", 1, 16, fs.sbin, key="fm_sbin")
        st.caption("Face regions in original video pixels. Leave empty to use the whole frame.")
        rois = pd.DataFrame([r.__dict__ for r in fs.rois] or [], columns=["name", "x", "y", "w", "h"])
        rois = st.data_editor(rois, num_rows="dynamic", key="fm_rois", use_container_width=True,
                              column_config={"name": st.column_config.TextColumn(required=True)})
        if video is not None:
            try:
                from pupil_platform.video import grab_frame
                img = grab_frame(video, 0)
                if img is not None:
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(6, 6 * img.shape[0] / img.shape[1]))
                    ax.imshow(img, cmap="gray")
                    for _, r in rois.dropna().iterrows():
                        ax.add_patch(plt.Rectangle((r.x, r.y), r.w, r.h, fill=False, lw=2, color="#f47230"))
                        ax.text(r.x + 4, r.y + 16, str(r["name"]), color="#f47230", fontsize=9)
                    ax.set_axis_off()
                    st.pyplot(fig, use_container_width=False)
                    st.caption(f"Frame 0 of {video.name}: {img.shape[1]} × {img.shape[0]} px")
            except Exception as e:  # noqa: BLE001
                st.caption(f"Could not read a frame: {e}")
        if st.button("Save Facemap settings", key="fm_save"):
            cfg = yaml.safe_load((folder / "session.yaml").read_text()) if (folder / "session.yaml").exists() else {}
            cfg = cfg or {"name": folder.name}
            cfg["face"] = dict(enabled=bool(enabled), keypoints=bool(kp), svd_components=int(ncomp), sbin=int(sbin),
                               rois=[dict(name=str(r["name"]), x=int(r.x), y=int(r.y), w=int(r.w), h=int(r.h))
                                     for _, r in rois.dropna().iterrows()])
            write_session_yaml(folder, cfg)
            st.success("Saved. Facemap runs with the next analysis of this session.")


def viewer_url(session: str | None = None, eye: str | None = None) -> str:
    from pupil_platform.viewer_server import start_background
    port = start_background(P["outputs"])
    host = "localhost"
    try:
        host = (st.context.headers.get("Host") or "localhost").split(":")[0]
    except Exception:  # noqa: BLE001
        pass
    q = "&".join(f"{k}={v}" for k, v in (("session", session), ("eye", eye)) if v)
    return f"http://{host}:{port}/" + (f"?{q}" if q else "")


# ------------------------------------------------------------------ helpers --
def inbox_sessions() -> list[str]:
    return sorted(p.name for p in P["inbox"].iterdir() if p.is_dir() and not p.name.startswith("."))


def output_sessions() -> list[str]:
    return sorted(p.parent.name for p in P["outputs"].glob("*/manifest.json"))


def status_of(name: str) -> dict:
    f = P["outputs"] / name / "status.json"
    return json.loads(f.read_text()) if f.exists() else {}


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s.strip()).strip("_")


def save_upload(upload, folder: Path, name: str | None = None) -> Path:
    dest = folder / (name or upload.name)
    with open(dest, "wb") as fh:
        while chunk := upload.read(16 * 1024 * 1024):
            fh.write(chunk)
    return dest


def show_report(rep: dict) -> None:
    if rep["ok"]:
        st.success("Inputs look good. Go to **2 · Analysis** to run.")
    for e in rep["errors"]:
        st.error(e)
    for w in rep["warnings"]:
        st.warning(w)
    if "stimulus" in rep:
        s = rep["stimulus"]
        c = st.columns(4)
        c[0].metric("Trials", s["trials"])
        c[1].metric("Stimulus ids", s["n_stimulus_ids"])
        c[2].metric("Camera timestamps", f"{s['timestamps']:,}" if s["timestamps"] else "none")
        c[3].metric("Camera rate", f"{s['timestamp_rate_hz']:.2f} Hz" if s["timestamp_rate_hz"] else "n/a")
        st.caption(f"Stimuli: {', '.join(map(str, s['stimulus_ids']))} · median duration {s['median_duration_s']:.2f} s")
    if rep["eyes"]:
        st.dataframe(pd.DataFrame(rep["eyes"]).T, use_container_width=True)


# ------------------------------------------------------------------ sidebar --
st.sidebar.title("Pupil platform")
st.sidebar.caption(f"v{__version__} · data folder `{P['root']}`")
model_dir = default_model_dir()
st.sidebar.markdown("**DeepLabCut model:** " + (f"`{model_dir.name}`" if model_dir else
                    "none found in `data/models` (landmark files still work)"))
try:
    import tensorflow as tf  # noqa: F401
    gpus = tf.config.list_physical_devices("GPU")
    st.sidebar.markdown(f"**Compute:** {'GPU: ' + str(len(gpus)) if gpus else 'CPU only'}")
except Exception:  # noqa: BLE001
    st.sidebar.markdown("**Compute:** analysis only (no DeepLabCut in this image)")

tabs = st.tabs(["1 · Intake", "2 · Analysis", "3 · Results", "4 · Viewer", "5 · Statistics", "Sessions"])

# ------------------------------------------------------------------- intake --
with tabs[0]:
    st.header("Intake: what files the analysis needs")
    st.markdown(
        "Each session needs **one MATLAB file** (stimulus onset/offset and camera timestamps, "
        "`packed.expt`) and, **per eye**, either the **eye video** (DeepLabCut runs on it) or a "
        "**landmark file** you already have. Left and right eye are optional each; give at least one.\n\n"
        "Large videos: copying them straight into `data/inbox/<session>/` is faster than uploading here. "
        "Name them with `left` / `right` in the file name and they are picked up automatically.")
    mode = st.radio("Session", ["New session (upload files)", "Existing folder in data/inbox"], horizontal=True)
    if mode.startswith("New"):
        with st.form("new_session"):
            c = st.columns(3)
            name = c[0].text_input("Session name", placeholder="Claudius_2026-10-19")
            animal = c[1].text_input("Animal")
            date = c[2].date_input("Recording date", value=None)
            mat = st.file_uploader("MATLAB file (.mat) with stimulus timing", type=["mat"])
            stim_csv = st.file_uploader("…or a stimulus CSV (stim_onset, stim_offset, stimulus_id)", type=["csv"])
            c = st.columns(2)
            with c[0]:
                st.subheader("Left eye")
                lv = st.file_uploader("Left eye video", type=["mj2", "avi", "mp4", "mov", "mkv"], key="lv")
                ll = st.file_uploader("Left eye landmarks (optional, skips DeepLabCut)", type=["csv", "h5"], key="ll")
            with c[1]:
                st.subheader("Right eye")
                rv = st.file_uploader("Right eye video", type=["mj2", "avi", "mp4", "mov", "mkv"], key="rv")
                rl = st.file_uploader("Right eye landmarks (optional)", type=["csv", "h5"], key="rl")
            labels = st.text_area("Stimulus labels (optional, one `id: label` per line)",
                                  placeholder="1: patterns_1-500\n2: patterns_501-1000")
            notes = st.text_input("Notes")
            submitted = st.form_submit_button("Save session and check inputs", type="primary")
        if submitted:
            sname = safe_name(name)
            if not sname:
                st.error("Give the session a name.")
            elif not (mat or stim_csv):
                st.error("Add the MATLAB file (or a stimulus CSV).")
            elif not any([lv, ll, rv, rl]):
                st.error("Add at least one eye video or landmark file.")
            else:
                folder = P["inbox"] / sname
                folder.mkdir(parents=True, exist_ok=True)
                cfg: dict = {"name": sname, "animal": animal or None, "date": str(date) if date else None,
                             "notes": notes or None, "eyes": {}}
                with st.spinner("Saving files…"):
                    cfg["stimulus"] = save_upload(mat or stim_csv, folder).name
                    for eye, v, lm in (("left", lv, ll), ("right", rv, rl)):
                        if v or lm:
                            e = {}
                            if v:
                                e["video"] = save_upload(v, folder, f"{eye}_{v.name}" if eye not in v.name.lower() else None).name
                            if lm:
                                e["landmarks"] = save_upload(lm, folder, f"{eye}_{lm.name}" if eye not in lm.name.lower() else None).name
                            cfg["eyes"][eye] = e
                lab = {}
                for line in labels.splitlines():
                    if ":" in line:
                        k, v2 = line.split(":", 1)
                        lab[k.strip()] = v2.strip()
                if lab:
                    cfg["stimulus_labels"] = lab
                write_session_yaml(folder, {k: v for k, v in cfg.items() if v is not None})
                st.session_state["selected"] = sname
                with st.spinner("Checking inputs…"):
                    show_report(validate_session(load_session(folder)))
    else:
        names = inbox_sessions()
        if not names:
            st.info("No folders in `data/inbox` yet.")
        else:
            sel = st.selectbox("Folder", names, key="intake_sel")
            folder = P["inbox"] / sel
            st.caption("Files: " + ", ".join(p.name for p in sorted(folder.iterdir()) if p.is_file()))
            sess = load_session(folder)
            if st.button("Check inputs", type="primary"):
                with st.spinner("Reading the MAT file and probing videos…"):
                    show_report(validate_session(sess))
            with st.expander("Edit eye assignment / metadata (writes session.yaml)"):
                files = [""] + [p.name for p in sorted(folder.iterdir()) if p.is_file()]
                cfg = yaml.safe_load((folder / "session.yaml").read_text()) if (folder / "session.yaml").exists() else {}
                cfg = cfg or {}
                with st.form("edit_yaml"):
                    c = st.columns(3)
                    animal = c[0].text_input("Animal", cfg.get("animal") or "")
                    date = c[1].text_input("Date", str(cfg.get("date") or ""))
                    stim = c[2].selectbox("Stimulus file", files, index=files.index(sess.stimulus_file.name)
                                          if sess.stimulus_file and sess.stimulus_file.name in files else 0)
                    eyes_cfg = {}
                    cols = st.columns(2)
                    for col, eye in zip(cols, ("left", "right")):
                        ei = sess.eyes.get(eye)
                        with col:
                            st.markdown(f"**{eye.capitalize()} eye**")
                            vv = st.selectbox(f"{eye} video", files, key=f"{eye}_v",
                                              index=files.index(ei.video.name) if ei and ei.video and ei.video.name in files else 0)
                            ll2 = st.selectbox(f"{eye} landmarks", files, key=f"{eye}_l",
                                               index=files.index(ei.landmarks.name) if ei and ei.landmarks and ei.landmarks.name in files else 0)
                            crop = st.text_input(f"{eye} crop x,y,w,h (optional; empty = automatic)", key=f"{eye}_c",
                                                 value=",".join(map(str, ei.crop)) if ei and ei.crop else "")
                            if vv or ll2:
                                e = {}
                                if vv:
                                    e["video"] = vv
                                if ll2:
                                    e["landmarks"] = ll2
                                if crop.strip():
                                    e["crop"] = [int(x) for x in crop.split(",")]
                                eyes_cfg[eye] = e
                    if st.form_submit_button("Save session.yaml"):
                        cfg.update({"name": cfg.get("name") or sel, "animal": animal or None, "date": date or None,
                                    "stimulus": stim or None, "eyes": eyes_cfg})
                        write_session_yaml(folder, {k: v for k, v in cfg.items() if v is not None})
                        st.success("Saved.")
            face_settings_editor(folder, sess)

# ----------------------------------------------------------------- analysis --
with tabs[1]:
    st.header("Analysis")
    names = inbox_sessions()
    if not names:
        st.info("Add a session in **1 · Intake** first.")
    else:
        idx = names.index(st.session_state["selected"]) if st.session_state.get("selected") in names else 0
        sel = st.selectbox("Session", names, index=idx, key="an_sel")
        sess = load_session(P["inbox"] / sel)
        eyes_avail = list(sess.eyes)
        need_dlc = [e for e, ei in sess.eyes.items() if not ei.landmarks]
        st.markdown(f"Eyes: **{', '.join(eyes_avail) or 'none'}** · DeepLabCut needed for: "
                    f"**{', '.join(need_dlc) or 'none (landmarks supplied)'}**")
        with st.form("settings"):
            c = st.columns(4)
            eyes_sel = c[0].multiselect("Eyes", eyes_avail, default=eyes_avail)
            device = c[1].selectbox("Compute", ["auto", "gpu", "cpu"], help="auto uses the GPU when one is visible")
            pcut = c[2].number_input("Likelihood cutoff", 0.0, 1.0, DEFAULTS.pcutoff, 0.05)
            dmeth = c[3].selectbox("Diameter for trial analysis", ["lab_vertical", "mean_axes"],
                                   help="lab_vertical = measure_pupil.py height; mean_axes = mean of both pupil axes")
            c = st.columns(4)
            base = c[0].number_input("Baseline before onset (s)", 0.1, 60.0, DEFAULTS.baseline_s, 0.5)
            post = c[1].number_input("Show after offset (s)", 0.0, 60.0, DEFAULTS.post_s, 0.5)
            rstart = c[2].number_input("Response window start (s after onset)", 0.0, 600.0, 0.0, 0.5)
            rend = c[3].number_input("Response window end (s, 0 = stimulus offset)", 0.0, 600.0, 0.0, 0.5)
            c = st.columns(4)
            k = c[0].number_input("Fast-movement threshold (SD)", 1.0, 20.0, DEFAULTS.threshold_sd, 0.5)
            gap = c[1].number_input("Max gap to interpolate (frames)", 0, 30, DEFAULTS.max_interpolation_gap)
            minvalid = c[2].number_input("Min valid fraction per trial", 0.0, 1.0, DEFAULTS.min_valid_fraction, 0.05)
            fps = c[3].number_input("Fallback fps (only if no timestamps)", 0.0, 1000.0, 0.0)
            autocrop = st.checkbox("Automatic eye crop when no crop is set (about 9x faster DeepLabCut)",
                                   value=DEFAULTS.auto_crop)
            go = st.form_submit_button("Run analysis", type="primary")
        cur = status_of(sel)
        if go:
            if cur.get("state") == "running" and time.time() - os.path.getmtime(P["outputs"] / sel / "status.json") < 600:
                st.warning("This session is already running.")
            elif need_dlc and not model_dir and any(e in eyes_sel for e in need_dlc):
                st.error("DeepLabCut is needed but no model is in `data/models`. Add the model folder "
                         "(pose_cfg.yaml + snapshot files) or supply landmark files.")
            else:
                overrides = dict(device=device, pcutoff=pcut, diameter_method=dmeth, baseline_s=base, post_s=post,
                                 response_start_s=rstart, response_end_s=rend or None, threshold_sd=k,
                                 max_interpolation_gap=int(gap), min_valid_fraction=minvalid, fps_fallback=fps or None,
                                 auto_crop=autocrop)
                out = P["outputs"] / sel
                out.mkdir(parents=True, exist_ok=True)
                (out / "status.json").write_text(json.dumps({"state": "running", "step": "Starting", "progress": 0}))
                cmd = [sys.executable, "-m", "pupil_platform.cli", "run", sel, "--settings", json.dumps(overrides)]
                for e in eyes_sel:
                    cmd += ["--eye", e]
                with open(out / "worker.log", "w") as log:
                    subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                     env={**os.environ, "PUPIL_DATA": str(P["root"])})
                time.sleep(1.0)
                cur = status_of(sel)
        if cur:
            state = cur.get("state")
            st.progress(min(1.0, cur.get("progress", 0.0)), text=f"{state}: {cur.get('step', '')}  "
                        f"{cur.get('step_detail', '')}")
            if state == "failed":
                st.error(cur.get("error"))
                log = P["outputs"] / sel / "run.log"
                if log.exists():
                    st.code(log.read_text()[-4000:])
            elif state == "succeeded":
                st.success("Finished. See **3 · Results** and **4 · Statistics**.")
            elif state == "running":
                time.sleep(2)
                st.rerun()

# ------------------------------------------------------------------ results --
def pick_result(key: str):
    names = output_sessions()
    if not names:
        st.info("No results yet.")
        return None, None, None
    c = st.columns([3, 1])
    idx = names.index(st.session_state["selected"]) if st.session_state.get("selected") in names else 0
    sel = c[0].selectbox("Session", names, index=idx, key=f"{key}_sess")
    man = json.loads((P["outputs"] / sel / "manifest.json").read_text())
    eyes = list(man.get("eyes", {}))
    if not eyes:
        st.error(f"This run did not finish: {man.get('error')}")
        return sel, None, man
    eye = c[1].radio("Eye", eyes, horizontal=True, key=f"{key}_eye")
    return sel, eye, man


with tabs[2]:
    st.header("Results")
    sel, eye, man = pick_result("res")
    if eye:
        out = P["outputs"] / sel
        summ = json.loads((out / eye / "summary.json").read_text())
        s, q = summ["summary"], summ["quality"]
        c = st.columns(6)
        c[0].metric("Frames", f"{s['frames']:,}")
        c[1].metric("Duration", f"{s['duration_s'] / 60:.1f} min")
        c[2].metric("Median diameter", f"{s['median_diameter_lab_px' if s.get('diameter_used_for_trials') == 'lab_vertical' else 'median_pupil_diameter_px']:.1f} px")
        c[3].metric("Blinks", f"{s['blink_episodes']}")
        c[4].metric("Fast-movement events", f"{s['fast_movement_candidate_events']}")
        c[5].metric("Trials used", f"{s['trials_included']}/{s['trials']}")
        st.caption(f"Time base: {q['dt_source']} · centre missing {q['originally_missing']} frames, "
                   f"{q['interpolated']} interpolated · landmarks: {summ['provenance'].get('landmarks')}")
        cr = summ["provenance"].get("crop")
        if cr:
            where = ",".join(map(str, cr["crop"])) if cr.get("crop") else "full frame"
            why = f": {cr['reason']}" if cr.get("reason") else ""
            st.caption(f"Eye crop: {where} ({cr.get('source')}{why})")
        for w in summ.get("warnings", []):
            st.warning(w)
        c = st.columns(3)
        xl = out / eye / f"{sel}_{eye}_pupil.xlsx"
        if xl.exists():
            c[0].download_button(f"Excel: {eye} eye (all frames, landmarks, trials, stats)", xl.read_bytes(),
                                 file_name=xl.name)
        sx = out / f"{sel}_summary.xlsx"
        if sx.exists():
            c[1].download_button("Excel: session summary", sx.read_bytes(), file_name=sx.name)
        z = out / f"{sel}_results.zip"
        if z.exists():
            c[2].download_button("Everything (zip)", z.read_bytes(), file_name=z.name)

        st.subheader("Interactive trace")
        import plotly.graph_objects as go
        frames = pd.read_csv(out / eye / "frames.csv.gz",
                             usecols=["t_s", "X_Position", "Y_Position", "trial_diameter_px", "diameter_lab_px",
                                      "pupil_diameter_px", "resultant_v_sg", "eye_openness"])
        trials = pd.read_csv(out / eye / "trials.csv")
        labels = {"trial_diameter_px": "Pupil diameter used for trials (px)", "X_Position": "Pupil centre X (px)",
                  "Y_Position": "Pupil centre Y (px)", "diameter_lab_px": "Diameter, lab measure_pupil rule (px)",
                  "pupil_diameter_px": "Diameter, mean of both axes (px)", "resultant_v_sg": "Pupil-centre speed (px/s)",
                  "eye_openness": "Eye openness (eyelid aperture / width)"}
        var = st.selectbox("Signal", list(labels), format_func=labels.get)
        step = max(1, len(frames) // 40000)
        f2 = frames.iloc[::step]
        fig = go.Figure(go.Scattergl(x=f2.t_s, y=f2[var], mode="lines", line=dict(width=1, color="#257de0"),
                                     name=var, hovertemplate="%{x:.2f} s<br>%{y:.2f}<extra></extra>"))
        for _, tr in trials.iterrows():
            fig.add_vrect(x0=tr.stim_onset, x1=tr.stim_offset, fillcolor="#cfe3fa", opacity=0.35, line_width=0)
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Time (s)", yaxis_title=labels[var],
                          plot_bgcolor="white", hovermode="x")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Figures")
        pngs = sorted((out / eye / "plots").glob("*.png"))
        for p in pngs:
            st.image(str(p), caption=p.stem, use_container_width=True)

        st.subheader("Trials")
        st.dataframe(trials, use_container_width=True, height=300)

# ------------------------------------------------------------------- viewer --
with tabs[3]:
    st.header("Viewer: video, landmarks and traces in sync")
    sel, eye, man = pick_result("view")
    if eye:
        vdir = P["outputs"] / sel / eye / "viewer"
        if not (vdir / "meta.json").exists():
            st.info("This session was analysed before the viewer existed.")
            if st.button("Build the viewer for this session (makes the video preview)", type="primary"):
                from pupil_platform.viewer_tools import rebuild
                with st.spinner("Writing the video preview and viewer data…"):
                    for line in rebuild(P["inbox"], P["outputs"], sel):
                        st.write(line)
                st.rerun()
        else:
            url = viewer_url(sel, eye)
            st.caption(f"Space plays, arrow keys step a frame, click a trace to jump. "
                       f"[Open the viewer in its own tab]({url}).")
            import streamlit.components.v1 as components
            components.iframe(url, height=980, scrolling=True)

# --------------------------------------------------------------- statistics --
with tabs[4]:
    st.header("Statistics")
    sel, eye, man = pick_result("stats")
    if eye:
        out = P["outputs"] / sel
        st.markdown("Response per trial = mean diameter in the response window vs the baseline before onset, "
                    "as % of baseline. Trials with too little valid data are excluded.")
        st.subheader("Per stimulus")
        st.dataframe(pd.read_csv(out / eye / "stimulus_stats.csv"), use_container_width=True)
        st.subheader("Session tests")
        st.dataframe(pd.read_csv(out / eye / "tests.csv"), use_container_width=True)
        p = out / eye / "plots" / "05_stats_response_by_stimulus.png"
        if p.exists():
            st.image(str(p))
        if (out / "left_vs_right.csv").exists():
            st.subheader("Left vs right eye")
            st.dataframe(pd.read_csv(out / "left_vs_right.csv"), use_container_width=True)
            st.image(str(out / "left_vs_right.png"))
        st.caption("Trials within one session are not independent biological replicates; "
                   "p-values describe this session only.")

# ----------------------------------------------------------------- sessions --
with tabs[5]:
    st.header("Sessions")
    from pupil_platform.store import list_sessions, reindex
    if st.button("Rebuild index from output folders"):
        reindex(P["db"], P["outputs"])
    df = list_sessions(P["db"])
    if df.empty:
        st.info("No analysed sessions yet.")
    else:
        st.dataframe(df, use_container_width=True)
        import sqlite3
        with sqlite3.connect(P["db"]) as con:
            m = pd.read_sql_query("SELECT * FROM eye_results", con)
        if len(m):
            st.subheader("Across sessions")
            measure = st.selectbox("Measure", sorted(m.measure.unique()),
                                   index=sorted(m.measure.unique()).index("median_pupil_diameter_px")
                                   if "median_pupil_diameter_px" in set(m.measure) else 0)
            st.dataframe(m[m.measure == measure].pivot(index="session", columns="eye", values="value"),
                         use_container_width=True)
