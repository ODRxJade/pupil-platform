"""End-to-end run of one session.

inputs -> DeepLabCut landmarks (backbone pd_pose_job) -> backbone ``run_offline_analysis``
(geometry, cleaning, SG kinematics, threshold, stimulus alignment, legacy trial summaries,
blinks/tracking loss) -> lab measure_pupil measures -> pupil responses per trial ->
statistics -> Excel + plots, per eye, then left-vs-right.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import shutil
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__, export, plots, store
from .backbone.adapters.metadata import MatlabPackedMetadata
from .backbone.science.geometry import GeometrySettings
from .backbone.science.kinematics import KinematicsSettings
from .backbone.science.pipeline import AnalysisSettings as BackboneSettings
from .backbone.science.pipeline import run_offline_analysis
from .io_landmarks import read_landmarks
from . import viewer_data
from .face import FaceSettings, analyse_face, facemap_available
from .io_matlab import StimulusInfo, read_matlab, read_stimulus_csv, read_timestamps_csv
from .pupil import blink_episodes, lab_measures
from .autocrop import low_confidence_frames
from .session import Session, load_session
from .settings import AnalysisSettings
from .stats import between_eyes, per_eye_stats
from .trials import aligned_matrix, pupil_responses, relative_time_grid


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class Status:
    """Writes ``status.json`` so the dashboard can follow a running job."""

    def __init__(self, out: Path):
        self.path = out / "status.json"
        self.log = out / "run.log"
        self.data: dict[str, Any] = {"state": "running", "step": "", "progress": 0.0, "started": _now()}

    def update(self, step: str | None = None, progress: float | None = None, **kw) -> None:
        if step is not None:
            self.data["step"] = step
            with open(self.log, "a") as fh:
                fh.write(f"[{_now()}] {step}\n")
        if progress is not None:
            self.data["progress"] = round(float(progress), 4)
        self.data.update(kw)
        self.data["updated"] = _now()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str))
        tmp.replace(self.path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def load_stimulus(sess: Session) -> StimulusInfo:
    """Stimulus timing + camera timestamps.

    Default MAT layout goes through the backbone's ``MatlabPackedMetadata`` (verified on
    Caligula); custom field paths, v7.3 files and CSV tables use ``io_matlab``.
    """
    if sess.stimulus_file is None:  # tracking only: pupil/eyelid/face measures, no trial alignment
        t = read_timestamps_csv(sess.timestamps_file) if sess.timestamps_file and sess.timestamps_file.exists() else None
        empty = pd.DataFrame({"trial_number": pd.Series(dtype=int), "stimulus_id": pd.Series(dtype=str),
                              "stim_onset": pd.Series(dtype=float), "stim_offset": pd.Series(dtype=float)})
        return StimulusInfo(eye_times=t, trials=empty, source="none (tracking only)",
                            warnings=["No stimulus file: tracking only (no trials, trial statistics or trial plots)."])
    info = None
    if sess.stimulus_file.suffix.lower() == ".mat" and not sess.matlab_fields:
        try:
            md = MatlabPackedMetadata(sess.stimulus_file).load()
            tr = md.stimuli.rename(columns={"onset_s": "stim_onset", "offset_s": "stim_offset"})
            tr.insert(0, "trial_number", np.arange(1, len(tr) + 1))
            tr["stimulus_id"] = tr.stimulus_id.map(lambda v: str(v))
            info = StimulusInfo(eye_times=md.eye_timestamps, trials=tr[["trial_number", "stimulus_id", "stim_onset",
                                                                        "stim_offset"]],
                                source=f"backbone MatlabPackedMetadata ({sess.stimulus_file.name})")
        except Exception:  # noqa: BLE001 - fall back to the configurable reader
            info = None
    if info is None:
        info = (read_matlab(sess.stimulus_file, sess.matlab_fields) if sess.stimulus_file.suffix.lower() == ".mat"
                else read_stimulus_csv(sess.stimulus_file))
    if info.eye_times is None and sess.timestamps_file and sess.timestamps_file.exists():
        info.eye_times = read_timestamps_csv(sess.timestamps_file)
    if sess.stimulus_labels:
        info.trials["stimulus_id"] = info.trials.stimulus_id.map(lambda v: sess.stimulus_labels.get(str(v), v))
    return info


def backbone_settings(s: AnalysisSettings, dt_mode: str) -> BackboneSettings:
    return BackboneSettings(
        dt_mode=dt_mode, threshold_k_sd=s.threshold_sd,
        kinematics=KinematicsSettings(max_interpolation_gap_frames=s.max_interpolation_gap,
                                      sg_window_length=s.sg_window, sg_polyorder=s.sg_polyorder),
        geometry=GeometrySettings(likelihood_threshold=s.pcutoff, diameter_method="mean_axes"))


def analyse_eye(sess: Session, eye: str, stim: StimulusInfo, s: AnalysisSettings, out: Path,
                models_dir: Path | None, status: Status, p0: float, p1: float) -> dict[str, Any]:
    ei = sess.eyes[eye]
    out.mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)
    warnings: list[str] = []
    provenance: dict[str, Any] = {}

    # ---- 1. landmarks (DeepLabCut, via the backbone's pose job) ---------------
    video_frames = None
    if ei.landmarks:
        status.update(f"{eye} eye: reading landmarks {ei.landmarks.name}", p0)
        lm = read_landmarks(ei.landmarks)
        provenance["landmarks"] = f"supplied file {ei.landmarks.name}"
    elif ei.video:
        lm_path = out / "landmarks.csv"
        if lm_path.exists():
            status.update(f"{eye} eye: reusing landmarks from an earlier run", p0)
            provenance["landmarks"] = "DeepLabCut, earlier run of this session (landmarks.csv reused)"
            # Keep the crop of that run, so landmarks outside it (e.g. the nose) are not counted as low confidence.
            if (out / "inference.json").exists():
                provenance["inference"] = json.loads((out / "inference.json").read_text())
            elif ei.crop or s.crop:
                provenance["crop"] = dict(crop=list(ei.crop or s.crop), source="session.yaml" if ei.crop else "settings")
        else:
            from .inference import run_inference
            if models_dir is None:
                raise ValueError("DeepLabCut is needed for this eye but no model folder is in data/models")
            span = (p1 - p0) * 0.8

            def prog(i, n, fps):
                status.update(progress=p0 + span * i / n,
                              step_detail=f"frame {i:,}/{n:,}" + (f" ({fps:.1f} fps)" if fps else ""))

            crop = ei.crop or s.crop
            if crop:
                provenance["crop"] = dict(crop=list(crop), source="session.yaml" if ei.crop else "settings")
            elif s.auto_crop:
                from .inference import choose_crop
                status.update(f"{eye} eye: finding the eye for an automatic crop", p0)
                ac = choose_crop(ei.video, models_dir, device=s.device)
                crop = ac["crop"]
                provenance["crop"] = dict(ac, crop=list(crop) if crop else None, source="automatic")
                if crop is None:
                    warnings.append(f"Automatic eye crop not used: {ac['reason']}. Set a crop for this eye to "
                                    f"speed DeepLabCut up.")
            status.update(f"{eye} eye: DeepLabCut on {ei.video.name} (compute: {s.device}"
                          f"{', crop ' + ','.join(map(str, crop)) if crop else ', full frame'})", p0)
            info = run_inference(ei.video, models_dir, lm_path, device=s.device, batch_size=s.batch_size,
                                 crop=crop, progress=prog)
            provenance["landmarks"] = "DeepLabCut inference in this platform (backbone pd_pose_job)"
            provenance["inference"] = info
            (out / "inference.json").write_text(json.dumps(info, indent=1, default=_json_default))
            video_frames = info["frames"]
        lm = read_landmarks(lm_path)
    else:
        raise ValueError(f"{eye} eye has neither a video nor a landmark file")
    p_mid = p0 + (p1 - p0) * (0.8 if not ei.landmarks else 0.0)

    # ---- 2. backbone offline analysis ----------------------------------------
    status.update(f"{eye} eye: backbone analysis (geometry, kinematics, alignment)", p_mid)
    t = stim.eye_times
    if ei.eye_times_field and sess.stimulus_file and sess.stimulus_file.suffix.lower() == ".mat":
        t = read_matlab(sess.stimulus_file, sess.matlab_fields, eye_times_field=ei.eye_times_field).eye_times
    container_fps = None
    if t is None:
        container_fps = s.fps_fallback
        if not container_fps and ei.video:
            from .video import probe
            container_fps = probe(ei.video, count_frames=False).container_fps
        if not container_fps:
            raise ValueError("No camera timestamps and no frame rate: set 'Fallback fps' in the settings")
        warnings.append("No camera timestamps; time comes from the frame rate. Check it is the real camera rate.")
    else:
        t = np.asarray(t, float)
        if len(t) != len(lm):
            n = min(len(t), len(lm))
            warnings.append(f"{len(lm)} landmark frames vs {len(t)} camera timestamps; using the first {n} of "
                            f"each (frame i = timestamp i, the legacy assumption).")
            lm, t = lm.iloc[:n].reset_index(drop=True), t[:n]
    stimuli = pd.DataFrame({"onset_s": stim.trials.stim_onset, "offset_s": stim.trials.stim_offset,
                            "stimulus_id": stim.trials.stimulus_id})
    if t is None:
        t_axis = np.arange(len(lm)) / container_fps
        res = run_offline_analysis(lm, None, None, backbone_settings(s, "container_fps"), container_fps=container_fps)
        res = _align_without_backbone_timestamps(res, t_axis, stimuli)
    else:
        res = run_offline_analysis(lm, t, stimuli, backbone_settings(s, "timestamps"),
                                   frame_count_video=video_frames, container_fps=container_fps)
    warnings += res.warnings
    frames = res.frames
    t = frames.t_s.to_numpy()

    # ---- 3. lab (measure_pupil) measures + trial diameter -----------------------
    lab = lab_measures(lm, s.pcutoff, s.median_filter_frames)
    for c in lab.columns:
        frames[c] = lab[c].to_numpy()
    frames["trial_diameter_px"] = frames["diameter_lab_px" if s.diameter_method == "lab_vertical" else
                                         "pupil_diameter_px"]
    frames.insert(0, "frame", lm["frame"].to_numpy() if "frame" in lm else np.arange(len(frames)))

    # ---- 4. trials ------------------------------------------------------------
    status.update(f"{eye} eye: pupil responses per trial", p_mid + (p1 - p_mid) * 0.3)
    timing = res.timing.copy()
    bad = timing["flags"].astype(str).str.contains("outside_recording", na=False)
    if bad.any():
        warnings.append(f"{int(bad.sum())} trials fall outside the recording and were dropped.")
        timing = timing[~bad].reset_index(drop=True)
    tn = np.full(len(frames), np.nan)
    sid = np.full(len(frames), "", dtype=object)
    for _, tr in timing.iterrows():
        tn[int(tr.onset_frame): int(tr.offset_frame) + 1] = tr.trial_number
        sid[int(tr.onset_frame): int(tr.offset_frame) + 1] = tr.stimulus_id
    frames["trial_number"] = tn
    frames["stimulus_id"] = sid
    trials = pupil_responses(frames, timing, s)
    dt_s = res.dt_s
    rel = relative_time_grid(trials, dt_s, s)
    mat = aligned_matrix(frames.trial_diameter_px.to_numpy(), t, trials.stim_onset.to_numpy(), rel)
    st = per_eye_stats(trials, s.n_bootstrap, s.random_seed)
    parts = [e.astype(object) for e in (res.events, blink_episodes(frames.blink_lab.to_numpy(), t)) if len(e)]
    events = pd.concat(parts, ignore_index=True) if parts else res.events
    events = events.sort_values("frame_start", kind="stable").reset_index(drop=True)

    threshold = res.threshold
    quality = dict(res.quality)
    used_crop = (provenance.get("inference") or {}).get("crop") or (provenance.get("crop") or {}).get("crop")
    lc = low_confidence_frames(lm, s.pcutoff, tuple(used_crop) if used_crop else None)
    quality["frames_with_low_confidence_points"] = lc["frames"]
    quality["low_confidence_landmarks_counted"] = ",".join(lc["landmarks_counted"])
    if lc["landmarks_ignored"]:
        quality["low_confidence_landmarks_ignored"] = ",".join(lc["landmarks_ignored"])
    if "any_low_confidence" in frames.columns and len(lc["per_frame"]) == len(frames):
        frames["any_low_confidence"] = lc["per_frame"]
    quality.update(dt_s=dt_s, blink_lab_frames=int(frames.blink_lab.sum()),
                   blink_lab_episodes=int((events.kind == "blink_pupil_likelihood").sum()),
                   blink_eyelid_episodes=int((events.kind == "blink").sum()),
                   tracking_loss_episodes=int((events.kind == "tracking_loss").sum()),
                   trials=len(trials), trials_included=int(trials.included.sum()),
                   warnings=" | ".join(warnings))
    summary = dict(res.session)
    summary.update(
        median_diameter_lab_px=float(np.nanmedian(frames.diameter_lab_px)),
        median_diameter_mean_axes_px=float(np.nanmedian(frames.pupil_diameter_px)),
        median_pupil_x_px=float(np.nanmedian(frames.X_Position)),
        median_pupil_y_px=float(np.nanmedian(frames.Y_Position)),
        diameter_used_for_trials=s.diameter_method,
        blink_episodes=quality["blink_lab_episodes"], blink_frames=quality["blink_lab_frames"],
        trials=len(trials), trials_included=quality["trials_included"],
        mean_pct_change_all_trials=float(trials.loc[trials.included, "pct_change_diameter"].mean())
        if trials.included.any() else None)

    # ---- 5. video preview, Facemap stage, viewer data ----------------------------
    video_size, scale, fps = None, 1.0, None
    if ei.video and s.make_preview:
        try:
            from .preview import make_preview
            from .video import probe
            vinfo = probe(ei.video)
            video_size, fps = (vinfo.width, vinfo.height), vinfo.container_fps or None
            status.update(f"{eye} eye: browser preview of the video", p_mid + (p1 - p_mid) * 0.40)
            prev = make_preview(ei.video, out / "preview.mp4", vinfo, max_width=s.preview_max_width)
            scale = probe(prev, count_frames=False).width / float(vinfo.width)
        except Exception as e:  # noqa: BLE001 - the analysis is complete without a preview
            warnings.append(f"No video preview: {e}")
    face_df = None
    fs = FaceSettings.from_dict(sess.face)
    if fs.enabled:
        if not (out / "preview.mp4").exists():
            warnings.append("Facemap stage skipped: it needs the eye video (no preview was made).")
        elif not facemap_available():
            warnings.append("Facemap stage skipped: Facemap is not installed in this environment.")
        else:
            status.update(f"{eye} eye: Facemap motion SVD", p_mid + (p1 - p_mid) * 0.45)
            try:
                face_res = analyse_face(out / "preview.mp4", video_size[0] if video_size else 0, out / "face", fs,
                                        len(frames), log=lambda m: status.update(f"{eye} eye: {m}"))
                warnings += face_res["summary"]["notes"]
                provenance["face"] = (f"Facemap {_facemap_version()} motion SVD"
                                      + (" + keypoints" if face_res["summary"]["keypoints_done"] else ""))
                face_df = face_res["features"]
            except Exception as e:  # noqa: BLE001
                warnings.append(f"Facemap stage failed: {e}")
    # ---- 6. outputs ------------------------------------------------------------
    status.update(f"{eye} eye: plots", p_mid + (p1 - p_mid) * 0.5)
    pdir = out / "plots"
    plots.overview(frames, trials, eye, pdir / "01_overview_centre_diameter.png", threshold["threshold"])
    if len(trials):  # trial plots need stimulus trials; a tracking-only session has none
        plots.raster_heatmap(mat, rel, trials, eye, pdir / "02_raster_diameter.png", s.baseline_s)
        plots.psth(mat, rel, trials, eye, pdir / "03_psth_by_stimulus.png")
        plots.event_raster(frames, trials, rel, eye, pdir / "04_raster_fast_movements_blinks.png")
        plots.stats_summary(trials, st["per_stimulus"], eye, pdir / "05_stats_response_by_stimulus.png")
    plots.speed_histogram(frames, threshold, eye, pdir / "06_speed_threshold.png")
    plots.dlc_qc(lm, s.pcutoff, eye, pdir)

    status.update(f"{eye} eye: Excel workbook", p_mid + (p1 - p_mid) * 0.75)
    settings_flat = {**s.to_dict(), "eye": eye, **{f"threshold.{k}": v for k, v in threshold.items()},
                     "backbone_settings": json.dumps(res.settings, default=str),
                     **{f"provenance.{k}": v for k, v in provenance.items()}}
    export.eye_workbook(out / f"{sess.name}_{eye}_pupil.xlsx", sess.name, eye, frames, lm, trials,
                        res.trial_summaries, res.stimulus_summaries, st, events, quality, settings_flat,
                        face=face_df)
    frames.to_csv(out / "frames.csv.gz", index=False)
    lm.to_csv(out / "landmarks.csv.gz", index=False)
    trials.to_csv(out / "trials.csv", index=False)
    res.trial_summaries.to_csv(out / "trial_eye_movements.csv", index=False)
    res.stimulus_summaries.to_csv(out / "stimulus_eye_movements.csv", index=False)
    st["per_stimulus"].to_csv(out / "stimulus_stats.csv", index=False)
    st["tests"].to_csv(out / "tests.csv", index=False)
    events.to_csv(out / "events.csv", index=False)
    np.savez_compressed(out / "aligned_diameter.npz", rel_s=rel, diameter_px=mat,
                        trial_number=trials.trial_number.to_numpy(),
                        stimulus_id=trials.stimulus_id.astype(str).to_numpy())
    try:
        viewer_data.build(out, eye, video_size, scale, fps)
    except Exception as e:  # noqa: BLE001
        warnings.append(f"Viewer data not written: {e}")
    result = dict(summary=summary, quality=quality, threshold=threshold, warnings=warnings, provenance=provenance)
    (out / "summary.json").write_text(json.dumps(result, indent=1, default=_json_default))
    return dict(frames=frames, trials=trials, stats=st, **result)


def _facemap_version() -> str:
    try:
        from importlib.metadata import version
        return version("facemap")
    except Exception:  # noqa: BLE001
        return "?"


def _align_without_backbone_timestamps(res, t_axis, stimuli):
    """No camera timestamps: align on the frame-rate time axis with the backbone's own functions."""
    from .backbone.science.timestamps import align_stimuli
    from .backbone.science.trials import analyse_trials
    res.frames["t_s"] = t_axis
    al = align_stimuli(t_axis, stimuli.onset_s, stimuli.offset_s, stimuli.stimulus_id)
    on = np.array([a.onset_frame for a in al.trials])
    off = np.array([a.offset_frame for a in al.trials])
    res.timing = pd.DataFrame({
        "trial_number": [a.trial_number for a in al.trials], "stimulus_id": [a.stimulus_id for a in al.trials],
        "stim_onset": [a.onset_s for a in al.trials], "stim_offset": [a.offset_s for a in al.trials],
        "onset_frame": on, "offset_frame": off, "clip_start_frame": on, "clip_end_frame": off,
        "onset_error_s": [a.onset_error_s for a in al.trials], "offset_error_s": [a.offset_error_s for a in al.trials],
        "flags": [";".join(a.flags) for a in al.trials]})
    _, res.trial_summaries, res.stimulus_summaries = analyse_trials(res.frames, res.timing, res.threshold["threshold"],
                                                                    1 / res.dt_s)
    return res


def run_session(session_dir: str | Path, output_root: str | Path, models_dir: str | Path | None = None,
                settings: dict[str, Any] | None = None, eyes: list[str] | None = None,
                registry: str | Path | None = None) -> Path:
    sess = load_session(session_dir)
    out = Path(output_root) / sess.name
    out.mkdir(parents=True, exist_ok=True)
    status = Status(out)
    if status.log.exists():
        status.log.unlink()
    merged = {**sess.settings, **(settings or {})}
    s = AnalysisSettings.from_dict(merged)
    manifest: dict[str, Any] = dict(
        session=sess.name, platform_version=__version__, started=_now(), python=platform.python_version(),
        input_folder=str(sess.folder), meta=sess.meta, settings=s.to_dict(), notes=sess.notes,
        inputs={}, eyes={})
    for p in [sess.stimulus_file, sess.timestamps_file] + [x for e in sess.eyes.values() for x in (e.video, e.landmarks)]:
        if p and p.exists():
            manifest["inputs"][p.name] = dict(bytes=p.stat().st_size,
                                              modified=dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat())
    try:
        status.update("Reading stimulus file", 0.01)
        stim = load_stimulus(sess)
        manifest["stimulus_warnings"] = stim.warnings
        todo = [e for e in ("left", "right") if e in sess.eyes and (not eyes or e in eyes)]
        if not todo:
            raise ValueError("No eyes to analyse")
        results = {}
        for i, eye in enumerate(todo):
            p0, p1 = 0.02 + 0.9 * i / len(todo), 0.02 + 0.9 * (i + 1) / len(todo)
            results[eye] = analyse_eye(sess, eye, stim, s, out / eye, Path(models_dir) if models_dir else None,
                                       status, p0, p1)
            manifest["eyes"][eye] = dict(summary=results[eye]["summary"], warnings=results[eye]["warnings"],
                                         provenance=results[eye]["provenance"])
        status.update("Session summary", 0.95)
        eyes_tests = None
        if len(results) == 2:
            L, R = results["left"], results["right"]
            eyes_tests = between_eyes(L["frames"], R["frames"], L["trials"], R["trials"])
            eyes_tests.to_csv(out / "left_vs_right.csv", index=False)
            plots.eyes_comparison(L["frames"], R["frames"], L["trials"], R["trials"], out / "left_vs_right.png")
        export.session_workbook(out / f"{sess.name}_summary.xlsx", sess.name,
                                {e: r["trials"] for e, r in results.items()},
                                {e: r["stats"] for e, r in results.items()}, eyes_tests,
                                {"eyes": {e: r["summary"] for e, r in results.items()}})
        manifest["finished"] = _now()
        manifest["state"] = "succeeded"
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=_json_default))
        _zip_outputs(out)
        if registry:
            store.record(registry, manifest, out)
        status.update("Done", 1.0, state="succeeded", finished=_now())
    except Exception as e:  # noqa: BLE001
        manifest.update(state="failed", error=str(e), finished=_now())
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=_json_default))
        if registry:
            store.record(registry, manifest, out)
        with open(status.log, "a") as fh:
            fh.write(traceback.format_exc())
        status.update(f"Failed: {e}", state="failed", error=str(e))
        raise
    return out


def _zip_outputs(out: Path) -> Path:
    final = out / f"{out.name}_results.zip"
    if final.exists():
        final.unlink()
    import zipfile
    tmp = out.parent / f".{out.name}_results.zip"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out.rglob("*")):
            if f.is_file() and not _zip_skip(f.relative_to(out)) and not (
                    f.name == "landmarks.csv.gz" and (f.parent / "landmarks.csv").exists()):
                zf.write(f, Path(out.name) / f.relative_to(out))
    shutil.move(str(tmp), final)
    return final


def _zip_skip(rel: Path) -> bool:
    """Leave out of the results zip what is large and rebuildable: the browser preview and viewer
    data (``build-viewer``), Facemap's _proc.npy, DeepLabCut chunks and the gzipped copy of landmarks.csv.
    On a 307k-frame session these made the zip 1 GB instead of ~0.3 GB."""
    parts = rel.parts
    return (rel.name in ("preview.mp4", "preview.part.mp4") or rel.name.endswith("_proc.npy")
            or rel.name.endswith("_results.zip") or "viewer" in parts[:-1] or "dlc_chunks" in parts[:-1])
