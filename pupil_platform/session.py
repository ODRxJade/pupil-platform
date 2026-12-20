"""Intake: find and check the input files of a session.

A session is one folder, e.g. ``data/inbox/Claudius_2026-10-19/``, holding:

* one MAT file with stimulus timing and camera timestamps
  (or ``stimulus.csv`` + optional ``timestamps.csv``),
* an eye video per eye: names containing ``left`` / ``right`` (or ``_L`` /
  ``_R``) are assigned to that eye; a single untagged video is the left eye
  unless ``session.yaml`` says otherwise,
* optionally, a landmark file per eye (DLC ``.csv``/``.h5``) to skip inference,
* optionally, ``session.yaml`` to make all of the above explicit
  (the dashboard writes one; see docs/INPUTS.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .settings import EYES
from .video import VIDEO_SUFFIXES

LANDMARK_SUFFIXES = (".csv", ".h5")
RESERVED_CSV = {"stimulus.csv", "timestamps.csv"}


@dataclass
class EyeInputs:
    eye: str
    video: Path | None = None
    landmarks: Path | None = None
    eye_times_field: str | None = None
    crop: tuple[int, int, int, int] | None = None


@dataclass
class Session:
    name: str
    folder: Path
    stimulus_file: Path | None
    eyes: dict[str, EyeInputs]
    meta: dict[str, Any] = field(default_factory=dict)
    matlab_fields: dict[str, str] = field(default_factory=dict)
    stimulus_labels: dict[str, str] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    timestamps_file: Path | None = None
    notes: list[str] = field(default_factory=list)
    face: dict[str, Any] = field(default_factory=dict)
    """Facemap stage settings (``face:`` in session.yaml), see ``pupil_platform.face``."""


def _eye_tag(name: str) -> str | None:
    n = name.lower()
    if re.search(r"(^|[^a-z])(left|lefteye|l)([^a-z]|$)", n) or "left" in n:
        return "left"
    if re.search(r"(^|[^a-z])(right|righteye|r)([^a-z]|$)", n) or "right" in n:
        return "right"
    return None


def _is_landmark_file(p: Path) -> bool:
    n = p.name.lower()
    return p.suffix.lower() in LANDMARK_SUFFIXES and p.name.lower() not in RESERVED_CSV and (
        "landmark" in n or "dlc" in n or "shuffle" in n or p.suffix.lower() == ".h5")


def _host_path(p: str) -> Path:
    """Windows drive paths (``C:/...``) written on Windows, read under WSL/Linux, map to ``/mnt/c/...``."""
    import os
    import re
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m and os.name != "nt":
        wsl = Path("/mnt") / m.group(1).lower() / m.group(2).replace("\\", "/")
        if wsl.parent.exists():
            return wsl
    return Path(p)


def load_session(folder: str | Path) -> Session:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Session folder not found: {folder}")
    cfg: dict[str, Any] = {}
    if (folder / "session.yaml").exists():
        cfg = yaml.safe_load((folder / "session.yaml").read_text()) or {}
    notes: list[str] = []

    def rel(p: str | None) -> Path | None:
        if not p:
            return None
        q = _host_path(str(p))
        return q if q.is_absolute() else folder / q

    # ---- stimulus / timestamps -------------------------------------------
    stim = rel(cfg.get("stimulus"))
    if stim is None:
        mats = sorted(folder.glob("*.mat"))
        if len(mats) > 1:
            notes.append(f"Several MAT files found; using {mats[0].name}. Name the right one in session.yaml.")
        stim = mats[0] if mats else (folder / "stimulus.csv" if (folder / "stimulus.csv").exists() else None)
    ts = rel(cfg.get("timestamps")) or ((folder / "timestamps.csv") if (folder / "timestamps.csv").exists() else None)

    # ---- eyes -------------------------------------------------------------
    eyes: dict[str, EyeInputs] = {}
    if cfg.get("eyes"):
        for eye, e in cfg["eyes"].items():
            if eye not in EYES:
                raise ValueError(f"session.yaml: eye must be 'left' or 'right', got {eye!r}")
            e = e or {}
            eyes[eye] = EyeInputs(eye=eye, video=rel(e.get("video")), landmarks=rel(e.get("landmarks")),
                                  eye_times_field=e.get("eye_times_field"),
                                  crop=tuple(e["crop"]) if e.get("crop") else None)
    else:
        files = [p for p in sorted(folder.iterdir()) if p.is_file()]
        videos = [p for p in files if p.suffix.lower() in VIDEO_SUFFIXES]
        lms = [p for p in files if _is_landmark_file(p)]
        for kind, items in (("video", videos), ("landmarks", lms)):
            untagged = []
            for p in items:
                tag = _eye_tag(p.stem)
                if tag is None:
                    untagged.append(p)
                    continue
                ei = eyes.setdefault(tag, EyeInputs(eye=tag))
                if getattr(ei, kind) is None:
                    setattr(ei, kind, p)
            for p in untagged:
                free = [e for e in EYES if getattr(eyes.get(e, EyeInputs(e)), kind) is None]
                if not free:
                    notes.append(f"Ignored {p.name}: both eyes already have a {kind} file.")
                    continue
                tag = free[0]
                ei = eyes.setdefault(tag, EyeInputs(eye=tag))
                setattr(ei, kind, p)
                notes.append(f"{p.name} has no left/right in its name; treated as the {tag} eye.")

    meta = {k: cfg.get(k) for k in ("animal", "date", "experimenter", "notes") if cfg.get(k) is not None}
    return Session(name=cfg.get("name") or folder.name, folder=folder, stimulus_file=stim, eyes=eyes, meta=meta,
                   matlab_fields=cfg.get("matlab_fields") or {},
                   stimulus_labels={str(k): str(v) for k, v in (cfg.get("stimulus_labels") or {}).items()},
                   settings=cfg.get("settings") or {}, timestamps_file=ts, notes=notes,
                   face=cfg.get("face") or {})


def write_session_yaml(folder: str | Path, data: dict[str, Any]) -> Path:
    p = Path(folder) / "session.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p


def validate_session(sess: Session, probe_videos: bool = True) -> dict[str, Any]:
    """Check the inputs without running anything heavy. Returns a report dict."""
    from .io_landmarks import read_landmarks
    from .io_matlab import read_matlab, read_stimulus_csv, read_timestamps_csv
    from .video import probe

    report: dict[str, Any] = {"session": sess.name, "errors": [], "warnings": list(sess.notes), "eyes": {}}
    stim = None
    if sess.stimulus_file is None:
        report["warnings"].append("No stimulus file: the session will run as tracking only (no trials). "
                                  "Add the experiment .mat (or stimulus.csv) for stimulus-aligned results.")
    elif not sess.stimulus_file.exists():
        report["errors"].append(f"Stimulus file not found: {sess.stimulus_file.name}")
    else:
        try:
            if sess.stimulus_file.suffix.lower() == ".mat":
                stim = read_matlab(sess.stimulus_file, sess.matlab_fields)
            else:
                stim = read_stimulus_csv(sess.stimulus_file)
            report["warnings"] += stim.warnings
            report["stimulus"] = dict(
                file=sess.stimulus_file.name, trials=len(stim.trials),
                stimulus_ids=sorted(stim.trials.stimulus_id.unique().tolist(), key=str)[:50],
                n_stimulus_ids=int(stim.trials.stimulus_id.nunique()),
                timestamps=None if stim.eye_times is None else len(stim.eye_times),
                timestamp_rate_hz=stim.timestamp_rate_hz,
                first_onset_s=float(stim.trials.stim_onset.min()), last_offset_s=float(stim.trials.stim_offset.max()),
                median_duration_s=float((stim.trials.stim_offset - stim.trials.stim_onset).median()))
        except Exception as e:  # noqa: BLE001
            report["errors"].append(f"Could not read {sess.stimulus_file.name}: {e}")
    if sess.timestamps_file and sess.timestamps_file.exists() and stim is not None and stim.eye_times is None:
        report["stimulus"]["timestamps"] = len(read_timestamps_csv(sess.timestamps_file))

    if not sess.eyes:
        report["errors"].append("No eye video or landmark file found.")
    for eye, ei in sess.eyes.items():
        r: dict[str, Any] = {"video": ei.video.name if ei.video else None,
                             "landmarks": ei.landmarks.name if ei.landmarks else None}
        if ei.video and not ei.video.exists():
            report["errors"].append(f"{eye} eye: video not found ({ei.video.name})")
        elif ei.video and probe_videos:
            try:
                vi = probe(ei.video)
                r.update(width=vi.width, height=vi.height, container_fps=vi.container_fps,
                         frames=vi.frame_count, codec=vi.codec)
            except Exception as e:  # noqa: BLE001
                report["errors"].append(f"{eye} eye: cannot read video {ei.video.name}: {e}")
        if ei.landmarks:
            if not ei.landmarks.exists():
                report["errors"].append(f"{eye} eye: landmark file not found ({ei.landmarks.name})")
            else:
                try:
                    lm = read_landmarks(ei.landmarks)
                    r["landmark_frames"] = len(lm)
                except Exception as e:  # noqa: BLE001
                    report["errors"].append(f"{eye} eye: cannot read landmarks: {e}")
        if not ei.video and not ei.landmarks:
            report["errors"].append(f"{eye} eye: needs a video or a landmark file")
        n_ts = report.get("stimulus", {}).get("timestamps")
        n_fr = r.get("landmark_frames") or r.get("frames")
        if n_ts and n_fr and n_ts != n_fr:
            report["warnings"].append(
                f"{eye} eye: {n_fr} frames but {n_ts} camera timestamps; frame i is matched to timestamp i "
                f"and the extra {abs(n_fr - n_ts)} {'frames are' if n_fr > n_ts else 'timestamps are'} dropped.")
        r["needs_inference"] = ei.landmarks is None
        report["eyes"][eye] = r
    report["ok"] = not report["errors"]
    return report
