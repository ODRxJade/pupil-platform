# Methods: what the platform computes, and where the code comes from

| Step | Code | Origin |
|---|---|---|
| Read MAT timing / timestamps | `backbone/adapters/metadata.py` | backbone, unchanged |
| DeepLabCut inference | `backbone/pd_pose_job.py` (driven by `inference.py`) | backbone, unchanged. Generalised from `run_dlc_tf_mj2.py`, which produced the Claudius landmarks |
| Pupil geometry: centre = mean of 4 pupil points (both axes required), diameter = mean of horizontal/vertical spans, area, eyelid aperture/openness | `backbone/science/geometry.py` | backbone, unchanged |
| Gap filling (≤ 2 frames, internal only), Savitzky–Golay velocity/acceleration per valid segment | `backbone/science/kinematics.py` | backbone. Carried over from `slow_eye_movements/velocity_goel_stim_avi60fps.py` |
| `dt` from camera timestamps (median interval) | `backbone/science/timestamps.py` | backbone. The video header rate (40 fps) is wrong for these recordings (camera 30.03 / 60.06 Hz) |
| Fast-movement candidates: speed > mean + 5 SD over the recording | `backbone/science/movement.py` | backbone. Candidates, not confirmed saccades |
| Stimulus → nearest frame, alignment errors and flags | `backbone/science/timestamps.py` | backbone |
| Per-trial / per-stimulus velocity summaries | `backbone/science/trials.py` | backbone (legacy recipe) |
| Eyelid-openness blinks, tracking-loss intervals | `backbone/science/blinks.py` | backbone (unvalidated thresholds, marked unconfirmed) |
| Lab diameter and blink rule | `pupil.py` | **new**: re-implemented from the documented `measure_pupil.py` behaviour, since the original file is not in `pupil_dynamics_platform`. Blink = left or right pupil likelihood < 0.6; diameter = ventral − dorsal height, spline-filled where one vertical point fails, 5-frame median, NaN in blinks. The viewing-angle correction is **not** reproduced |
| Pupil response per trial: mean diameter in the response window (default onset → offset) vs the baseline (default 1 s before onset), as % of baseline; centre shift; event rates | `trials.py` | **new** |
| Statistics: per stimulus mean, SEM, bootstrap 95% CI, Wilcoxon vs 0 with Holm correction; Kruskal–Wallis (ε²) across stimuli; left vs right Pearson r of traces, paired Wilcoxon and Spearman ρ of per-trial responses | `stats.py` | **new** |
| Excel, figures, dashboard, session registry, Docker | `export.py`, `plots.py`, `dashboard.py`, `store.py` | **new** |

Units: pixels of the full video frame, and seconds. No mm calibration is applied, because none is known for the eye camera.

Caveat (also written into every stats table): trials from one animal in one session are not independent biological replicates, so p-values describe that session only.

## Swapping in the original measure_pupil.py

When `EyeVideoAnalysis/measure_pupil.py` is added to the repo, `pupil.lab_measures` can call it directly. The reference test (`tests/test_pipeline.py::test_reference_session_matches_previous_analysis`) already pins the median diameter it gave on Claudius (19.8 px). Blink episode counts differ: this rule gives 18 episodes / 20 frames on Claudius, against `measure_pupil.py`'s 26 episodes / 167 frames. The original evidently pads or merges blink windows in a way the documentation does not describe.
