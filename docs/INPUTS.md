# Input files

## MATLAB file (one per session)

Read by the backbone's `MatlabPackedMetadata` (`pupil_platform/backbone/adapters/metadata.py`):

| Field | Meaning |
|---|---|
| `packed.expt.eyeTimes` | camera timestamp (s) of every video frame, on the stimulus clock |
| `packed.expt.stimTimes.onset` / `.offset` | stimulus on/off times (s), one per trial |
| `packed.expt.stimSequence.seq` | stimulus id of each trial |

Other layouts, such as different field names, v7.3 (HDF5) files or a second timestamp vector for the other eye camera, can be described in `session.yaml`:

```yaml
matlab_fields:
  eye_times: packed.expt.eyeTimes
  onset: packed.expt.stimTimes.onset
  offset: packed.expt.stimTimes.offset
  sequence: packed.expt.stimSequence.seq
eyes:
  right:
    video: right_eye.mj2
    eye_times_field: packed.expt.eyeTimesRight     # only if the right camera has its own timestamps
```

Without a MAT file, use `stimulus.csv` (columns `stim_onset, stim_offset, stimulus_id`) and `timestamps.csv` (column `t_s`).

Frame *i* of the video is matched to timestamp *i*, which is the legacy assumption. When the counts differ, the run uses the shorter length and says so in the warnings.

## Videos (per eye)

Anything ffmpeg reads: `.mj2` (Motion JPEG 2000, as recorded), `.avi`, `.mp4`, `.mov`, `.mkv`. A per-eye crop (`crop: [x, y, w, h]`) speeds up DeepLabCut. Output coordinates are always in full-frame pixels.

## Landmark files (optional, per eye)

They skip DeepLabCut. Two formats work: the flat CSV the lab's MASSIVE runs produce (`frame, nose_x, nose_y, nose_likelihood, leftpupil_x, ...`), and DeepLabCut's own `.csv`/`.h5`. The 9-landmark Schroeder Lab schema is expected: nose, left/dorsal/right/ventral pupil, left/dorsal/right/ventral eyelid.

## session.yaml (all optional)

```yaml
name: Claudius_2026-10-19
animal: Claudius
date: 2026-10-19
stimulus: Claudius_2026-10-19_1_1.mat
stimulus_labels: {"1": patterns_1-500, "2": patterns_501-1000, "3": patterns_1001-1500}
eyes:
  left:  {video: Claudius_left.mj2, crop: [560, 100, 400, 320]}
  right: {landmarks: Claudius_right_landmarks.csv}
settings:            # overrides of the analysis defaults (see pupil_platform/settings.py)
  baseline_s: 2.0
  diameter_method: lab_vertical
```
