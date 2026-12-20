# Pupil platform

A one-stop tool for mouse pupil analysis. You give it an eye video and the experiment's MATLAB file. It returns the pupil centre, diameter, blinks, eye movements and stimulus-aligned responses for each eye, with Excel workbooks, figures and statistics, all in a browser dashboard.

It is built on the existing **Pupil Dynamics** technical backbone (SCI3990), which is copied unchanged into [`pupil_platform/backbone/`](pupil_platform/backbone/__init__.py). The new code drives that backbone and adds the parts it did not have:

| Stage | What happens | Code |
|---|---|---|
| **1 · Intake** | Upload, or drop into `data/inbox/<session>/`, the MAT file (`packed.expt`: `eyeTimes`, `stimTimes.onset/offset`, `stimSequence.seq`) plus a video and/or landmark file **per eye (left, right)**. Inputs are checked before anything runs. | `session.py`, backbone `adapters/metadata.py` |
| **2 · Analysis** | DeepLabCut (Schroeder Lab TensorFlow model) on GPU or CPU → 9 landmarks per frame → backbone `run_offline_analysis`: pupil geometry, gap filling, Savitzky–Golay kinematics with `dt` from camera timestamps, mean + 5 SD fast-movement threshold, stimulus → frame alignment, legacy trial/stimulus summaries, blinks. Plus the lab `measure_pupil` diameter. | backbone `pd_pose_job.py`, `science/`; `inference.py`, `pupil.py`, `pipeline.py` |
| **3 · Results** | Per eye: Excel (every frame's centre X/Y, diameter, blink, speed; raw landmarks; trials; events), figures (centre/diameter/speed traces, trial raster, PSTH per stimulus, fast-movement/blink raster, DLC QC plots), interactive trace. | `export.py`, `plots.py`, `dashboard.py` |
| **4 · Statistics** | Baseline-normalised pupil response per trial; per stimulus mean, bootstrap 95% CI, Wilcoxon (Holm-corrected); Kruskal–Wallis across stimuli; left vs right eye. | `trials.py`, `stats.py` |
| **Sessions** | Every run is stored (`data/outputs/<session>/` + `data/platform.db`) with its settings, inputs and code version, so sessions can be compared over time. | `store.py` |

## Quick start (Docker)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows/macOS) or Docker Engine (Linux).

```bash
git clone https://github.com/ODRxJade/pupil-platform.git
cd pupil-platform
docker compose pull                                     # prebuilt image from ghcr.io/odrxjade/pupil-platform
docker compose run --rm pupil pupil-platform get-model  # Schroeder Lab DeepLabCut model, ~180 MB, once
docker compose up
```

Open <http://localhost:8501>. Every push to `main` is built, tested and published by GitHub Actions ([.github/workflows/docker.yml](.github/workflows/docker.yml)), so everyone runs the same image. To pin an exact build, use a commit tag such as `ghcr.io/odrxjade/pupil-platform:full-<sha>`. To build the image yourself instead, use `docker compose up --build` (the first build downloads TensorFlow and DeepLabCut, about 15 minutes).

**With an NVIDIA GPU** (Windows: Docker Desktop with WSL 2; Linux: NVIDIA Container Toolkit):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up
```

The sidebar shows `Compute: GPU` when the GPU is visible.

**Analysis only** (you already have landmark CSVs, no DeepLabCut, much smaller image):

```bash
PUPIL_TARGET=lite docker compose pull && PUPIL_TARGET=lite docker compose up
# PowerShell: $env:PUPIL_TARGET="lite"; docker compose pull; docker compose up
```

### The DeepLabCut model

The model is the Schroeder Lab mouse pupil model (ResNet-101, shuffle 1, snapshot 440000), published under CC BY 4.0: *Model to detect the pupil of a mouse in videos*, University of Sussex, <https://doi.org/10.25377/sussex.24072354.v1>. It is not stored in this repository. `pupil-platform get-model` fetches only the four files the platform needs (about 180 MB of the 3 GB archive) into:

```
data/models/MousePupilAug2-trainset95shuffle1/
    test/pose_cfg.yaml
    train/snapshot-440000.index
    train/snapshot-440000.meta
    train/snapshot-440000.data-00000-of-00001
```

`pupil-platform get-model --list` shows the files without downloading them. If you already have the model, copy that folder into `data/models/` instead. Without a model, the platform still runs on landmark files.

### Try it without data

```bash
docker compose run --rm pupil pupil-platform demo
```

This writes a **SYNTHETIC** two-eye session to `data/inbox/DEMO_synthetic`. Run it from the dashboard's *Analysis* tab.

## Viewer and Facemap

The **Viewer** tab plays each eye video with the DeepLabCut points and pupil circle drawn on it, above scrolling traces (diameter, centre, speed, face motion) locked to the frame, with stimuli and blinks shaded. [Facemap](https://github.com/MouseLand/facemap) runs as an optional stage for face motion SVD (whisker pad, snout, mouth) and face keypoints, on the same frame clock. See [docs/FACEMAP_AND_VIEWER.md](docs/FACEMAP_AND_VIEWER.md).

## Your files

```
data/
  inbox/<session>/      inputs: experiment .mat, left/right eye videos, optional landmark files, session.yaml
  models/               DeepLabCut model folder(s)
  outputs/<session>/    results (see below)
  platform.db           session registry
```

Names containing `left`/`right` (or `_L`/`_R`) are assigned to that eye automatically. A single untagged video counts as the left eye. The dashboard writes a `session.yaml` that makes the assignment explicit; see [docs/INPUTS.md](docs/INPUTS.md).

Outputs for each session:

```
outputs/<session>/
  <session>_summary.xlsx            both eyes' trial tables + left-vs-right tests
  <session>_results.zip             everything below, for sharing
  manifest.json                     settings, inputs, versions, warnings
  left_vs_right.csv / .png          when both eyes were analysed
  left/ and right/
    <session>_<eye>_pupil.xlsx      README, frames, landmarks, trials, trial_eye_movements,
                                    stimulus_eye_movements, stimulus_stats, tests, events, quality, settings
    frames.csv.gz  trials.csv  events.csv  stimulus_stats.csv  tests.csv  summary.json
    landmarks.csv                   (when DeepLabCut ran here)
    plots/01_overview_centre_diameter.png  02_raster_diameter.png  03_psth_by_stimulus.png
          04_raster_fast_movements_blinks.png  05_stats_response_by_stimulus.png  06_speed_threshold.png
          qc_trajectory.png  qc_likelihood.png  qc_step_histogram.png
```

## Command line

Everything in the dashboard is also a command (inside the container: `docker compose run --rm pupil <command>`):

```bash
pupil-platform validate Claudius_2026-10-19        # check the inputs
pupil-platform run Claudius_2026-10-19 --device gpu
pupil-platform run --all                            # every session in the inbox
pupil-platform list
```

## Without Docker

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
# for DeepLabCut inference additionally:
pip install "tensorflow==2.17.1" "tf-keras==2.17.0" tf-slim "deeplabcut[tf]==3.0.3" "numpy<2"
pupil-platform dashboard
```

ffmpeg must be on the PATH.

## Tests

```bash
pytest                       # new platform + the backbone's own tests (tests/backbone)
PUPIL_REFERENCE_SESSION=data/inbox/Claudius_2026-10-19 pytest -k reference
```

The reference test checks the Claudius 2026-10-19 full-frame run against the earlier analysis: threshold 27.24 px/s, 170 fast-movement candidate events (469 samples), 24 missing centre frames, 3,541 frames with a low-confidence point, median diameter 22.30 px (mean of both axes) and 19.8 px (lab rule).

## Validation status

See [docs/VALIDATION.md](docs/VALIDATION.md) for what has and has not been run. In short, the analysis has been run on real data and matches the previous results. DeepLabCut inference in the container has **not** yet been run against the real model weights.
