# Validation (2026-12-19)

## Run and passing

| Check | Result |
|---|---|
| Backbone's own tests (`tests/backbone`: science, timestamps) inside the new package | 25 passed (legacy-parity tests skipped: the Caligula recording is not in the repo) |
| New platform tests (`tests/test_core.py`, `tests/test_pipeline.py`) | all pass: lab geometry on known circles, spline fill, alignment without interpolation, file-name eye assignment, DLC native CSV, two-eye synthetic end-to-end (Excel sheets, all figures, stats ordering strong > weak > none, left/right r > 0.9), video probe + cropped frame reading through ffmpeg |
| **Claudius 2026-10-19, full-frame Schroeder model landmarks** (reference test) | identical to the earlier platform run: threshold 27.2408 px/s, 170 fast-movement events / 469 samples, 24 missing → 24 interpolated, 3,541 frames with a low-confidence point, median diameter 22.30 px (mean axes); lab-rule median diameter 19.8 px (= `measure_pupil.py`) |
| Analysis Docker image (`lite`): build, `demo`, `validate`, `run --all`, `list`, full test suite inside the container | passed |
| DeepLabCut image (`full`): build, TensorFlow 2.17.1 + DeepLabCut 3.0.3 import, then a video session through the real inference path (ffmpeg → backbone `pd_pose_job` → TensorFlow ResNet-50 → chunk CSVs → merge → analysis → Excel) | passed on CPU with a **randomly initialised** 9-landmark ResNet-50 test model (660 frames, 320×256 crop, 15.9 fps). This proves the plumbing, not the landmark accuracy |
| Dashboard in a browser (headless Chrome): all five tabs render, a run started from the Analysis tab finishes and its results appear | passed |

## Not yet exercised

| Item | Why / what is needed |
|---|---|
| DeepLabCut inference with the real Schroeder Lab weights (ResNet-101, snapshot-440000) in the container | the weights are not in the repository. Same code path as the test model above. First real run: put the model in `data/models` and compare a short clip with the Claudius landmarks |
| GPU inside Docker | no GPU on the build machine. The image installs `tensorflow[and-cuda]`, and `docker-compose.gpu.yml` requests the GPU |
| Building exactly as shipped (Docker Hub `python:3.12-slim`, `apt-get install ffmpeg`, CPU PyTorch from download.pytorch.org, `tensorflow[and-cuda]`) | the build machine was rate-limited by Docker Hub and could not reach Debian mirrors or download.pytorch.org. It was built on an equivalent Python 3.12 Debian base with a static ffmpeg, PyPI torch and CPU TensorFlow (`--build-arg TF_SPEC=tensorflow==2.17.1`). The shipped defaults are the standard combination, but that exact build has not been run |
| Original `measure_pupil.py` | not part of `pupil_dynamics_platform`; re-implemented from its documentation (see METHODS.md) |
