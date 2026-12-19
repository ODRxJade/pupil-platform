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

## GPU, real weights, real recordings (2026-12-20)

Run on a laptop RTX 4060 (8 GB), WSL2 Ubuntu 24.04, with the same packages as the `full` image (TensorFlow 2.17.1 `and-cuda`, DeepLabCut 3.0.3) and the Schroeder Lab ResNet-101 shuffle 1, snapshot-440000. Frames per second is DeepLabCut inference only. GPU utilisation is the median of `nvidia-smi` samples while busy.

| Frame size | Batch | GPU fps | GPU util | GPU memory |
|---|---|---|---|---|
| eye crop 400x320 | 1 | 39 | 44 % | 3.3 GB |
| eye crop 400x320 | **8** | **67** (85 sustained) | 71 % | 5.8 GB |
| eye crop 400x320 | 32 / 64 / 128 | 47 / 41 / 32 | 63–94 % | 5.9–7.3 GB |
| full 1280x1024 | 1 | 9.0 | 79 % | 3.0 GB |
| full 1280x1024 | 8 | 8.0 | 91 % | 7.5 GB |
| full 1280x1024 | ≥16 | out of memory | | |

On the CPU (same machine) it runs at 0.67 fps for full frames and 5.0 fps for the crop. The default GPU batch is now 8, because 64 ran out of memory at full frame. Batches larger than 8 are slower for the crop: decoding JPEG2000 frames and the CPU part of DeepLabCut become the limit.

On the same frames, the landmarks match the MASSIVE cluster runs: median difference 0.002–0.009 px per landmark, likelihood above or below 0.6 agrees on 100 % of frames, and vertical diameter r = 0.98. This holds for crop and full frame alike.

| 10-min pass (video → DLC on GPU → analysis) | Frames | Pupil points ≥0.6 | Blinks | Interp. / invalid | Diameter median (IQR) | Trials | vs MASSIVE |
|---|---|---|---|---|---|---|---|
| Claudius 2026-10-19 (30 Hz, crop 560,100,400,320) | 18,000 | 99.98 % | 2 | 3 / 0 | 20.0 px (19.3–21.3) | 4/4 | median 0.003–0.008 px, diameter r = 0.987 |
| Caligula 2026-08-26 (56.8 Hz, crop 556,145,400,320 from a 64-frame probe) | 36,000 | 99.94 % | 10 | 14 / 9 | 21.6 px (19.5–24.2) | 47/47 | no earlier landmarks |

Both ran unattended with no warnings, and the alignment error was 15 ms or less. A cropped run of a whole 40-min recording takes about 20–25 min on this GPU; a full-frame run takes about 2.2 h. Keep the computer from sleeping during long runs: sleep pauses inference.

## Not yet exercised

| Item | Why / what is needed |
|---|---|
| DeepLabCut inference with the real Schroeder Lab weights inside the Docker container (run natively in WSL2 with the same packages, see above) | the weights are not in the repository. Same code path as the test model above. First real run: put the model in `data/models` and compare a short clip with the Claudius landmarks |
| GPU inside Docker | no GPU on the build machine. The image installs `tensorflow[and-cuda]`, and `docker-compose.gpu.yml` requests the GPU |
| Building exactly as shipped (Docker Hub `python:3.12-slim`, `apt-get install ffmpeg`, CPU PyTorch from download.pytorch.org, `tensorflow[and-cuda]`) | the build machine was rate-limited by Docker Hub and could not reach Debian mirrors or download.pytorch.org. It was built on an equivalent Python 3.12 Debian base with a static ffmpeg, PyPI torch and CPU TensorFlow (`--build-arg TF_SPEC=tensorflow==2.17.1`). The shipped defaults are the standard combination, but that exact build has not been run |
| Original `measure_pupil.py` | not part of `pupil_dynamics_platform`; re-implemented from its documentation (see METHODS.md) |
