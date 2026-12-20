# Getting started (for lab members)

This takes about 20 minutes the first time, most of it waiting for a download.

## 1. Install Docker (once)

- **Windows / macOS:** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and start it. On Windows, accept the WSL 2 option when asked.
- **Linux:** install Docker Engine and the Compose plugin.
- **GPU (optional, NVIDIA only):** Windows needs a current NVIDIA driver (Docker Desktop passes the GPU through WSL 2). Linux needs the driver plus the NVIDIA Container Toolkit. Check with `docker run --rm --gpus all nvidia/cuda:12.3.2-base-ubuntu22.04 nvidia-smi`.

## 2. Get the platform

```bash
git clone https://github.com/ODRxJade/pupil-platform.git
cd pupil-platform
docker compose pull
```

`docker compose pull` downloads the ready-made image (`ghcr.io/odrxjade/pupil-platform:full`), the same one that was built and tested on GitHub. Nothing has to be compiled on your computer.

## 3. Get the DeepLabCut model (once)

```bash
docker compose run --rm pupil pupil-platform get-model
```

This downloads the Schroeder Lab pupil model (CC BY 4.0, <https://doi.org/10.25377/sussex.24072354.v1>) into `data/models/MousePupilAug2-trainset95shuffle1/`. It takes only the files the platform needs, about 180 MB. If you already have the model folder, copy it there instead.

## 4. Start it

```bash
docker compose up                                                   # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up   # NVIDIA GPU
```

Open <http://localhost:8501>. Stop it with `Ctrl+C`, or with `docker compose down`. Your data and results stay in `data/`. To update later, run `git pull` and `docker compose pull` again.

To try it before using your own data: `docker compose run --rm pupil pupil-platform demo` makes a SYNTHETIC session that you can run from the **Analysis** tab.
## 5. Analyse a session

1. **Intake.** Make a folder `data/inbox/<session name>/` and copy in the experiment `.mat` and the eye video(s). Put `left` or `right` in each video's file name, for example `Claudius_2026-10-19_left.mj2`. For small files you can upload them in the dashboard instead. Click **Check inputs**. It reports the number of trials, the camera rate, the frame counts and any mismatch.
2. **Analysis.** Choose the session and the compute device (auto, GPU or CPU), leave the defaults, and click **Run analysis**. DeepLabCut on a 40-minute 30 Hz recording takes about 2.5 h on a laptop RTX 4060 and much longer on a CPU. If a run stops, starting it again carries on from where it stopped.
3. **Results.** Download the Excel workbooks or the zip, look at the figures, and explore the interactive trace.
4. **Statistics.** Per-stimulus responses, the session-level tests and the left-vs-right comparison.

You can also skip DeepLabCut by adding the landmark CSV instead of the video, for example `Claudius_left_landmarks.csv`.

## Long runs: keep the computer awake

DeepLabCut on a whole recording takes 20–30 min with a GPU and an eye crop, and hours without. If the computer sleeps, the run pauses, and it continues where it stopped when the computer wakes up. While a run is going:

- **Windows:** Settings → System → Power & battery → Screen and sleep → "When plugged in, put my device to sleep after: Never". Keep it plugged in.
- **macOS:** System Settings → Battery/Energy → "Prevent automatic sleeping when the display is off", or run `caffeinate -i` in a Terminal while it works.
- **Linux:** `systemd-inhibit --what=sleep docker compose up`.

The platform finds the eye by itself (an automatic crop, about 9 times faster than full frames). The crop it chose is shown under **3 · Results**. If it picked the wrong place, type the crop `x,y,w,h` for that eye in **1 · Intake**.

## Something went wrong?

- The **Analysis** tab shows the error and the end of the log. The full log is at `data/outputs/<session>/run.log`.
- `docker compose logs` shows the server log.
- Port 8501 is busy: `PUPIL_PORT=8600 docker compose up` (PowerShell: `$env:PUPIL_PORT=8600; docker compose up`).
