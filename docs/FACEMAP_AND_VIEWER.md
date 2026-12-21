# Facemap stage and the synced viewer

## Why Facemap is a stage, not the backbone

| Need | This platform (DeepLabCut + backbone) | Facemap |
|---|---|---|
| Pupil centre X/Y, diameter | 4 pupil landmarks (Schroeder ResNet-101), validated against MASSIVE to < 0.01 px | Gaussian fit inside a drawn box (area + centre of mass), no landmarks |
| Eyelid, blinks, fast movements, stimulus/opto alignment, trial stats, Excel | yes | no |
| Face motion (whisking, sniffing, licking) | **via Facemap** | motion SVD per region |
| Face keypoints | **via Facemap** (optional) | eye corners, nose, whiskers, mouth (side-view face cameras) |
| Video + traces GUI | **Viewer tab** (browser, Docker) | PyQt desktop app |

Facemap (Syeda et al. 2024, *Nature Neuroscience*, github.com/MouseLand/facemap) is
GPL-3.0. It is installed in the `full` image and imported as a library; distributing the
platform together with it means the platform should be released under a GPL-3.0-compatible
licence.

## Turning it on

Intake tab → *Facemap face motion* (or `face:` in `session.yaml`):

```yaml
face:
  enabled: true
  keypoints: false      # Facemap face keypoints; check them in the Viewer first
  svd_components: 10
  sbin: 4
  keypoints_box: [0, 0, 1100, 800]   # face area for the keypoint network
  rois:                 # original video pixels; empty = whole frame
    - {name: whisker_pad, x: 330, y: 330, w: 250, h: 200}
    - {name: snout, x: 120, y: 300, w: 200, h: 260}
```

These boxes were measured on Claudius 2026-10-19 (1280x1024). On Caligula 2026-08-26 the face sits
about 50 px lower (whisker pad ~330,380,270,190; snout ~150,360,190,250), and the floor mesh starts
near y=650, so `keypoints_box: [0, 0, 1100, 650]` fits both. Check the boxes on frame 0 in the
Intake tab for every animal: they move with head-plate position.

### Tested on Claudius (60 s, Facemap 1.0.8, CPU)

* Usable keypoints (mean likelihood): eye corners 0.60–0.83, nose tip 0.75–0.85, nose
  bottom/top 0.57–0.71, whiskers I–III 0.55–0.67. Nose(r) is jittery. Likelihoods cluster at
  0.5–0.85, so treat 0.6 as a soft guide for these points, not a hard cutoff.
* Not visible in this camera view, dropped by default (`keypoints_exclude`): mouth, lower lip,
  paw, nose bridge.
* No pupil centre: Facemap's eye points are the eyelid corners. Pupil centre and diameter
  stay with DeepLabCut.
* Motion SVD: full 1280x1024 frame ran out of memory on an 8 GB machine; the face at half size
  with `sbin: 4` took 22 s for 1,800 frames and ~2 GB.
* Keypoints: ~3 fps on CPU. The image's PyTorch is CPU-only (a CUDA PyTorch conflicts with
  TensorFlow's CUDA libraries), so keypoints on long sessions are slow; motion SVD is not affected.
* Facemap 1.0.8 bug worked around here: `Pose(bbox=[])` shares its default list between
  instances, so a second video reused the first one's box. The platform always passes a fresh box.

### Full sessions (laptop RTX 4060, WSL, 2026-12-21)

| Session | Frames | DeepLabCut (GPU) | Preview | Facemap motion SVD | Confident pupil |
|---|---|---|---|---|---|
| Claudius 2026-10-19 (30 Hz) | 71,269 | 16.6 min | 10.1 min | 19.0 min | 99.97 % |
| Caligula 2026-08-26 (60 Hz) | 92,654 | 22 min | 8 min | 17.2 min | 99.67 % |
| Tiberius 2026-07-10 (tracking only) | 307,212 | 85 min (USB drive) | 32.9 min | 48.2 min | 95.8 % |

* Keypoints on the 9,000-frame Claudius clip: 13.6 fps on CPU in batches of 8 (11 min alone).
  Facemap 1.0.8's `predict_landmarks` returns `(predictions, metadata)`; earlier code took it as
  an array, so keypoints were always skipped. Fixed.
* Memory: the motion SVD peaked at ~4–5 GB on 300k frames. Running it at the same time as a
  DeepLabCut job ran WSL (8 GB) out of memory; run sessions one at a time on 8 GB machines.
* Facemap's `_proc.npy` keeps 100 motion-SVD components (`proc_components`), not 500.

Per eye, in `outputs/<session>/<eye>/`:

* `face/face_features.csv.gz`: `motion_<region>`, `motsvd_<region>_<k>` and (if on)
  `kp_<bodypart>_{x,y,likelihood}`, one row per frame, same frame index as the pupil.
* `face/preview_proc.npy`: Facemap's own file; opens in the Facemap desktop GUI.
* the Excel workbook gains a `face` sheet with `t_s` (eyeTimes) next to every row.

Facemap reads the H.264 preview (below), because it uses OpenCV, which cannot decode `.mj2`.

## The viewer

Every analysed eye gets:

* `preview.mp4`: H.264 copy of the eye video, frame *i* = original frame *i* (input frames are
  re-stamped at the container rate, no drops or duplicates; checked by `tests/test_viewer_face.py`).
* `viewer/meta.json` + `viewer/data.bin`: every trace and landmark as float32.

The Viewer tab (or `pupil-platform viewer`, port 8502) plays the video with the DeepLabCut
points, the pupil centre/diameter circle and Facemap keypoints drawn on it, with scrolling
traces (pupil diameter, centre X/Y, speed, face motion, SVD components) under a cursor locked
to the frame. Stimulus periods and blinks are shaded and fast movements ticked. Click or drag a
trace to jump; Space plays; ←/→ step one frame; Shift+←/→ one second; buttons jump to the
next trial or event.

Sessions analysed before this existed: `pupil-platform build-viewer <session>` (or the button
in the Viewer tab) writes the preview and viewer data without re-running the analysis.

The server is a read-only Tornado app serving only `data/outputs` (Range requests, so the
browser can seek inside long videos). Docker maps port 8502 next to 8501.
