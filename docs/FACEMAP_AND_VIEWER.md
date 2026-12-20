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
  rois:                 # original video pixels; empty = whole frame
    - {name: whisker_pad, x: 100, y: 300, w: 200, h: 150}
```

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
