"""The existing Pupil Dynamics technical backbone, copied unchanged.

Source: Jaden's ``sci3990/pupil_dynamics_platform/backend/pupil_dynamics`` (laptop copy,
read 2026-12-19). Only the import paths were changed (``pupil_dynamics.`` ->
``pupil_platform.backbone.``); the code is otherwise byte-for-byte the original:

- ``science/``   pure numpy/pandas/scipy core: timestamps + stimulus alignment, DLC
                  geometry, coordinate cleaning + Savitzky-Golay kinematics, mean + k·SD
                  threshold, trial/stimulus summaries, blinks, stats (legacy parity tested)
- ``adapters/``  MATLAB ``packed`` metadata, DLC/legacy pose tables, ffmpeg video probe
- ``pd_pose_job.py``  TensorFlow DeepLabCut inference through an ffmpeg pipe (the MASSIVE
                  job, generalised from run_dlc_tf_mj2.py)
- ``synthetic.py`` synthetic session generator used by the original tests

The new platform (``pupil_platform/*.py``) calls into this package; it does not
re-implement it. To update, copy the files again and run ``pytest tests/backbone``.
"""
