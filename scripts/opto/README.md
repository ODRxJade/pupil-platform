# Per-patch DMD optogenetics analysis (prototype)

`patch_analysis.py` relates pupil size and fast eye movements to each DMD stimulation patch, using the real flash times. It was written for the Claudius 2026-10-19 recording and is not yet part of the dashboard.

Inputs, from the original recording folder (`<root>/daisuke_resources/19102026/`):

- `Claudius_2026-10-19_1_1.mat`: `packed.DMDOnsetTime`, `packed.mDMDidx`, `packed.mlaserAmp` and `packed.expt`
- `CCFBL_584x450pix_8x16patch_l_Claudius_randSeq1500.mat`: `presentationOrder`, which maps DMDidx (1-1500) to a patch (1-118)
- `CCFBL_584x450pix_8x16patch_l_Claudius.mat`: the patch masks (`image4OI`) and `camImg`, which gives bregma, lambda and mm per pixel

It also reads the platform's results for that session (`<outputs>/right/frames.csv.gz`).

```bash
python -I scripts/opto/patch_analysis.py <root> data/outputs/Claudius_2026-10-19
```

The results go in `<outputs>/patterns/`:

- `patch_summary.csv`
- `amp_split.csv`
- `map_pupil_response.png`
- `map_fast_movement.png`
- `eta_pupil.png`
- `analysis_log.json`

Method: the pupil diameter is detrended (10 s running mean removed) and z-scored within each block. The response is the mean over 0.5?1.5 s minus the mean over ?0.25?0 s. Significance comes from a permutation test that shuffles patch labels (2000 shuffles), with BH-FDR across the 118 patches.
