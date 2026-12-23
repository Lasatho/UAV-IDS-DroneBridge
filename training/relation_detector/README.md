# Relation detector

Detector of the frozen models: branch scores of the world models plus a linear relation head on the error traces of
the Hydra branches. Frozen variants (branches, columns, epochs, seeds) in `frozen_variants.json`.

| File | Purpose |
|---|---|
| `head_lib.py` | error traces, window statistics, generator catalogue, linear head (fit, store, score) |
| `head_fit.py` | fits the head of one family and seed on mission half T1, calibration windows of half T2 |
| `mission_scores.py` | score columns per mission (normal val/test and synthetic segments, or attack missions with `--attacks`) for a model, branch or head |
| `attack_intervals.py` | attack interval and take-off time per attack mission, cache of the attack missions |
| `baselines.py` | comparison methods on the raw channels (zmax, dzmax, CUSUM, isolation forest, GPS-EKF distance), used by `mission_scores.py BASE=CKPT` |
| `attack_eval.py` | attack evaluation of detectors and comparison methods on the same mission stage, with checks against the frozen reference |
| `mission_eval.py` | mission level: mgpd0 with Bonferroni over the branches of a variant, comparison against V0 |
| `window_alarm.py` | window level: per-branch empirical calibration, min p, threshold |
| `detector*.py` | calibration and alarm stages used by `mission_eval.py` |

Run from `training/` with the training environment; scripts are CPU only (`CUDA_VISIBLE_DEVICES=`).
