# ChessArm · Experiment 4

This is an offline study. Run from the Chess Arm Project root in the original Python 3.12 environment with the Experiment 3 assets present. No production weights are installed. Only vision/resolution*.py, vision/test_resolution.py, this file, vision/data/resolution/ and results/resolution/ are new. Do not run a second trainer on an active run.

## Reproduction

Use a clean output directory for a new run. The archive supplies the Experiment 3 manifests and schedule. Restore the images and tile indices using vision/HYBRID.md if missing. The original dataset locations are in results/hybrid/paths.json and manifest.jsonl.gz. Cache generation verifies SHA-256, partition separation and every used 32px crop against the existing tile array. A changed rendering backend may produce different images and should trigger the check. The only duplication intended across experimental conditions is paired treatment of identical examples.

```sh
.venv/bin/python -m vision.resolution_cache
.venv/bin/python -m vision.resolution_data
.venv/bin/python -m vision.resolution_train
.venv/bin/python -m vision.resolution_run
.venv/bin/python -m pytest -q vision/test_*.py
shasum -a 256 -c results/resolution/original.sha256
```

The last Python module resumes the sequence. Its stages can also be invoked individually. After the six seed 42 runs, use vision.resolution_eval select, then vision.resolution_train MODEL ... --seed 43 and --seed 44 for all six new models and H3, H5 and H6. H2 repeats already exist. The runner lists the exact union in its source. Run vision.resolution_eval lock once, then vision.resolution_eval test, vision.resolution_bench, vision.resolution_metrics, vision.resolution_paired, vision.resolution_diag and vision.resolution_report, each via the same Python -m prefix. A .done flag means training completed. A .resume file in the cache stores the last epoch and optimizer. Retain the matching best .pt file if resuming. Do not reuse a locked confirmation split for tuning.

## Pairing

The two 76,800-row schedules are results/hybrid/pair2.csv.gz and pair3.csv.gz. The respective legal/balanced counts are 38,400/38,400 and 19,200/57,600. Every epoch adds 6,400 empty squares from empties.npy, 100 per square. The indices address vision/data/hybrid/tiles.npy or vision/data/resolution/{native,interp}.npy. Training reads only the selected rows. Validation for checkpointing uses vision/data/hybrid/val.npy. The 4,900 train and 420 validation renders used by these arrays have supplied corners. No extra augmentation. The physical radial bands in mm are 0–2, 2–5, 5–8, 8–10 and 10–12 with target weights 20/25/25/15/15 percent. Angles cover the full circle. Exact sample membership from Experiment 3 takes precedence over resampling.

Each epoch uses sampler seed 500 + model seed with state carried across epochs. Cross entropy uses count to the power −0.4. AdamW starts at 0.003 with cosine decay to 0.0002 over ten epochs. Batch 256, 325 updates per epoch. Minimum class-balanced validation loss, patience three. Epoch times are cumulative wall time under concurrent CPU load. Peak RSS includes mapped training data. Historical logs lack peak RSS.

The architecture shortlist uses the Experiment 3 weighted score with unchanged RGB-only localization on 100 tune, 320 balanced validation and 100 low-offset validation frames. Weights are 25% legal occupied, 10% synthetic occupied, 15% rare, 10% knight/bishop, 10% extreme displacement, 10% low displacement, 10% perfect boards and 10% assisted moves. Rare means fewer than five original natural examples of the class at that square. Select the best R with and without coordinates for repeats. Among repeated candidates use mean score minus half the population SD and a 0.002 cost penalty at 64. Prefer the visual model if it trails by at most 1 point legal, 0.5 utility, 5 moves, 5 perfect and 3 rare. This is a validation preference. Formal legal non-inferiority requires the paired 95% lower bound above −1 percentage point. No thresholds are tuned.

## Data and interpretation

New independent games use seed 44104, balanced placements 44105, placement RNG seed +100 and scene seed 10000 × split seed + frame ID. New labels, 448 JPEGs and evaluation masks are in vision/data/resolution/newLegal and newSynthetic. camera896 is a secondary rerender of the legal set with matched poses and scaled predicted corners. Noise and optical postprocessing in pixels can differ with image size. It is a distribution shift without retraining. Only the diagnostic stage reads masks and rerenders without neighbors. The primary classifiers receive RGB and, for H2/H3/R1/R3/I1, a normalized square pair. Frozen probabilities are scored first independently and then using the prior and the existing move recognizer at 0.8. The probe scores occupied targets alone. Color uses the top empty/white/black probability group on occupied squares. Calibration uses ten bins. Swap rates condition on true knights and bishops. Pairs use the same 5,000 multinomial bootstrap draws over boards or single-move trials, seed 34300. Confidence intervals are pointwise and conditional on training seed. Seed SD is reported separately. A blank cell denotes unavailable data.

The archive omits bulk JPEGs, masks, cache arrays, optimizer files, raw results/resolution/<split>/outputs.npz and redundant per-error crops. Rebuild in a fresh workspace using the commands above. Each errors.csv.gz row references crops/<frame>/<square>_{H,I,R}.png in its split. H, I and R mean direct 32, bilinear 32→64 and direct 64. Frame ID joins to the underlying source image and frames.json. bench.csv is authoritative for latency. The score tables reuse cached quads where possible, so those timings exclude some stages. Confirmation groups, classes, confusion counts, calibration, per-frame errors, paired intervals, transitions, moves and geometry are separate CSVs. The newLegal hidden table measures target pixels missing compared with a rerender omitting occupied adjacent squares. These diagnostics overlap and cannot establish causality.

The three-seed analysis in paired_seeds.csv holds seeds fixed and resamples games jointly with seed 44007. camera.csv uses seed 42 models. The reviewed narrative in results/resolution/interpretation.html is specific to this run. Retain it to reproduce the review page, or omit it for freshly generated tables. This study reuses six historical weights and trains 24 additional checkpoints. The seed 44 I1, I2 and R2 runs resumed after epoch two. Source JPEGs, training caches and all per-error crop sets remain local. The HTML includes representative panels. The archive includes the earlier H checkpoints, histories and schedules for comparison.
