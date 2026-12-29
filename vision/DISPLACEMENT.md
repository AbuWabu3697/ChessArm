# ChessArm displacement experiment

This run is isolated from live play. Leave vision/models/pieces.pt and board.pt in place. The candidate under results/displacement is an ordinary PieceCNN state dict selected by validation accuracy only. No chess engine or robot action is needed for evaluation.

## Reproduction

Start in a fresh copy of the project with its original vision/data/boards dataset (1,000 images and labels.jsonl from seed 42), models, and results/drop_trials_42.csv. Do not run over an existing experiment. The new dataset and evaluation directories must be absent. Use the project environment with the editable checkmate-arm-starter installed. The measured Mac CPU run used Python 3.12.10, PyTorch 2.7.1, NumPy 2.5.5, OpenCV 5.1.0, MuJoCo 4.2.0 and chess 2.0.0.

```sh
mkdir results/displacement
cp -n vision/models/pieces.pt results/displacement/baseline.pt
.venv/bin/python -m vision.displaced_data
.venv/bin/python -m vision.verify vision/data/displaced > results/displacement/audit.json
.venv/bin/python -m vision.displaced_audit > results/displacement/coverage.json
.venv/bin/python -m vision.recognition --root vision/data/displaced --epochs 15 --output results/displacement/candidate.pt --history results/displacement/history.jsonl
.venv/bin/python -m vision.displaced_eval
.venv/bin/python -m vision.displaced_replay
.venv/bin/python -m vision.displaced_neighbors
.venv/bin/python -m vision.displaced_report
.venv/bin/python -m pytest -q vision/test_*.py
```

To evaluate the two saved checkpoints again, use a fresh results/displacement directory containing only baseline.pt, candidate.pt and history.jsonl. Run the last five commands with both datasets available. The optional review.html fragment contains interpretation for this specific run and should be left out when producing a new report.

## Files and controls

- Modified vision/generate_dataset.py to accept optional right/up offsets in mm and save optional diagnostic masks. The original random draw still occurs so the rest of each camera, yaw and noise sequence stays paired. Default generation is unchanged.
- Modified vision/recognition.py to accept an alternate data root and log weighted loss and accuracy. No change to PieceCNN, tiles, normalization, optimizer, class weights or model selection. The original checkpoint is copied before training. Neural seed 42, CPU with four threads, 15 epochs, 200 batches of 256 per epoch, AdamW with default weight decay, cosine LR 0.003 to 0.0002. Training and validation use annotated corners as before.
- Added vision/displaced_data.py and displaced_audit.py. Data in vision/data/displaced uses 800 train / 100 validation / 200 test frames, respectively 51,200 / 6,400 / 12,800 tiles. The first two partitions reuse the baseline training and validation games within the same split. Offsets use separate seeds 12001 / 12002 / 12003. Seed 12004 generates one test position per new game with unique render seeds. All test layouts exclude every baseline layout. The manifest records every seed, FEN, move list, offset, yaw and camera style. Render uses the original 448 px MuJoCo scene and Embree ray tracer. Static kinematics and conservative enclosing discs protect against inter-piece intersections. No dynamic settling, tipping or gripper tests. At extreme board edges a base can overhang while its center stays on its square.
- For each split, randomly permute radial band quotas of 20/25/25/15/15 percent. Within each band sample radius and direction uniformly, resampling when needed to keep meshes and collision cylinders separate. Adjacent placements are dependent. Yaw stays uniform over the full circle. The old training data had independent ±3 mm axis jitter, observed maximum radius 4.207 mm. Both sets use random legal games, with their natural position and class imbalance.
- Added vision/displaced_eval.py. Frozen image-only path uses YOLO Pose board.pt, the existing grid fitter, 24 px per square plus 4 px on each side, RGB normalization and fixed square coordinates. Ground truth and masks are read for scoring only. A separate call to autonomous.observe receives a reconstructed prior position, including promotion handling. For each model we check the two passes agree on all raw labels. The prior is correct for each frame, so this measures one move at a time. The original 100 test frames form an additional regression check.
- Added vision/displaced_replay.py for the old seed-42 d5 scenarios, and vision/displaced_report.py for the self-contained report. Seed 12005 resamples paired test boards for the occupied accuracy interval. This interval does not estimate training-seed variance. Timing is wall-clock CPU inference and varies by machine.
- Results under results/displacement include history.jsonl, audit.json, coverage.json, checkpoints, matrices (rows follow the column order), replay.csv and per-board frames.csv. In paired/errors.csv and squares.csv, frame is a five-digit ID. Find paired/FRAME/camera.png, rect.png and SQUARE.png for each error. The input crop is lossless and shared when both models fail. Offsets and yaw refer to the true occupying piece, so empty squares have blank values. The eight-neighbor list uses square:symbol. The other pieces' offsets are available from squares.csv. The 200 × 200 rectification includes the context border. No masks enter the networks.

- Added vision/displaced_neighbors.py and optional omission of neighbors during rendering. This post-test analysis uses only incorrect retrained occupied predictions at 8–12 mm with at least one adjacent piece. It hides the eight surrounding squares' pieces after positioning, retaining all other geometry, noise, JPEG settings and the original image's inferred homography. Results in neighbors.csv are conditional on an initial error, so they cannot estimate the net benefit of removing neighbors across the full dataset.
