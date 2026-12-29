# ChessArm experiment 2 · piece identity and square location

All paths are relative to the Chess Arm Project directory. This experimental branch of the pipeline never writes to vision/models or results/displacement. No gameplay defaults change. The local project environment uses Python 3.12, PyTorch, python-chess, Pillow, OpenCV, NumPy, SciPy, MuJoCo and the project's CPU Embree renderer. Install the usual project requirements and editable checkmate-arm-starter first. Run with assertions enabled.

## Inputs

Keep the original vision/data/boards and vision/data/displaced folders, vision/models/board.pt, results/drop_trials_42.csv and results/displacement/{baseline.pt,candidate.pt,history.jsonl,checksums.txt}. Restore the previous experiment following vision/DISPLACEMENT.md if necessary. The downloadable results bundle excludes the large render datasets, which can be regenerated from these inputs.

## Full rerun

Start in a fresh copy without vision/data/bias or results/bias. Keep old results and generated frames in their original location. The generator and training scripts intentionally fail on conflicting outputs. Each command runs to completion before the next. The measured run overlapped rendering, data audit and separate training processes as partitions became ready. A serial reproduction can take longer, with different timing.

```sh
shasum -a 256 -c results/displacement/checksums.txt
mkdir results/bias
.venv/bin/python -m vision.bias_audit
.venv/bin/python -m vision.bias_data > results/bias/render.log
.venv/bin/python -m vision.bias_replay
.venv/bin/python -m vision.bias_verify > results/bias/verified.json
.venv/bin/python -m vision.bias_audit
.venv/bin/python -m vision.bias_train C
.venv/bin/python -m vision.bias_train D
.venv/bin/python -m vision.bias_train U
.venv/bin/python -m vision.bias_eval
.venv/bin/python -m vision.bias_metrics
.venv/bin/python -m vision.bias_report
.venv/bin/python -m pytest -q vision/test_*.py
```

For evaluation only, use a fresh results/bias containing U.pt, C.pt, D.pt, their JSONL histories and the distribution CSVs. Supply both previous checkpoints and all generated data. Start with bias_eval. To rebuild the report from the archive, keep its CSVs, compressed predictions, examples and logs together and run bias_report. The optional review.html fragment contains commentary for this specific run. Remove that fragment before summarizing another run. Source additions are vision/bias_*.py, vision/test_bias.py and this file. No original source files were edited in experiment 2.

## Design

A and B are byte-preserved historical checkpoints. Square locations in both training sets are identical. There are 800 training layouts, 100 validation frames and 100 or 200 historical test frames. Both train on all 51,200 crops per epoch. A has ±3 mm jitter along each axis. B uses the multi-band displacement generator. Neural training seed 42, documented 15 epochs, class-weighted cross entropy, AdamW, cosine schedule. Original A history and historical wall times are unavailable. B has archived training and validation history. A and B are evaluated as supplied.

New data are generated with bias_data. Seeds for val, balanced, control, synthetic, legal, probe are 23101 through 23106 respectively. The render seed is 10,000 times the split seed plus the zero-based image index, except U shares C's render seeds within the training partition and the single-piece diagnostic reuses one seed per class within that diagnostic. Validation and test use independent seeds and configurations. A separate d5 replay reproduces the seed-42 drops on the same five previous layouts. Labels, full offsets in mm, yaw and style appear in the manifests. Synthetic FEN strings encode occupancy and do not assert chess legality.

A balanced block consists of 64 cyclic shifts of a randomly permuted list of occupied slots on a shuffled board. Each type occurs once, three times or twice per color per layout following the repeating sequence 1, 3, 2, 2, 2. Fifty blocks yield 3,200 boards of 12, 36 or 24 pieces, 76,800 occupied crops and 128,000 empty crops. Every class-square combination receives exactly 100 placements including 20, 25, 25, 15, 15 per radial band. Radii sampled uniformly within each band, headings and yaw over the full circle. Shape-enclosing discs constrain spacing, resampling on collision. Poses are assigned in MuJoCo before Embree rendering. No dynamics, contact settling or hardware evaluation. Renderer style, perspective, shadow and camera jitter distributions match the previous experiment.

U uses those same 3,200 occupied layouts, styles and camera seeds with different piece identities. For each occupied square, sample from historical class frequencies plus 0.1 smoothing per class, subject to a per-side inventory cap of 9 pawns and 4 of each other piece. New radial bands are sampled independently at the same target proportions. C versus U compares balanced versus frequency-weighted class assignment, controlling render count, locations and occupied count. Realized class weights, interactions and offsets can differ. Comparing B and C also changes the quantity of data, selection criterion, negative sampling and layout realism.

Validation and synthetic test each contain 320 distinct layouts, 20,480 crops, ten per occupied class-square pair. Each pair covers all five bands. For the two bands assigned an odd number of examples in expectation, residuals are randomized. Legal test adds 120 distinct random games with 10–120 plies or earlier end. All test positions in the new splits exclude historical layouts. Fixed relocation probes use 768 single-piece renders, 12 classes by 64 squares, controlled 3 mm right and 4 mm up, camera, lighting and yaw matched within class. Only the lone occupied target is scored in probe tables.

## Training

C and U reuse PieceCNN. Five convolution blocks produce 256 features. The classifier appends (file−3.5)/3.5 and (rank−3.5)/3.5 using zero-based indices, then applies a 258→96→13 head. D drops the xy buffer and uses only the first 256 columns of the identically initialized head. The extractor, remaining weights, input tiles, order and labels match C. At inference the fixed square grid is still used to extract and reassemble crops. Removing explicit coordinates cannot remove visual location cues such as perspective.

Seed 42 for initialization and 542 for the sampling generator. Each epoch takes all occupied samples and 100 randomly selected empties per square. All 13 classes therefore have 6,400 examples each in C and D. U retains natural frequency differences among occupied classes. Weighted cross entropy uses sampled count raised to −0.4. Validation loss weights all classes equally and is evaluated on the entire validation set with projected training-style corners. Minimum validation loss selects the checkpoint with three-epoch patience. Ten epochs of 325 batches of 256 versus historical 15 × 200. AdamW default decay, cosine learning rate from 0.003 to 0.0002. CPU with two training threads per process. One training seed per model, duration excludes loading and rendering. Alternative seeds can be trained with --seed and are saved separately. Selection never uses test performance.

## Evaluation and output files

The model order is A, B, U, C, D. Summary includes all 64 squares for each localized board. The primary d5 metric additionally filters square d5. Labels are .PNBRQKpnbrqk with uppercase White. Accuracy by displacement and rotation is computed only for occupied squares. Camera orientation is fixed White below. Synthetic yaw is relative to default mesh direction and d5 uses the signed MuJoCo yaw equivalent of the requested clockwise rotation. Timing includes one shared pose estimate per frame and the unchanged RGB tile extraction, 24 pixels with four context pixels on each side. Images, predicted labels, independently grouped occupancy and confidence are frozen before prior-board scoring. The assisted routine mirrors the existing legal matcher and promotion exception without duplicating the timed inference pass.

- summary.csv, classes.csv, confusion.csv and groups.csv give metrics by benchmark. The combination field concatenates symbol and square. Missing categories have zero support. The probe rows score only target pieces. Synthetic and probe move metrics are inapplicable.
- intervals.csv reports paired estimates as fractions. Resampling uses 5,000 board-level draws seeded at 23200. Scores condition on accepted frames for individual labels. A missed localization counts against perfect reconstruction and assisted moves. D5 repeats and low-offset clusters are not independent games.
- Dataset subfolders contain frames.csv, predictions.csv.gz, and selected camera, board and crop examples. DX is positive right and DY positive up. Blank displacement means empty. Group codes are w, b or dot. Numbered subfolders start with the model recording the error.
- synthetic/substitutions.csv.gz contains every coordinate swap for occupied crops. sensitivity.csv groups substitutions by class, original frequency, destination or ordered square pair. The rate of label changes is distinct from the proportion of originally correct cases made wrong. Predictions use fixed visual features across all alternative coordinate pairs. D has no substitute inputs.
- The displacement distribution files include per-class-square counts and per-class totals. Raw empty counts are before subsampling. Train logs record per-epoch online training and validation metrics, selected epoch and elapsed seconds.
