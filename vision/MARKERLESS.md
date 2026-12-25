# Markerless chess vision

From the project root on the configured Mac, try these commands.

```sh
./sim see-move e2e4
./sim scan --before start --out results/my_scan
open results/my_scan/grid.png
./sim test
```

The first command executes one legal opening move in MuJoCo, parks the arm, renders an overhead RGB frame and checks the suggested move against the script. Add --out results/my_move to save that frame and its overlay. Use a fresh output directory each time. The second command reads the bundled example in results/markerless/frame.png. It saves prediction.json and grid.png. Neither command runs the autonomous game.

## Scan another frame

```sh
./sim scan /absolute/path/to/image.jpg --rotate 180
./sim scan /absolute/path/to/image.jpg --before "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --wide
```

Keep the full board visible with White below. Rotation is counterclockwise in degrees and defaults to zero. Coordinates and overlays refer to the rotated image. The optional wide detector was fine-tuned with stronger shifts, rotations, occlusion and perspective changes. Both models were trained on simulation only. Real photos, unfamiliar sets, hands, strong camera tilt and automatic orientation remain unverified.

## How it works

1. A compact Ultralytics YOLO Pose network estimates a8, h8, h1 and a1 on a 96 by 96 image. These are the board boundary corners. No markers or dataset annotations are needed to scan.
2. OpenCV checks the quadrilateral, fits a homography using the internal checkerboard crossings and rejects poorly supported fits.
3. The CNN receives 64 rectified 32 by 32 RGB crops with context and square coordinates. Each output covers empty and six pieces per side. Uppercase denotes White. Review lists piece predictions with a top score below 0.8.
4. With a previous confirmed position, the program sums scores for empty, White and Black. It suggests a move only when all 64 occupancy scores reach 0.8 and exactly one legal move matches. Promotions can be ambiguous. These scores are model outputs, not calibrated probabilities. Confirm manually before changing game state.

## Reproduce

On a fresh machine, extract the project into its own folder, then run the following from that folder. The vision demo requires no Stockfish.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r vision/requirements.txt -e './checkmate-arm-starter[dev]'
chmod +x sim
./sim scan --before start
```

For benchmarks and training, extract VisionBoards.zip at the project root or generate the data with the command below if missing. The archive includes weights and a demo frame, excluding the training set.

```sh
./sim dataset --out vision/data/boards --count 1000 --jobs 3 --seed 42
./sim audit
./sim benchmark --split val
./sim benchmark --split test
```

Training reads the boards manifest directly. Export is optional and requires a new folder. Training replaces the corresponding model weights, so use a separate project copy to keep the originals.

```sh
.venv/bin/python -m vision.pose --export vision/data/yolo
.venv/bin/python -m vision.pose --epochs 45
.venv/bin/python -m vision.adapt_pose
.venv/bin/python -m vision.recognition --epochs 15
```

## Default model results

The 800 training, 100 validation and 100 test frames use separate games. On 100 test frames the detector accepted all boards. Mean corner error fell from 1.986 to 0.240 pixels after refinement. Exact square labels including empty were correct on 6203 of 6400 squares. Only 10 complete boards matched. Occupancy was correct on 6394 squares. With the true previous position provided separately for each image, 93 suggestions were correct, 7 were withheld and none were incorrect. This measures single moves, not uninterrupted game play. See results/pose_test.json for class confusions.
