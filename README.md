# ChessArm

ChessArm simulates an SO-ARM101 robot playing chess in MuJoCo. You can play against Stockfish, watch the arm execute captures, or ask a camera model to identify a move from a single overhead image. The vision demo runs without a physical board, webcam, or ArUco markers.

| Simulated camera after e2–e4 | Detected corners and fitted grid |
|:---:|:---:|
| ![Overhead render of a white pawn on e4](results/markerless/frame.png) | ![The detected board with its 64 squares outlined](results/markerless/grid.png) |

## Project status

**Working in simulation.** A human can drag and rotate White's pieces. A markerless overhead camera observes the move, the chess engine chooses Black's reply, and the arm attempts the transfer. The observer checks the result before play continues. [Try the demo](#play-against-the-simulated-arm) or [run the scripted capture trials](#dragging-and-randomized-capture-tests).

**Research results.** We tested ten classifier configurations across three training seeds on 200 new legal positions and 320 new balanced synthetic boards. The table uses the same legal positions for every model. The demo still loads the original gameplay weights. These offline results measure perception and move recognition, not successful robot grasps.

| Model | Input | Square coordinates | Occupied pieces correct | Entire board correct | Moves recognized |
|---|---|---|---:|---:|---:|
| H2 · previous reference | 32 × 32 | Yes | 94.58% | 25.33% | 72.83% |
| H3 · matched baseline | 32 × 32 | Yes | 93.75% | 20.83% | 73.67% |
| **R3 · selected on validation** | **64 × 64** | **Yes** | **96.66%** | **44.17%** | **84.33%** |
| R4 · pixel-only comparison | 64 × 64 | No | 96.36% | 41.17% | 84.83% |

The CNN labels all 64 squares independently. Move recognition also uses the previous position and legal moves, so it can recover a move even if the CNN confuses a stationary knight with a bishop of the same color. No incorrect move was accepted on these confirmation trials. More than half the boards still contained a classification error.

### What the four experiments established

| Study and reproduction guide | Finding | Offline report |
|---|---|---|
| [1 · Displacement](vision/DISPLACEMENT.md) | Training on physically displaced and rotated pieces improved robustness to human placement. | [Displacement](studies/displacement/ChessArm-Displacement.html) |
| [2 · Position bias](vision/BIAS.md) | Changing the supplied square could change the prediction for identical pixels. Balanced sampling reduced this shortcut. | [Position bias](studies/bias/ChessArm-Position-Bias.html) |
| [3 · Hybrid sampling](vision/HYBRID.md) | Mixing legal positions and balanced placements improved recognition on unusual squares. | [Hybrid](studies/hybrid/ChessArm-Hybrid.html) |
| [4 · Resolution](vision/RESOLUTION.md) | R3 reduced occupied-piece errors by 46.7% and knight–bishop swaps by 45.4% versus matched H3. Direct 64-pixel crops did not consistently outperform upscaled crops. | [Resolution](studies/resolution/ChessArm-Resolution.html) |

Download an HTML report and open it locally to see the plots and examples. See the [study archive](studies/README.md) for checkpoints, [seed averages](studies/resolution/seeds.csv) and [paired confidence intervals](studies/resolution/paired_seeds.csv).

### What comes next

1. **Test physical crop coverage.** Compare wider margins against the current 5.17 mm per side at fixed pixel density. In one R3 run, 23% of occupied errors showed clipping compared with 6.7% of all pieces. Track recovered pieces and new mistakes caused by neighboring pieces separately.
2. **Measure pickup reliability.** Test silhouette matching separately on displaced, rotated and crowded pieces. Record base-center error in millimeters, rejected pickups, collisions and visually verified captures.
3. **Validate before switching gameplay weights.** Compare R3 and R4 in full simulated games, including ambiguous moves and recovery. Track false acceptances alongside missed moves. Keep the current confidence threshold during the comparison.
4. **Validate on hardware when available.** Calibrate a physical camera and board, evaluate real images, then test arm positioning and grasp repeatability.

## Play against the simulated arm

With Python dependencies and Stockfish installed as described below, run `./sim autonomous` and open [the local board](http://127.0.0.1:8765). Keep the terminal running. Stop with Ctrl+C. Use `--port 8766` if the default port is occupied.

1. Drag a white piece onto a highlighted square, or click twice to center it. The simulator places the piece directly and lets it settle. Black uses the physical gripper in MuJoCo.
2. The overhead camera reads the position. The observer receives RGB and the previous confirmed board. The controller compares the independently inferred legal move to the requested one before updating the game.
3. Stockfish selects Black’s reply. Watch the side camera as the arm performs each transfer. When the arm parks, the same visual check runs again.
4. If recognition fails, use **Rescan** to observe the scene again without replaying the transfer. Persistent mismatches or physics failures require **New game**. Starting over clears the current game.

The board displays the last confirmed position. Vision verifies occupancy by color and legal transitions. Same-color piece swaps can go undetected. Only queen promotion is supported, with one spare per side. The arm estimates pickup XY from RGB, with fixed gripper heights and a calibrated overhead mount. MuJoCo still provides collision checks, inventory and placement diagnostics. This is a simulation-only feedback loop.

### Camera-guided pickups

Before Black moves, [grasp.py](vision/grasp.py) fits the board grid and projects the expected piece mesh into the camera image. It matches the silhouette against the rendered colors to estimate the actual base location, including small offsets within a square. The board plane and camera mount map pixels to robot-base millimeters. The destination uses the detected grid. Tray slots have fixed coordinates. The displayed fit is a template similarity score, not a probability.

If the board or any pickup is unclear, the arm stays parked. **Rescan** retries localization before the first transfer. After motion, **Rescan** only checks the result. Multi-transfer moves use a single preflight frame. The simulated mount, materials, orientation and geometry must match the calibration. This method has not been tested on hardware.

Run `./sim grasp-check` to shift five pawns and knights by 5–6 mm across separate trials. It checks the estimated pickup error against MuJoCo and verifies each completed move visually.

### Dragging and randomized capture tests

Set **Rotation** before you move. Drag on the 2D board and release within 12 mm of a legal square center. The pointer marks the requested piece center. Positive horizontal displacement goes right, positive vertical goes up, and positive angles turn clockwise. Escape cancels. A two-click move uses zero displacement. Only the destination piece receives the offset. MuJoCo places the piece on release and simulates settling, without simulating a human hand along the drag path.

**Last drop** shows the requested displacement and rotation. The CNN score is the model's top class score on that square. The move uses color occupancy and chess rules. **Camera pickup** reports the robot's estimated grasp point and its error against simulator truth for the actual pickup. Dragging White affects the pickup directly when Black captures that piece. The 8 mm gate uses an estimated offset, so borderline cases can go either way. Rescanning an unchanged scene may produce the same rejection.

Run a reproducible experiment with a fresh output filename. No browser or Stockfish is required for the scripted recaptures.

```sh
./sim random-test --trials 60 --seed 42 --out results/replay_42.csv
```

Each block of 20 trials uses five White pieces (pawn, knight, bishop, rook, queen) in constructed positions. White captures on d5 and Black attempts Qxd5 after visual confirmation. Each piece gets a centered zero-rotation control and three drops sampled uniformly in radius within 0–4, 4–8 and 8–12 mm, with random direction and yaw. Controls repeat across blocks. Camera, lighting and capture square stay fixed. The CSV records requested positions, predicted move, piece label, model score, pickup error when attempted and final outcome. The reported pickup error refers to the White victim.

| Seed 42, requested offset | Correct White move | Correct piece label | Pickup rejected | Verified recapture |
|---|---:|---:|---:|---:|
| Center | 15/15 | 9/15 | 0 | 15/15 |
| 0–4 mm | 14/15 | 10/15 | 0 | 14/15 |
| 4–8 mm | 14/15 | 10/15 | 1 | 13/15 |
| 8–12 mm | 10/15 | 5/15 | 9 | 1/15 |

See [trial results](results/drop_trials_42.csv). Seven moves were withheld and ten pickup plans were rejected. All 43 attempted recaptures passed, with 0.128 mm mean pickup XY error on the accepted cases. These are controlled simulation results for one capture square. They do not isolate yaw from displacement or establish accuracy on hardware.

For a repeatable test without the browser, run `./sim autonomous --demo 10`. Stockfish chooses both sides for up to ten rounds. Only Black uses the gripper.

## Quick start

Tested on macOS with Python 3.12. The trained weights and example images are included. The first three demos below run on CPU without Stockfish.

```sh
git clone https://github.com/AbuWabu3697/ChessArm.git
cd ChessArm
python3.12 -m venv .venv
.venv/bin/python -m pip install -r vision/requirements.txt -e './checkmate-arm-starter[dev]'
./sim scan --before start
./sim see-move e2e4
./sim demo
```

The scan should print `Move suggestion: e2e4`. The second command executes that move in a fresh simulation and reads the resulting frame. The third runs a capture sequence, moving Black's pawn to a tray before placing White's pawn on d5.

For interactive play, install [Stockfish](https://stockfishchess.org/download/) and make sure `stockfish` is on your PATH. On macOS with Homebrew, run `brew install stockfish`.

```sh
./sim play
```

Enter a move such as `e4` or `g1f3`, type `legal` for options, or `quit` to stop. For a graphical session, use `./sim live --human` and enter moves in the terminal.

## Explore the project

| Command | What to expect |
|---|---|
| `./sim live --moves "e2e4 d7d5 e4d5"` | Watch a scripted capture in the MuJoCo viewer. |
| `./sim game --max-moves 10` | Run ten individual turns of Stockfish self-play. |
| `./sim scan --before start --out results/scan1` | Write a grid overlay and predictions to a new directory. |
| `./sim scan board.jpg --rotate 180` | Read a new image after rotating it to place White at the bottom. |
| `./sim audit` | Check the included dataset and labels. |
| `./sim benchmark --split test` | Evaluate recognition on 100 held-out frames. |
| `./sim test` | Run the chess, manipulation, physics and vision tests. |

Use a fresh output directory for each scan. For a recorded example, see the [knight move](chess-sim/knight.mp4).

## How the system works

**Gameplay.** The [game runner](chess-sim/run_game.py) validates moves with python-chess and requests engine replies through Stockfish. The [planner](checkmate-arm-starter/checkmate/plan.py) turns each move into ordered transfers, including captures, castling and promotions. The [simulated arm](chess-sim/sim_arm.py) executes the transfers and checks placement and tilt before the game advances.

**Vision.** [YOLO Pose](vision/pose.py) estimates four board corners. [OpenCV](vision/localize.py) fits a perspective transform to the visible checkerboard intersections. The [CNN](vision/recognition.py) classifies 64 crops as empty or one of twelve colored pieces. The [move matcher](vision/scan.py) groups scores into empty, White and Black. It suggests a move only if exactly one legal move explains the board and every square's winning occupancy score reaches 0.8.

## Original gameplay model benchmark

The [dataset](vision/data/boards) contains 1,000 rendered images from disjoint training, validation and test games, split 800/100/100. The [test report](results/pose_test.json) measures one move at a time with the correct previous position supplied.

| Metric | Held-out result |
|---|---:|
| Boards located | 100 / 100 |
| Mean corner error before and after grid fitting | 1.99 → 0.24 px |
| Exact square labels, including empty | 6,203 / 6,400 (96.92%) |
| Empty, White or Black | 6,394 / 6,400 (99.91%) |
| Boards with every label correct | 10 / 100 |
| Move suggestions | 93 correct, 7 withheld, 0 incorrect |

A knight mistaken for a same-color bishop hurts exact recognition but can leave the move recoverable. This explains why the system tracks moves more reliably than it reconstructs arbitrary boards. Ambiguous promotions require confirmation.

## Limits and further reading

- The detector assumes a visible board oriented with White below. Real camera performance and physical grasps remain untested.
- The [piece meshes](chess-sim/pieces/README.md) give each piece its shape. Simplified cylinders control contact physics.
- See the [simulation guide](RUN_SIM.md) for camera previews and motion checks, and the [vision guide](vision/MARKERLESS.md) for training and exports. The original 1,000-board dataset is included. Later studies generate additional datasets separately.
- The project draws inspiration from [V. Kakarla's SO-ARM101 chess robot](https://vkakarla.com/projects/so-arm101-chess-robot). The bundled [SO-101 model](chess-sim/robotstudio_so101/README.md) includes its [upstream license](chess-sim/robotstudio_so101/LICENSE).
