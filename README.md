# ChessArm

ChessArm simulates an SO-ARM101 robot playing chess in MuJoCo. You can play against Stockfish, watch the arm execute captures, or ask a camera model to identify a move from a single overhead image. The vision demo runs without a physical board, webcam, or ArUco markers.

| Simulated camera after e2–e4 | Detected corners and fitted grid |
|:---:|:---:|
| ![Overhead render of a white pawn on e4](results/markerless/frame.png) | ![The detected board with its 64 squares outlined](results/markerless/grid.png) |

## Play against the simulated arm

With Python dependencies and Stockfish installed as described below, run `./sim autonomous` and open [the local board](http://127.0.0.1:8765). Keep the terminal running. Stop with Ctrl+C. Use `--port 8766` if the default port is occupied.

1. Select a white piece and a highlighted destination. The simulator places the piece directly and lets it settle. Black uses the physical gripper in MuJoCo.
2. The overhead camera reads the position. The observer receives RGB and the previous confirmed board. The controller compares the independently inferred legal move to the requested one before updating the game.
3. Stockfish selects Black’s reply. Watch the side camera as the arm performs each transfer. When the arm parks, the same visual check runs again.
4. If recognition fails, use **Rescan** to observe the scene again without replaying the transfer. Persistent mismatches or physics failures require **New game**. Starting over clears the current game.

The board displays the last confirmed position. Vision verifies occupancy by color and legal transitions. Same-color piece swaps can go undetected. Only queen promotion is supported, with one spare per side. The arm estimates pickup XY from RGB, with fixed gripper heights and a calibrated overhead mount. MuJoCo still provides collision checks, inventory and placement diagnostics. This is a simulation-only feedback loop.

### Camera-guided pickups

Before Black moves, [grasp.py](vision/grasp.py) fits the board grid and projects the expected piece mesh into the camera image. It matches the silhouette against the rendered colors to estimate the actual base location, including small offsets within a square. The board plane and camera mount map pixels to robot-base millimeters. The destination uses the detected grid. Tray slots have fixed coordinates. The displayed fit is a template similarity score, not a probability.

If the board or any pickup is unclear, the arm stays parked. **Rescan** retries localization before the first transfer. After motion, **Rescan** only checks the result. Multi-transfer moves use a single preflight frame. The simulated mount, materials, orientation and geometry must match the calibration. This method has not been tested on hardware.

Run `./sim grasp-check` to shift five pawns and knights by 5–6 mm across separate trials. It checks the estimated pickup error against MuJoCo and verifies each completed move visually. The normal board still uses two clicks and snaps White to square centers.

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

## Synthetic benchmark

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
- See the [simulation guide](RUN_SIM.md) for camera previews and motion checks, and the [vision guide](vision/MARKERLESS.md) for training and exports. The dataset is already present in a clone, so skip generation.
- The project draws inspiration from [V. Kakarla's SO-ARM101 chess robot](https://vkakarla.com/projects/so-arm101-chess-robot). The bundled [SO-101 model](chess-sim/robotstudio_so101/README.md) includes its [upstream license](chess-sim/robotstudio_so101/LICENSE).
