# Checkmate Arm: simulation

An SO-ARM101 in MuJoCo that picks and places chess pieces, driven by Stockfish.

Put this folder next to `checkmate-arm-starter`, then:

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e ../checkmate-arm-starter
    python first_move.py            # saves first_move.mp4 and three pictures
    python first_move.py --view     # live window (macOS: mjpython first_move.py --view)
    python play.py --stockfish /path/to/stockfish
    python evaluate.py              # scripted success rate by move type
    mjpython play_human.py          # you play the arm; the overhead camera reads your moves

## The app: your real board against the robot

    pip install -r requirements-app.txt
    python app.py                   # open http://localhost:8000   (--lan: reachable from your phone)

1. Set the pieces up in the starting position and point a webcam at the board, as high and
   as straight down as you can manage.
2. Camera tab > **Auto-detect board**. If it can't (low angles, folding boards), **Click corners**:
   a1, h1, h8, a8, plus the two ends of the hinge if your board folds and doesn't lie flat.
   The grid snaps onto the real square corners and the app reports how well it fits.
3. The app checks the setup: all 32 pieces where they should be. It names any square that looks
   wrong; fix it, or press Start anyway if the square is fine.
4. Play on the real board. When your hand leaves the board and it is still for a moment, the
   camera works out your move. Which piece is which (king, knight...) the app knows from the game,
   move by move; the camera reads every square (empty, light or dark piece) and flags any square
   where it disagrees with the game.
5. The robot answers. The 3D twin's arm makes the move, and the app shows it.
   Until a real arm is attached, you make the robot's move on the real board; the camera checks it.

Robot panel: "AI plays" (Stockfish, skill 1320-3190 Elo, or full strength) or "I control it"
(you tap the robot's moves in the app). If the camera isn't sure it asks you to tap the move;
"Camera got my move wrong" takes the last detected move back.

On a Linux machine with no display, run `export MUJOCO_GL=egl` first.

| File | What it does |
| --- | --- |
| scene.py | Board, 32 pieces, trays, cameras. Your measurements go here. |
| arm.py | Inverse kinematics and the scripted pick and place |
| sim_arm.py | The same `Arm` interface the real arm will use |
| play.py | Stockfish against itself, the arm makes both sides' moves |
| play_human.py | You against Stockfish and the arm, in a live window. `--white`, `--elo`, `--speed` |
| app.py | The app: web UI, game, 3D twin and webcam together |
| realboard.py | Real-board vision: calibration, still-board detection, move from changed squares |
| web/index.html | The app's page |
| vision.py | Reads the board (empty / white / black per square) from the overhead camera image |
| evaluate.py | Scripted success rate by move type |
| record.py | Demonstrations to a LeRobot dataset (needs requirements-train.txt) |
| policy_eval.py | Success rate of a trained policy by move type |

`robotstudio_so101/` is the SO-101 model from MuJoCo Menagerie (Apache 2.0, licence inside).
