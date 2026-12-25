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

On a Linux machine with no display, run `export MUJOCO_GL=egl` first.

| File | What it does |
| --- | --- |
| scene.py | Board, 32 pieces, trays, cameras. Your measurements go here. |
| arm.py | Inverse kinematics and the scripted pick and place |
| sim_arm.py | The same `Arm` interface the real arm will use |
| play.py | Stockfish against itself, the arm makes both sides' moves |
| evaluate.py | Scripted success rate by move type |
| record.py | Demonstrations to a LeRobot dataset (needs requirements-train.txt) |
| policy_eval.py | Success rate of a trained policy by move type |

`robotstudio_so101/` is the SO-101 model from MuJoCo Menagerie (Apache 2.0, licence inside).
