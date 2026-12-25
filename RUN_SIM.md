# Checkmate Arm on macOS

Open Terminal in the project directory. This Mac already has Python 3.12, MuJoCo 4.2.0, the shared checkmate package, preview dependencies and Stockfish 19 in the project environment. The launcher finds that environment automatically.

## Watch the arm

```sh
cd "$HOME/Documents/ChatGPT/Chess Arm Project"
open chess-sim/first_move.mp4
./sim live --moves "e2e4 d7d5 e4d5"
```

The second command opens a recorded pawn move. The last command requests a live MuJoCo window on a Mac desktop. It moves two pawns, removes the captured pawn to the first tray slot, then places the white pawn on d5. Close the window to finish. The launcher invokes mjpython through Python to handle spaces in the project path. The native viewer needs a graphical desktop. This build session could run the physics and render with Embree, but could not start the macOS window server connection.

## Commands from the project directory

| Command | Behavior |
| --- | --- |
| `./sim play` | Type White's moves in Terminal. Stockfish plays Black. MuJoCo executes both sides and prints placement errors. |
| `./sim live --human` | Same game with a viewer. Type moves in Terminal, not the viewer. |
| `./sim demo` | Run the three-turn capture example with text output. |
| `./sim game --moves "e2e4 e7e5 g1f3"` | Simulate a specific sequence using UCI notation without Stockfish. |
| `./sim game --max-moves 10` | Stockfish plays both sides for up to 10 individual turns. |
| `./sim game` | Self-play until the game ends, a check fails, or 400 individual turns elapse. |
| `./sim live --max-moves 10` | Watch the first 10 individual turns of self-play. |
| `./sim video g1f3` | Render a single legal opening move. Replaces first_move.mp4 and the three camera PNGs. |
| `./sim game --moves "e2e4 e7e5" --record opening.mp4` | Create a new video at chess-sim/opening.mp4 without a display. Use a fresh filename. |
| `./sim score --trials 25 --jobs 3` | Run 25 fresh trials in each of four categories, seed 0. |
| `./sim test` | Run the terminal, shared planner, inventory and physics tests. |
| `./sim terminal` | Original terminal game with printed plans only. |

Use `e4`, `e2e4`, `Nf3`, `legal` or `quit` in human mode. For scripted moves, use coordinate notation only. A result of * means play stopped without a final chess result. Rendering can take longer than the simulated motion. Recorded video omits idle time while waiting for input.

## Follow a move through the code

1. The root play.py adapts the shared plan for terminal printing. The simulator's run_game.py uses the same plan directly. The original chess-sim/play.py remains available for your partner's self-play workflow.
2. checkmate-arm-starter/checkmate/plan.py converts the pre-move position into ordered Step objects. A capture from e4 to d5 first sends the victim to grave:0, then transfers the attacker. Each later capture uses another slot.
3. chess-sim/run_game.py checks the simulated inventory before starting. The scene includes 30 storage slots and one spare queen per side. A missing spare, including an underpromotion, stops the move before the first transfer. The abstract planner can still describe underpromotions.
4. chess-sim/scene.py maps those locations to metres. The PDF's assumed dimensions are 31 mm squares, 10 mm board height and 140 mm near-edge offset. The pieces are weighted cylinders.
5. chess-sim/sim_arm.py and arm.py compute joint waypoints, close the gripper and step MuJoCo contacts. The launcher checks all tracked bodies after each transfer and commits the chess move only after the checks pass. Stop and restart if a transfer fails. A partial move is not rolled back in physics.

The verification uses simulator positions and tilt, with limits of 8 mm and 5 degrees. These are scripted tests with exact state. No image recognition, learned policy or physical robot is involved. CPU previews use the supplied meshes and camera poses with simplified lighting. The optional LeRobot record.py, policy_eval.py and training requirements are preserved for the later GPU phase described in your PDF.

## Reinstall on another Apple Silicon Mac

Copy the source folders together. Install Python 3.12 and Stockfish on PATH, or supply --stockfish with the executable path to game/play/live. In the copied project root run the following commands.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r chess-sim/requirements.txt -r chess-sim/requirements-preview.txt -e './checkmate-arm-starter[dev]'
chmod +x sim
./sim demo
```

For this Mac's Python certificate issue, use `.venv/bin/python -m pip --cert /etc/ssl/cert.pem install` followed by the same install arguments. The portable source archive excludes the virtual environment and Stockfish binary. The upstream model license is in chess-sim/robotstudio_so101/LICENSE.
