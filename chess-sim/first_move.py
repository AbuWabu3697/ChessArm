"""The first simulated move: e2 to e4. Saves pictures and a video.

python first_move.py [move, default e2e4] [--view]
"""
import sys

import chess
import mujoco

from arm import Arm
from scene import PIECES, build, place_xy

args = [a for a in sys.argv[1:] if a not in ("--view", "--cpu")]
move = args[0] if args else "e2e4"
board = chess.Board()
if move not in [m.uci() for m in board.legal_moves]:
    sys.exit("Enter a legal opening move such as e2e4 or g1f3.")
model, data, names = build(board)

if "--view" in sys.argv:                    # live window; on macOS run with mjpython
    import time

    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(model, data)

    def on_step():
        if round(data.time / model.opt.timestep) % 8 == 0:
            viewer.sync()
            time.sleep(8 * model.opt.timestep)
else:
    import imageio.v2 as imageio
    if "--cpu" in sys.argv:
        from cpu_preview import Preview
        renderer = Preview(model)
    else:
        renderer = mujoco.Renderer(model, 480, 640)
    video = imageio.get_writer("first_move.mp4", fps=30)
    frame = [int(data.time * 30)]

    def on_step():
        if data.time * 30 >= frame[0]:
            frame[0] = int(data.time * 30) + 1
            renderer.update_scene(data, "side")
            video.append_data(renderer.render())

arm = Arm(model, data, on_step)
arm.reset()
start, goal = move[:2], move[2:4]
height, _, shaft, _ = PIECES[board.piece_type_at(chess.parse_square(start))]
miss, lean = arm.pick_and_place(names[start], place_xy(goal), height, shaft)
arm.home()
print(f"{move}: piece is {miss * 1000:.1f} mm from the centre of {goal}, leaning {lean:.1f} degrees")

if "--view" not in sys.argv:
    video.close()
    for camera in ("overhead", "wrist_cam", "side"):
        renderer.update_scene(data, camera)
        imageio.imwrite(f"{camera}.png", renderer.render())
    renderer.close()
    print("saved first_move.mp4, overhead.png, wrist_cam.png, side.png")
