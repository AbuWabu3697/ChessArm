"""Play chess against the arm.

You move a piece, the overhead camera works out which move you made, Stockfish
answers, and the arm makes its move. The camera then checks the arm got it right.

    mjpython play_human.py              # macOS (needs mjpython for the window)
    python play_human.py                # Linux / Windows

Options: --white (you play White; by default you play Black, sitting across from the arm)
         --elo 1500 (robot strength, 1320-3190; 0 = full strength)  --speed 2 (arm speed)
         --fen FEN (start position)  --no-view (no window, for testing)

Your turn, in the terminal:
    e7e5 or Nf6   type a move: your "hand" moves the piece(s), then the camera reads the board
    Enter         you moved pieces yourself in the window (double-click a piece, then
                  Ctrl + right-drag to push it); the camera works out the move
    hint          ask Stockfish what it would play
    tidy          snap every piece back to the centre of its square
    cam           print what the camera sees
    quit
"""
import argparse
import queue
import shutil
import sys
import threading
import time

import chess
import chess.engine
import mujoco
import numpy as np

from checkmate.perceive import differences, moves_matching
from checkmate.plan import plan
from scene import BOARD_TOP, NEAR_EDGE, SQUARE, place_xy
from sim_arm import SimArm
from vision import CameraEyes, show

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--white", action="store_true", help="you play White (default: Black)")
ap.add_argument("--stockfish", default=shutil.which("stockfish") or "/usr/games/stockfish")
ap.add_argument("--elo", type=int, default=1500, help="robot strength, 1320-3190; 0 = full strength")
ap.add_argument("--think", type=float, default=0.3, help="seconds Stockfish thinks per move")
ap.add_argument("--speed", type=float, default=1.5, help="arm speed relative to real time")
ap.add_argument("--fen", default=chess.STARTING_FEN)
ap.add_argument("--no-view", action="store_true", help="no window: for testing")
a = ap.parse_args()

HUMAN = chess.WHITE if a.white else chess.BLACK
viewer = None
status = ["", ""]


# ---- the window ---------------------------------------------------------------
class Pacer:
    """Keeps the window updated and the simulation at (a multiple of) real time."""
    def __init__(self, model, data, eyes):
        self.m, self.d, self.eyes = model, data, eyes
        self.wall, self.sim, self.frames = time.time(), data.time, 0
        self.marks = None

    def on_step(self):
        if viewer is None or round(self.d.time / self.m.opt.timestep) % 8:
            return
        if not viewer.is_running():
            raise SystemExit("window closed")
        self.frames += 1
        if self.frames % 6 == 0:            # the camera picture in the corner, ~10 times a second
            self.inset()
        viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                          status[0], status[1]))
        viewer.sync()
        ahead = (self.d.time - self.sim) / a.speed - (time.time() - self.wall)
        if ahead > 0:
            time.sleep(ahead)
        elif ahead < -0.2:                  # fell behind (slow machine): don't try to catch up
            self.wall, self.sim = time.time(), self.d.time

    def inset(self):
        """Overhead camera picture, with a dot on each square the vision last read."""
        image = self.eyes.snapshot()
        if self.marks:
            for sq, label in self.marks.items():
                if label == ".":
                    continue
                rows, cols = self.eyes.patches[sq]
                r, c = (rows.start + rows.stop) // 2, (cols.start + cols.stop) // 2
                image[r - 3:r + 4, c - 3:c + 4] = [0, 220, 255] if label == "w" else [255, 40, 200]
        image = image[40:440, 100:540]      # crop to the board and trays
        port = viewer.viewport
        if port is None:
            return
        h, w = image.shape[:2]
        scale = max(1, int(round(w / max(port.width * 0.32, 1))))
        image = np.ascontiguousarray(image[::scale, ::scale])
        h, w = image.shape[:2]
        viewer.set_images((mujoco.MjrRect(port.width - w - 10, port.height - h - 10, w, h),
                           image))           # the viewer flips it right way up itself

    def idle(self, seconds):
        """Let the physics run (so mouse pushes work) while waiting for the human."""
        end = time.time() + seconds
        while time.time() < end:
            if viewer is None:
                return
            with viewer.lock():
                mujoco.mj_step(self.m, self.d, 8)
            self.wall, self.sim = time.time(), self.d.time
            self.on_step()
            time.sleep(1 / 60)


# ---- the human's hand ---------------------------------------------------------
def body_qpos(sim, name):
    adr = sim.model.jnt_qposadr[sim.model.body(name).jntadr[0]]
    vel = sim.model.jnt_dofadr[sim.model.body(name).jntadr[0]]
    return adr, vel


def put(sim, name, xyz):
    adr, vel = body_qpos(sim, name)
    sim.data.qpos[adr:adr + 3] = xyz
    sim.data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    sim.data.qvel[vel:vel + 6] = 0


def hand(sim, step, pacer, animate=True):
    """Move one piece the way a person would: lift, carry, set down (no physics on the way)."""
    name = sim.at.get(step.pick)
    if name is None:
        raise ValueError(f"there is no piece at {step.pick}" +
                         (" (no spare piece left for a promotion)" if step.pick.startswith("spare") else ""))
    adr, _ = body_qpos(sim, name)
    start = sim.data.qpos[adr:adr + 3].copy()
    goal = np.r_[place_xy(step.place), BOARD_TOP + 0.0005]
    frames = 24 if animate and viewer else 1
    for i in range(1, frames + 1):
        s = i / frames
        s = s * s * (3 - 2 * s)
        xyz = start + (goal - start) * s + [0, 0, 0.06 * np.sin(np.pi * s)]
        with (viewer.lock() if viewer else _nolock()):
            put(sim, name, xyz)
            mujoco.mj_forward(sim.model, sim.data)
        if viewer:
            pacer.wall, pacer.sim = time.time(), sim.data.time
            viewer.sync()
            time.sleep(1 / 60)
    sim.at[step.place] = sim.at.pop(step.pick)
    sim.home_xy[name] = goal[:2]


def tidy(sim):
    """Snap every piece upright onto the centre of the square the game thinks it is on."""
    with (viewer.lock() if viewer else _nolock()):
        for place, name in sim.at.items():
            put(sim, name, np.r_[place_xy(place), BOARD_TOP + 0.0005])
            sim.home_xy[name] = place_xy(place)
        mujoco.mj_step(sim.model, sim.data, 50)


class _nolock:
    def __enter__(self): ...
    def __exit__(self, *_): ...


# ---- terminal input -----------------------------------------------------------
lines: "queue.Queue[str]" = queue.Queue()


def read_stdin():
    for line in sys.stdin:
        lines.put(line.strip())
    lines.put("quit")


def ask(prompt, pacer):
    print(prompt, end="", flush=True)
    while True:
        try:
            return lines.get(timeout=0.01 if viewer else None)
        except queue.Empty:
            pacer.idle(0.05)


def parse(board, text):
    for parser in (board.parse_san, board.parse_uci):
        try:
            return parser(text)
        except ValueError:
            pass
    return None


def picture(board):
    """The board from your side, with coordinates. Capitals are White, small letters Black."""
    ranks = "87654321" if HUMAN else "12345678"
    files = "abcdefgh" if HUMAN else "hgfedcba"
    rows = []
    for r in ranks:
        cells = [board.piece_at(chess.parse_square(f + r)) for f in files]
        rows.append(f"  {r}  " + " ".join(p.symbol() if p else "·" for p in cells))
    return "\n".join(rows + ["     " + " ".join(files)])


def describe(board, move):
    return f"{board.san(move)} ({move.uci()})"


def explain_mismatch(board, seen):
    wrong = differences(board, seen)
    print("  The camera sees (w white, b black, . empty):")
    print("  " + show(seen).replace("\n", "\n  "))
    if wrong:
        print(f"  Different from the position it expected: {', '.join(wrong)}")


# ---- the game -----------------------------------------------------------------
def main():
    global viewer
    board = chess.Board(a.fen)
    sim = SimArm(board)
    eyes = None
    pacer = Pacer(sim.model, sim.data, None)
    sim.arm.on_step = pacer.on_step
    sim.connect()
    eyes = CameraEyes(sim.model, sim.data)
    pacer.eyes = eyes

    if not a.no_view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data, show_right_ui=False)
        viewer.cam.lookat[:] = [NEAR_EDGE + 4 * SQUARE, 0, 0.02]
        viewer.cam.distance = 0.62
        viewer.cam.elevation = -48
        viewer.cam.azimuth = 180 if HUMAN == chess.BLACK else 0
        if HUMAN == chess.WHITE:
            viewer.cam.elevation, viewer.cam.distance = -62, 0.7   # look over the arm
        viewer.sync()

    engine = chess.engine.SimpleEngine.popen_uci(a.stockfish)
    if a.elo:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": max(1320, min(3190, a.elo))})
    threading.Thread(target=read_stdin, daemon=True).start()

    you = "White" if HUMAN else "Black"
    print(f"\nYou are {you}. The arm plays {'Black' if HUMAN else 'White'}"
          f"{f' at about {a.elo} Elo' if a.elo else ''}.")
    print("Type a move (e7e5, Nf6, O-O), or push pieces in the window and press Enter.")
    print("Commands: hint, tidy, cam, quit.  In the window: double-click a piece, Ctrl+right-drag to push it.")
    print("Corner picture: the overhead camera. Dots: what the vision read (cyan white, pink black).\n")
    graves = 0
    pacer.marks = eyes.read()

    try:
        while not board.is_game_over(claim_draw=True):
            if board.turn == HUMAN:
                status[:] = ["Your move", "type it in the terminal"]
                text = ask(f"{board.fullmove_number}. your move> " if HUMAN else
                           f"{board.fullmove_number}... your move> ", pacer)
                if text in ("quit", "q", "exit"):
                    break
                if text == "hint":
                    best = engine.play(board, chess.engine.Limit(time=0.5)).move
                    print(f"  Stockfish suggests {describe(board, best)}")
                    continue
                if text == "tidy":
                    tidy(sim)
                    continue
                if text == "cam":
                    print("  " + show(eyes.read()).replace("\n", "\n  "))
                    continue
                typed = None
                if text:
                    typed = parse(board, text)
                    if typed is None:
                        print(f"  '{text}' is not a legal move here. Legal: "
                              + ", ".join(sorted(board.san(m) for m in board.legal_moves)))
                        continue
                    try:
                        for step in plan(board, typed, graves):
                            hand(sim, step, pacer)
                    except ValueError as problem:
                        print(f"  {problem}")
                        continue
                    pacer.idle(0.3)                       # let the pieces settle

                # The camera, not the typed text, decides what was played.
                seen = eyes.read()
                pacer.marks = seen
                found = moves_matching(board, seen)
                if not found:
                    print("  The camera can't match the board to a legal move.")
                    explain_mismatch(board, seen)
                    print("  Fix the pieces in the window and press Enter, or type 'tidy' to put them back.")
                    continue
                move = typed if typed in found else next(
                    (m for m in found if m.promotion == chess.QUEEN), found[0])
                if typed is None:                         # moved by mouse: put pieces neatly in place
                    for step in plan(board, move, graves):
                        hand(sim, step, pacer, animate=False)
                    tidy(sim)
                graves += sum(s.place.startswith("grave:") for s in plan(board, move, graves))
                print(f"  camera saw you play {describe(board, move)}")
                board.push(move)
            else:
                status[:] = ["Robot's move", "thinking..."]
                if viewer:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                                      mujoco.mjtGridPos.mjGRID_TOPLEFT, *status))
                    viewer.sync()
                move = engine.play(board, chess.engine.Limit(time=a.think)).move
                status[1] = describe(board, move)
                print(f"  robot plays {describe(board, move)}", flush=True)
                for step in plan(board, move, graves):
                    result = sim.do(step)
                    if not result.ok:
                        print(f"  the arm failed: {result.reason}. Putting the piece where it belongs.")
                        hand(sim, step, pacer)
                    graves += step.place.startswith("grave:")
                sim.park()
                after = board.copy()
                after.push(move)
                seen = eyes.read()
                pacer.marks = seen
                knocked = sim.disturbed()
                if differences(after, seen) or knocked:
                    print("  the camera says the board isn't right after the arm's move:")
                    for problem in knocked:
                        print(f"    {problem}")
                    explain_mismatch(after, seen)
                    print("  (like a person would) straightening the pieces.")
                    tidy(sim)
                    seen = eyes.read()
                    pacer.marks = seen
                    if differences(after, seen):
                        raise SystemExit("the board still doesn't match. Stopping.")
                board = after
            if board.turn == HUMAN and not board.is_game_over(claim_draw=True):
                print(picture(board))
        if board.is_game_over(claim_draw=True):
            outcome = board.outcome(claim_draw=True)
            who = {chess.WHITE: "White", chess.BLACK: "Black", None: "Nobody"}[outcome.winner]
            print(f"\nGame over: {outcome.termination.name.lower()}. {who} wins. {board.result(claim_draw=True)}")
            status[:] = ["Game over", f"{who} wins"]
            if viewer:
                print("Close the window to exit.")
                while viewer.is_running():
                    pacer.idle(0.1)
    finally:
        engine.quit()
        if viewer:
            viewer.close()


if __name__ == "__main__":
    main()
