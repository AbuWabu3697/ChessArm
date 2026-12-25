"""The simulated arm behind the interface in checkmate/contracts.py."""
import chess
import numpy as np

from arm import Arm
from checkmate.contracts import Result, Step
from scene import PIECES, build, place_xy

GOOD_MM, GOOD_LEAN = 8.0, 5.0   # GUESS: what counts as a clean placement


class SimArm:
    def __init__(self, board=None, on_step=None):
        self.model, self.data, self.at = build(board)
        self.arm = Arm(self.model, self.data, on_step)
        self.home_xy = {name: place_xy(p) for p, name in self.at.items()}
        self.last = None

    def connect(self):
        self.arm.reset()

    def park(self):
        self.arm.home()

    def stop(self):
        self.data.ctrl[:5] = self.data.qpos[:5]

    def disconnect(self): ...

    def do(self, step: Step, *, targets=None) -> Result:
        name = self.at.get(step.pick)
        if name is None:
            return Result(False, f"nothing on {step.pick}")
        if step.place in self.at:
            return Result(False, f"{step.place} is occupied")
        source, goal = (None, place_xy(step.place)) if targets is None else targets
        if targets is not None and (np.shape(source) != (2,) or np.shape(goal) != (2,)
                                    or not np.isfinite([source, goal]).all()):
            return Result(False, "Invalid camera targets")
        height, _, shaft, _ = PIECES[chess.Piece.from_symbol(step.piece).piece_type]
        try:
            miss, lean = self.arm.pick_and_place(name, goal, height, shaft, source_xy=source)
        except RuntimeError as problem:
            return Result(False, str(problem))
        self.at[step.place] = self.at.pop(step.pick)
        self.home_xy[name] = place_xy(step.place)
        self.last = (miss * 1000, lean)
        return Result(True)

    def disturbed(self) -> list[str]:
        """Ground truth: pieces that are off their square centre or tipped over."""
        bad = []
        for place, name in self.at.items():
            body = self.data.body(name)
            off = np.linalg.norm(body.xpos[:2] - self.home_xy[name]) * 1000
            lean = np.degrees(np.arccos(np.clip(body.xmat[8], -1, 1)))
            if off > GOOD_MM or lean > GOOD_LEAN:
                bad.append(f"{name} on {place}: {off:.0f} mm off, leaning {lean:.0f} deg")
        return bad
