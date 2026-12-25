"""A pretend table, arm and camera, so the whole loop runs with no hardware."""
import random

import chess

from .contracts import Reading, Result, Step


class Table:
    """Where every piece really is. The game loop must never read this directly."""
    def __init__(self) -> None:
        self.at = {chess.square_name(s): p.symbol() for s, p in chess.Board().piece_map().items()}


class FakeArm:
    def __init__(self, table: Table, slip_rate: float = 0.0, seed: int = 0) -> None:
        self.table, self.slip_rate, self.rng = table, slip_rate, random.Random(seed)
        self.log: list[Step] = []

    def connect(self) -> None: ...
    def park(self) -> None: ...
    def stop(self) -> None: ...
    def disconnect(self) -> None: ...

    def do(self, step: Step) -> Result:
        self.log.append(step)
        if self.rng.random() < self.slip_rate:
            return Result(True)  # missed the grasp and does not know it, like a real arm
        at = self.table.at
        if not step.pick.startswith("spare:") and at.pop(step.pick, None) != step.piece:
            return Result(False, f"no {step.piece} on {step.pick}")
        if step.place in at:
            return Result(False, f"{step.place} is occupied")
        at[step.place] = step.piece
        return Result(True)


class FakeEyes:
    def __init__(self, table: Table) -> None:
        self.table = table

    def read(self) -> Reading:
        out: Reading = {}
        for sq in chess.SQUARE_NAMES:
            symbol = self.table.at.get(sq)
            out[sq] = "." if symbol is None else ("w" if symbol.isupper() else "b")
        return out
