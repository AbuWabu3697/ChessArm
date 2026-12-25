"""The loop: perceive, decide, plan, act, verify."""
import chess

from .contracts import Arm, Eyes
from .perceive import differences, moves_matching
from .plan import plan


class NeedsHuman(Exception):
    """The board is not what we expect. Stop moving and ask."""


class Game:
    def __init__(self, arm: Arm, eyes: Eyes, choose_move, board: chess.Board | None = None) -> None:
        self.arm, self.eyes, self.choose_move = arm, eyes, choose_move
        self.board = board or chess.Board()  # side to move, castling, en passant live here
        self.graves = 0

    def robot_turn(self) -> chess.Move:
        move = self.choose_move(self.board)
        for step in plan(self.board, move, self.graves):
            result = self.arm.do(step)
            if not result.ok:
                self.arm.stop()
                raise NeedsHuman(result.reason)
            self.graves += step.place.startswith("grave:")
        self.arm.park()
        after = self.board.copy()
        after.push(move)
        wrong = differences(after, self.eyes.read())
        if wrong:
            raise NeedsHuman(f"after {move}, check {', '.join(wrong)}")
        self.board = after
        return move

    def human_turn(self) -> chess.Move:
        """Call when the human says they have finished moving."""
        found = moves_matching(self.board, self.eyes.read())
        if not found:
            raise NeedsHuman("that does not match any legal move")
        move = next((m for m in found if m.promotion == chess.QUEEN), found[0])
        self.board.push(move)
        return move
