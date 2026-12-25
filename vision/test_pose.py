import chess
import numpy as np
import pytest

from .localize import BoardUncertain, refine
from .pose import pose_row
from .recognition import CLASSES, tiles
from .scan import interpret


QUAD = np.float32([[0, 0], [192, 0], [192, 192], [0, 192]]) - .5


def test_pose_order_and_bounds():
    row = pose_row(QUAD, 192, 192)
    np.testing.assert_allclose(row, [0,.5,.5,1,1, 0,0,2, 1,0,2, 1,1,2, 0,1,2])
    with pytest.raises(ValueError):
        pose_row(QUAD - 1, 192, 192)


def test_blank_frame():
    with pytest.raises(BoardUncertain):
        refine(np.zeros((220,220,3), np.uint8), QUAD + 10)


def test_rank_order():
    rgb = np.zeros((192,192,3), np.uint8)
    rgb[-24:,:24] = 50
    rgb[:24,-24:] = 100
    batch = tiles(rgb, QUAD)
    assert batch.shape == (64,32,32,3)
    assert batch[chess.A1,16,16,0] == 50
    assert batch[chess.H8,16,16,0] == 100


def after(board, uci):
    end = board.copy()
    end.push_uci(uci)
    return np.eye(13)[[CLASSES.index(piece.symbol()) if
                       (piece := end.piece_at(sq)) else 0 for sq in chess.SQUARES]]


def test_move_gate():
    board = chess.Board()
    probs = after(board, "e2e4")
    probs[chess.E4,1:3] = [.55,.45]
    assert interpret(probs, board)["suggestion"] == "e2e4"
    probs[chess.E4,:3] = [.4,.6,0]
    assert interpret(probs, board)["suggestion"] is None
    assert board.fen() == chess.STARTING_FEN


def test_promotion_requires_confirmation():
    board = chess.Board("7k/P7/8/8/8/8/8/K7 w - - 0 1")
    result = interpret(after(board, "a7a8q"), board)
    assert len(result["candidates"]) == 4
    assert result["suggestion"] is None
