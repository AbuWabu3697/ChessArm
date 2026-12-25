"""Perceive: a camera reading plus the last known position tells us the move."""
import chess

from .contracts import Reading


def expected(board: chess.Board) -> Reading:
    """What the camera should report for this position."""
    out: Reading = {}
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        out[chess.square_name(sq)] = "." if piece is None else ("w" if piece.color else "b")
    return out


def differences(board: chess.Board, seen: Reading) -> list[str]:
    want = expected(board)
    return [sq for sq in want if want[sq] != seen[sq]]


def moves_matching(board: chess.Board, seen: Reading) -> list[chess.Move]:
    """Legal moves that explain the reading. One: play it. None: ask the human to
    fix the board. Several: a promotion, so ask which piece (default to queen)."""
    found = []
    for move in board.legal_moves:
        board.push(move)
        if expected(board) == seen:
            found.append(move)
        board.pop()
    return found
