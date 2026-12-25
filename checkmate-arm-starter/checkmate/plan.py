"""Plan: one chess move becomes an ordered list of pick-and-place steps."""
import chess

from .contracts import Step


def plan(board: chess.Board, move: chess.Move, grave_slot: int = 0) -> list[Step]:
    """`board` is the position BEFORE the move."""
    if board.chess960 or grave_slot < 0:
        raise ValueError("Expected a standard board and a nonnegative tray index")
    if move not in board.legal_moves:
        raise ValueError(f"{move} is not legal in {board.fen()}")
    name = chess.square_name
    src, dst = name(move.from_square), name(move.to_square)
    mover = board.piece_at(move.from_square).symbol()
    steps: list[Step] = []

    if board.is_capture(move):  # clear the captured piece first
        hit = move.to_square
        if board.is_en_passant(move):  # that pawn is beside us, not on the target square
            hit = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
        steps.append(Step(board.piece_at(hit).symbol(), name(hit), f"grave:{grave_slot}"))
        grave_slot += 1

    if move.promotion:  # pawn off, spare piece on
        new = chess.Piece(move.promotion, board.turn).symbol()
        colour = "w" if board.turn else "b"
        steps.append(Step(mover, src, f"grave:{grave_slot}"))
        steps.append(Step(new, f"spare:{colour}{new.lower()}", dst))
        return steps

    steps.append(Step(mover, src, dst))

    if board.is_castling(move):  # king has moved, now the rook
        rank = src[1]
        rook_from, rook_to = ("h", "f") if board.is_kingside_castling(move) else ("a", "d")
        steps.append(Step(board.piece_at(chess.parse_square(rook_from + rank)).symbol(),
                          rook_from + rank, rook_to + rank))
    return steps
