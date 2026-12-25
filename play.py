"""Milestone 1. Run .venv/bin/python play.py from the project directory.
On a fresh machine install -e ./checkmate-arm-starter and put Stockfish on PATH
or supply --engine /path/to/stockfish. No hardware commands are sent.
"""
import argparse
import os
from pathlib import Path
import shutil

import chess
import chess.engine
from checkmate.plan import plan as physical_plan


def parse_move(board, text):
    """Accept standard notation (Nf3) or coordinates (g1f3). Reject null moves."""
    text = text.strip()
    try:
        move = board.parse_uci(text.lower())
    except ValueError:
        move = board.parse_san(text)
    if not board.is_legal(move):
        raise ValueError("Illegal move")
    return move


def plan(board, move):
    """Build ordered transfers BEFORE pushing the move. Standard chess only."""
    # Keep the original terminal format while sharing the simulator's move logic.
    steps = []
    for step in physical_plan(board, move):
        piece = chess.Piece.from_symbol(step.piece)
        color = "white" if piece.color else "black"
        pick = "spare rack" if step.pick.startswith("spare:") else step.pick
        place = step.place
        if place.startswith("grave:"):
            place = "pawn tray" if step.pick == chess.square_name(move.from_square) else "capture tray"
        steps.append({"piece": f"{color} {chess.piece_name(piece.piece_type)}",
                      "pick": pick, "place": place})
    return steps


def reply(board, engine):
    """Ask Stockfish for one move without changing the confirmed board."""
    move = engine.play(board, chess.engine.Limit(time=0.3)).move
    if move is None or not board.is_legal(move):
        raise chess.engine.EngineError("No legal reply returned")
    return move, plan(board, move)


def show(board):
    print()
    for rank, row in zip("87654321", str(board).splitlines()):
        print(rank, row)
    print("  a b c d e f g h\n")


def play(engine):
    board = chess.Board()
    print(f"You are White. {engine.id['name']} plays Black. Uppercase pieces are White.")
    print("Enter e4, e2e4, Nf3, O-O or a promotion like e7e8q. Commands: legal, quit.")
    while True:
        show(board)
        outcome = board.outcome()
        if outcome:
            print(outcome.result(), outcome.termination.name.replace("_", " ").lower())
            return
        if board.is_check():
            print("Check!")
        if board.turn == chess.WHITE:
            text = input("Your move > ").strip()
            if text.lower() in ("quit", "exit", "q"):
                return
            if text.lower() == "legal":
                print(" ".join(board.san(m) for m in board.legal_moves))
                continue
            try:
                move = parse_move(board, text)
            except ValueError:
                print("Invalid or illegal move. Type legal for options.")
                continue
            print("You played", board.san(move), f"({move.uci()})")
        else:
            move, steps = reply(board, engine)
            print("Stockfish plays", board.san(move), f"({move.uci()})")
            for i, step in enumerate(steps, 1):
                print(f"{i}. PICK {step['piece']} from {step['pick']} → PLACE on {step['place']}")
        # For future hardware, verify execution here before committing a robot move.
        board.push(move)


def engine_path():
    local = Path(__file__).resolve().parent / ".venv/bin/stockfish"
    return os.getenv("STOCKFISH") or (str(local) if local.is_file() else shutil.which("stockfish"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=engine_path())
    args = parser.parse_args()
    if not args.engine:
        parser.error("Provide --engine /path/to/stockfish")
    try:
        with chess.engine.SimpleEngine.popen_uci(args.engine) as engine:
            play(engine)
    except (KeyboardInterrupt, EOFError):
        print("\nGame closed.")
    except (OSError, chess.engine.EngineError, TimeoutError) as exc:
        raise SystemExit(f"Stockfish error: {exc}. Check --engine and try again.")
