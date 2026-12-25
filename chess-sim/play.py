"""Stockfish plays itself and the arm makes every move, for both colours.

python play.py [--max-moves N] [--stockfish PATH] [--fen FEN] [--moves "e2e4 e7e5"]
"""
import argparse
import shutil
import time

import chess
import chess.engine

from checkmate.plan import plan
from sim_arm import SimArm

ap = argparse.ArgumentParser()
ap.add_argument("--max-moves", type=int, default=400)
ap.add_argument("--stockfish", default=shutil.which("stockfish") or "/usr/games/stockfish")
ap.add_argument("--fen", default=chess.STARTING_FEN)
ap.add_argument("--moves", default="", help="play these moves instead of asking Stockfish")
a = ap.parse_args()

board = chess.Board(a.fen)
arm = SimArm(board)
arm.connect()
scripted = a.moves.split()
engine = None if scripted else chess.engine.SimpleEngine.popen_uci(a.stockfish)
steps = failures = graves = 0
start = time.time()

while not board.is_game_over(claim_draw=True) and board.ply() < a.max_moves:
    if scripted:
        move = chess.Move.from_uci(scripted.pop(0))
    else:
        move = engine.play(board, chess.engine.Limit(time=0.05)).move
    notes = []
    for step in plan(board, move, graves):
        result = arm.do(step)
        if not result.ok:
            raise SystemExit(f"{move}: {result.reason}")
        graves += step.place.startswith("grave:")
        steps += 1
        notes.append(f"{step.piece} {step.pick}->{step.place} {arm.last[0]:.1f} mm")
        if arm.arm.overlap > 0.002:
            notes.append(f"touching by {(arm.arm.overlap - 0.002) * 1000:.1f} mm")
    bad = arm.disturbed()
    failures += bool(bad)
    print(f"{board.ply() + 1:3} {move}  {'; '.join(notes)}  {'PROBLEM ' + str(bad) if bad else 'ok'}", flush=True)
    if bad:
        break     # a real game would stop and ask for help here
    board.push(move)
    if a.moves and not scripted:
        break

if engine:
    engine.quit()
print(board)
print(f"{board.result(claim_draw=True)}  {board.ply()} moves, {steps} pick-and-places, "
      f"{failures} problems, {arm.data.time:.0f} s simulated in {time.time() - start:.0f} s")
