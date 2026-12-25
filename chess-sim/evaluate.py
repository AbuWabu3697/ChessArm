"""Success rate of the scripted arm by move type.

Each trial starts from a clean mid-game position, makes one chess move, and checks
the true state: every piece must stand within 8 mm of its square centre, upright.

python evaluate.py [--trials 25] [--jobs 4] [--seed 0]
"""
import argparse
import random
from collections import defaultdict
from multiprocessing import Pool

import chess

from checkmate.plan import plan


def kind(board, move):
    if move.promotion:
        return "promotion"
    if board.is_castling(move):
        return "castling"
    return "capture" if board.is_capture(move) else "quiet"


def sample(trials, seed):
    """Random legal games until every move type has enough examples."""
    rng, found, tries = random.Random(seed), defaultdict(list), 0
    while min((len(found[k]) for k in ("quiet", "capture", "castling", "promotion")), default=0) < trials:
        tries += 1
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 160:
            options = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
            for move in options:
                k = kind(board, move)
                if len(found[k]) < trials and rng.random() < (0.02 if k in ("quiet", "capture") else 0.5):
                    found[k].append((board.fen(), move.uci()))
            board.push(rng.choice(options))
    return [(k, *case) for k, cases in found.items() for case in cases]


def trial(case):
    from sim_arm import SimArm
    k, fen, uci = case
    board, move = chess.Board(fen), chess.Move.from_uci(uci)
    arm = SimArm(board)
    arm.connect()
    for step in plan(board, move):
        result = arm.do(step)
        if not result.ok:
            return k, fen, uci, result.reason
    bad = arm.disturbed()
    return k, fen, uci, "; ".join(bad)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=25, help="per move type")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    score = defaultdict(list)
    with Pool(a.jobs) as pool:
        for k, fen, uci, problem in pool.imap_unordered(trial, sample(a.trials, a.seed)):
            score[k].append(not problem)
            if problem:
                print(f"FAIL {k:9} {uci:6} {problem}   [{fen}]", flush=True)
    for k, wins in score.items():
        print(f"{k:9} {sum(wins)}/{len(wins)}")
