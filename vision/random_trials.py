"""Seeded human drops followed by a forced Black recapture, using the live game path."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import random
from statistics import mean

import chess
import numpy as np

from .autonomous import Drop, Game, load

# Move one White piece to an attacking square in a fresh Scandinavian position.
SCENARIOS = {"P": ("e4","e4"), "N": ("b1","c3"), "B": ("f1","c4"),
             "R": ("a1","d4"), "Q": ("d1","d4")}


def scenario(symbol):
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("d7d5")
    board.ep_square = None
    original, src = SCENARIOS[symbol]
    piece = board.remove_piece_at(chess.parse_square(original))
    board.set_piece_at(chess.parse_square(src), piece)
    return board.fen(), src + "d5"


def cases(count, seed):
    rng = random.Random(seed)
    for i in range(count):
        symbol = list(SCENARIOS)[i % 5]
        band = (i // 5) % 4
        if band == 0:
            yield symbol, band, Drop()
        else:
            radius = 4 * (band-1 + rng.random())
            theta = rng.uniform(0, math.tau)
            yield symbol, band, Drop(radius*math.cos(theta), radius*math.sin(theta),
                                     rng.uniform(-180, 180))


def trial(models, symbol, band, drop):
    fen, uci = scenario(symbol)
    game = Game(None, models, fen=fen)
    row = dict(piece=symbol, band=["center","0-4","4-8","8-12"][band],
               right_mm=drop.right, up_mm=drop.up, yaw=drop.yaw, move=uci,
               detected="", label="", confidence="", pickup_error_mm="", fit="",
               result="placement_failed", detail="")
    try:
        game.execute(game.board.parse_uci(uci), drop)
        info = game.last_drop
        row.update(detected=info.get("detected") or "", label=info.get("label", ""),
                   confidence=info.get("score", ""))
        if game.phase != "thinking":
            row.update(result="wrong_move" if row["detected"] else "abstained", detail=game.message)
            return row
        # This copy is only used for scoring after the controller chooses its targets.
        actual = game.arm.data.body(game.arm.at["d5"]).xpos[:2].copy()
        row["result"] = "motion_failed"
        try:
            game.execute(game.board.parse_uci("d8d5"))
        finally:
            if game.last_targets:
                xy, _, fit = game.last_targets[0]
                row.update(pickup_error_mm=float(np.linalg.norm(xy-actual)*1000), fit=fit)
        row["result"] = {"ready":"verified", "blocked":"pickup_rejected",
                         "paused":"reply_unverified"}[game.phase]
        row["detail"] = game.message
    except RuntimeError as exc:
        row["detail"] = str(exc)
    finally:
        game.close()
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.trials < 1:
        p.error("Use at least one trial")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    models = load()
    results = []
    with args.out.open("x", newline="") as stream:
        for i, case in enumerate(cases(args.trials, args.seed)):
            row = dict(seed=args.seed, trial=i+1, **trial(models, *case))
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            results.append(row)
            print(i+1, row["piece"], row["band"], row["result"], flush=True)
    for band in ("center","0-4","4-8","8-12"):
        rows = [r for r in results if r["band"] == band]
        if rows:
            print(band, dict(Counter(r["result"] for r in rows)))
    errors = [r["pickup_error_mm"] for r in results if r["pickup_error_mm"] != ""]
    print("Exact piece labels", sum(r["label"] == r["piece"] for r in results), "/", len(results))
    if errors:
        print(f"Mean target error {mean(errors):.3f} mm on {len(errors)} attempted pickups")


if __name__ == "__main__":
    main()
